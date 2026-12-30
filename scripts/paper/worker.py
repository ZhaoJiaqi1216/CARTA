import argparse
import fcntl
import json
import sys
from pathlib import Path
from types import SimpleNamespace

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from design import ARMS, MAIN_STAGE, model_options, path
import numpy as np
import torch
from full_eval import measured_eval
from cases import run as retrieval_case
from carta.model import CARTA
from carta.monitor import atomic_json
from prepare_points import LABELS
from train_carta import train


def run(ds, arm, fold, seed, task):
    if arm == 'reference' and task == 'trained':
        raise ValueError('reference reads the gated checkpoint. Train it with scripts/train_carta.py '
                         f'{ds} {MAIN_STAGE} --fold {fold} --seed {seed}')
    out = path(ds, arm, fold, seed)
    out.mkdir(parents=True, exist_ok=True)
    aux, model = ARMS[arm]
    with (out / (task+'.lock')).open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        if (out / (task+'.json')).exists():
            return
        stage = 'candidates' if arm == 'ungated_no_evidence' else MAIN_STAGE
        if task == 'retrieval_case':
            assert (ds, arm, fold, seed) == ('imagespc', 'no_gate', 0, 17)
            retrieval_case(out)
            return
        if task == 'trained':
            args = SimpleNamespace(dataset=ds, stage=stage, fold=fold, seed=seed)
            train(args, out, dict(aux=aux, model=model, name=arm))
            return
        source = Path(f'carta/runs/{ds}/{MAIN_STAGE}/fold{fold}_seed{seed}') if arm == 'reference' else out
        cfg = json.loads((source/'config.json').read_text())
        ck = torch.load(source/'last.pt', map_location='cpu', weights_only=False)
        assert ck['step'] == cfg['steps'] and cfg['code_hash'] == ck['code_hash']
        assert (cfg['dataset'], cfg['fold'], cfg['seed'], cfg['stage']) == (ds, fold, seed, stage)
        control = None if arm == 'reference' else dict(aux=aux, model=model, name=arm)
        if cfg.get('paper_control') != control:
            raise ValueError(f'Wrong control for {source}')
        options = model_options(control)
        if cfg.get('model_options', options) != options or cfg.get('auxiliary_weight', aux) != aux:
            raise ValueError(f'Inconsistent model configuration for {source}')
        split = 'test' if task == 'diagnostics' else task
        scenes = cfg[split]
        assert scenes and set(scenes).isdisjoint(cfg['train'])
        if task == 'validation':
            assert ds == '3dita' and len(scenes) == 8 and all(n.startswith('Area_5_') for n in scenes)
        n = len(LABELS[ds])
        net = CARTA(n, stage, **options).cuda()
        net.load_state_dict(ck['model'])
        torch.set_rng_state(ck['torch'])
        torch.cuda.set_rng_state(ck['cuda'])
        del ck
        root = Path('prepared')/ds
        ev = measured_eval(net, root, scenes, cfg['points'], n, validation=task=='validation',
                           diagnostics=task=='diagnostics' or arm=='ungated_no_evidence')
        if task == 'diagnostics':
            old = json.loads((out/'test.json').read_text())
            np.testing.assert_array_equal(ev['metrics']['confusion'], old['metrics']['confusion'])
        truth = sum(np.array(json.loads((root/s/'meta.json').read_text())['class_counts']) for s in scenes)
        np.testing.assert_array_equal(truth, ev['metrics']['support'])
        atomic_json(out/(task+'.json'), dict(ev, dataset=ds, seed=seed, fold=fold, arm=arm, split=split,
                                              scenes=scenes, code_hash=cfg['code_hash'], step=cfg['steps']))


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('dataset'); p.add_argument('arm', choices=ARMS)
    p.add_argument('fold', type=int); p.add_argument('seed', type=int)
    p.add_argument('task', choices=('trained', 'validation', 'test', 'diagnostics', 'retrieval_case'))
    a = p.parse_args()
    torch.set_num_threads(2)
    run(a.dataset, a.arm, a.fold, a.seed, a.task)
