"""Export seed 17 point labels in original order and verify the corresponding run records."""
import argparse
import json
from pathlib import Path
import tempfile

import numpy as np
import torch

from predict_carta import Scan, predict
from prepare_points import LABELS
from train_baseline import BACKBONES, input_one


@torch.inference_mode()
def predict_blocks(model_name, run, scan, classes, config):
    model = BACKBONES[model_name](classes).cuda().eval()
    state = torch.load(run / 'last.pt', map_location='cpu', weights_only=False)
    assert state['step'] == config['train_steps']
    model.load_state_dict(state['model'])
    torch.set_rng_state(state['torch_rng'])
    torch.cuda.set_rng_state(state['cuda_rng'])
    del state
    labels = np.full(len(scan.pos), -1, dtype=np.int16)
    for ids, core in scan.eval_parts(config['points_per_crop']):
        xyz, grid = input_one(scan, ids)
        inputs = [torch.as_tensor(a, device='cuda')[None] for a in (xyz, grid)]
        assert np.all(labels[ids[:core]] == -1)
        labels[ids[:core]] = model(*inputs)[0, :core].argmax(-1).cpu().numpy()
    assert (labels >= 0).all()
    return labels[scan.inverse]


@torch.inference_mode()
def predict_spt(run, scan):
    from train_spt import setup, load_graph
    model, _, _, transform = setup('hera')
    from src.data import NAGBatch
    model.cuda().eval()
    state = torch.load(run / 'last.pt', map_location='cpu', weights_only=False)
    assert state['step'] == 640
    model.net.load_state_dict(state['backbone'])
    model.head.load_state_dict(state['head'])
    torch.set_rng_state(state['rng'])
    torch.cuda.set_rng_state(state['cuda'])
    graph_root = Path('spt_graphs/v1/hera/test')
    assert json.loads((graph_root / 'tiles.json').read_text()) == ['tile0.h5']
    graph = load_graph(graph_root / 'tile0.h5')
    np.testing.assert_array_equal(graph[0].pos.numpy(), scan.pos)
    index = graph[0].super_index.cpu().numpy().copy()
    graph = transform(NAGBatch.from_nag_list([graph]).cuda())
    pred = model(graph).semantic_pred().cpu().numpy()
    return pred[index][scan.inverse]


def export(model_name, folder, xyz, truth, scan):
    if model_name == 'carta':
        run = Path('carta/runs/hera/carta/fold0_seed17')
        with tempfile.TemporaryDirectory() as name:
            tmp = Path(name)
            np.save(tmp / 'xyz.npy', xyz)
            predict(run, tmp / 'xyz.npy', tmp / 'out.npz')
            with np.load(tmp / 'out.npz') as d:
                labels = d['labels']
    else:
        run = Path('runs/hera') / model_name / 'fold0_seed17'
        config = json.loads((run / 'config.json').read_text())
        labels = (predict_spt(run, scan) if model_name == 'spt' else
                  predict_blocks(model_name, run, scan, len(LABELS['hera']), config))
    measured = json.loads((run / 'result.json').read_text())['metrics']
    k = len(LABELS['hera'])
    assert len(labels) == len(truth) and labels.min() >= 0 and labels.max() < k
    counts = np.bincount(truth*k + labels, minlength=k*k).reshape(k, k)
    np.testing.assert_array_equal(counts, measured['confusion'], err_msg=model_name)
    np.save(folder / (model_name + '.npy'), labels.astype('u1'))
    print(f'{model_name}: {len(labels)} labels verified, mIoU {measured["mIoU"]:.2f}', flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('models', nargs='+', choices=[*BACKBONES, 'spt', 'carta'])
    args = parser.parse_args()
    torch.set_num_threads(2)
    folder = Path('carta/figure_data/hera_seed17')
    folder.mkdir(exist_ok=True, parents=True)
    raw = np.loadtxt('data/hera/Box_Evaluation.txt', usecols=(0, 1, 2, -1))
    xyz, truth = raw[:, :3], raw[:, -1].astype('int64')
    scan = Scan(xyz)
    np.testing.assert_array_equal(scan.pos, np.load('prepared/hera/test/pos.npy'))
    for model_name in args.models:
        export(model_name, folder, xyz, truth, scan)
