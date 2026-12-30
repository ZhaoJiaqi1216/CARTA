"""Build the main tables from final test confusion matrices on matching held-out points."""
import argparse
import json
from datetime import datetime, timezone
from pathlib import Path
from statistics import mean, stdev
from time import sleep

import numpy as np

from benchmark_scope import ACTIVE_DATASETS, SEEDS, fold_count
from paper.check_tables import record
from paper.design import MAIN_STAGE, ROOT
from train_baseline import scores, split_names


DATASET_NAMES = {'hera': 'Hera', '3dita': '3DITA', 'imagespc': 'Images and Point Clouds'}
DATASETS = {ds: DATASET_NAMES[ds] for ds in ACTIVE_DATASETS}
MODELS = {'pointnext': 'PointNeXt-L', 'dgcnn': 'DGCNN', 'litept': 'LitePT-S',
          'spt': 'SPT-2', 'ptv3': 'PTv3', MAIN_STAGE: 'CARTA'}
OUT = Path('carta/reports/main-comparison.md')
KEYS = ('mIoU', 'mAcc', 'OA')


def read(path):
    return json.loads(path.read_text()) if path.is_file() else {}


def check(metrics, support):
    cm = np.asarray(metrics['confusion'])
    assert cm.shape == (len(support), len(support)) and cm.dtype.kind in 'iu' and (cm >= 0).all()
    np.testing.assert_array_equal(cm.sum(1), support)
    calculated = scores(cm)
    np.testing.assert_allclose([metrics[k] for k in KEYS], [calculated[k] for k in KEYS], atol=1e-5, rtol=0)
    return cm


def row(*values):
    return '| ' + ' | '.join(map(str, values)) + ' |'


def summary(values):
    return f'{mean(values):.2f} ± {stdev(values):.2f}' if len(values) > 1 else f'{values[0]:.2f}'


def publish():
    now = datetime.now(timezone.utc).strftime('%Y-%m-%d %H:%M UTC')
    lines = ['# Held-out semantic segmentation', '', f'Generated {now}. Scores are percentages.', '']
    lines.extend([f'CARTA uses stage `{MAIN_STAGE}` with the margin gate enabled.', ''])
    cols = {m: [] for m in MODELS}
    details, interim, coverage = [], [], []
    all_complete = True
    finished, total = 0, 0
    for ds, title in DATASETS.items():
        folds = tuple(range(fold_count(ds)))
        prepared = Path('prepared')/ds
        names = read(prepared/'READY')
        complete_runs = {m: {} for m in MODELS}
        for fold in folds:
            if not names:
                continue
            test = split_names(ds,fold,names)[2]
            truth = sum(np.asarray(read(prepared/name/'meta.json')['class_counts']) for name in test)
            for model in MODELS:
                for seed in SEEDS:
                    trial = f'fold{fold}_seed{seed}'
                    if model == MAIN_STAGE:
                        stages = Path('carta/runs')
                        if not (stages / ds / MAIN_STAGE / trial / 'result.json').is_file():
                            continue
                        _, cfg, result = record(ds, MAIN_STAGE, fold, seed, stages, ROOT / 'runs')
                        if set(cfg['test']) != set(test):
                            raise ValueError(f'Unexpected test split for {ds}/{MAIN_STAGE}/{trial}')
                    else:
                        result = read(Path('runs')/ds/model/trial/'result.json')
                        if not result:
                            continue
                        cfg = result['config']
                        assert (cfg['dataset'], cfg['fold'], cfg['seed']) == (ds, fold, seed)
                        assert cfg['model'] == model and set(cfg['test']) == set(test)
                    complete_runs[model][seed,fold] = check(result['metrics'],truth)
        finished += sum(map(len, complete_runs.values()))
        total += len(MODELS) * len(folds) * len(SEEDS)
        for model in MODELS:
            runs = complete_runs[model]
            full = [s for s in SEEDS if all((s,f) in runs for f in folds)]
            coverage.append(row(title,MODELS[model],*(f'{sum((s,f) in runs for f in folds)}/{len(folds)}' for s in SEEDS)))
            if len(full) == len(SEEDS):
                metrics = [scores(sum(runs[s,f] for f in folds)) for s in SEEDS]
                values = [summary([v[k] for v in metrics]) for k in KEYS]
                cols[model].append(values[0])
                details.append(row(title, MODELS[model], *values))
            else:
                all_complete = False
                cols[model].append(f'{len(full)}/{len(SEEDS)} seeds complete')
        common_seeds = [s for s in SEEDS if all((s,f) in runs for runs in complete_runs.values() for f in folds)]
        if len(common_seeds) == len(SEEDS):
            continue
        selected = folds if common_seeds else tuple(f for f in folds if all((17,f) in runs for runs in complete_runs.values()))
        if selected:
            seeds = common_seeds or [17]
            for model,runs in complete_runs.items():
                vals = [scores(sum(runs[s,f] for f in selected)) for s in seeds]
                interim.append(row(title, MODELS[model], ', '.join(map(str,seeds)), ', '.join(map(str,selected)),
                                   *(summary([v[k] for v in vals]) for k in KEYS)))
    lines.extend([f'Completed test runs: {finished}/{total}.', '',
                  '## Mean IoU by method and dataset', '',
                  'For each seed, confusion matrices are pooled across all test folds before scoring. '
                  'Completed entries show the mean and sample standard deviation across seeds.', '',
                  row('Method', *DATASETS.values()), '|---|' + '---:|' * len(DATASETS)])
    lines.extend(row(MODELS[m], *vals) for m, vals in cols.items())
    lines.extend(['', '## Metrics for completed seeds', '',
                  row('Dataset', 'Method', *KEYS), '|---|---|---:|---:|---:|', *details])
    if interim:
        lines.extend(['', '## Matched partial coverage', '',
                      row('Dataset', 'Method', 'Seeds', 'Folds', *KEYS),
                      '|---|---|---|---|---:|---:|---:|', *interim])
    lines.extend(['', '## Completed test folds per seed', '', row('Dataset', 'Method', *SEEDS),
                  '|---|---|' + '---:|' * len(SEEDS), *coverage, ''])
    OUT.parent.mkdir(parents=True, exist_ok=True)
    tmp = OUT.with_suffix('.tmp')
    tmp.write_text('\n'.join(lines))
    tmp.replace(OUT)
    return all_complete


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--once', action='store_true', help='Write a snapshot and exit')
    args = parser.parse_args()
    while not publish() and not args.once:
        sleep(60)
