"""Re-score the two main arms outside a one-voxel radius of any training point."""
import csv
import json
import tempfile
from pathlib import Path

import numpy as np
from scipy.spatial import cKDTree
import torch

from predict_carta import predict
from prepare_points import GRID, LABELS
from run_carta_queue import SEEDS
from train_baseline import scores


def check():
    torch.set_num_threads(2)
    folder = Path('data/hera')
    out = Path('carta/reports')
    out.mkdir(parents=True, exist_ok=True)
    train = np.loadtxt(folder / 'Box_Training.txt', usecols=(0, 1, 2))
    test = np.loadtxt(folder / 'Box_Evaluation.txt', usecols=(0, 1, 2, -1))
    xyz, truth = test[:, :3], test[:, 3].astype('int64')
    distances = cKDTree(train).query(xyz, k=1)[0]
    keep = distances > GRID
    audit = dict(train_count=len(train), heldout_count=len(truth), matched_xyz=int((distances == 0).sum()),
                 within_2cm_of_training=int((~keep).sum()), min_nearest_training_m=float(distances.min()),
                 median_nearest_training_m=float(np.median(distances)))
    (out / 'Hera_split_check.json').write_text(json.dumps(audit, indent=2))
    csv_path = out / 'Hera_split_sensitivity.csv'
    existing = {}
    if csv_path.exists():
        with csv_path.open(encoding='utf-8-sig', newline='') as file:
            existing = {(r['stage'], int(r['seed'])): r for r in csv.DictReader(file)}
    classes = len(LABELS['hera'])
    with tempfile.TemporaryDirectory() as name:
        tmp = Path(name)
        np.save(tmp / 'xyz.npy', xyz)
        for seed in SEEDS:
            for stage in ('local', 'carta'):
                run = Path('carta/runs/hera') / stage / f'fold0_seed{seed}'
                result_file = run / 'result.json'
                if not result_file.exists() or (stage, seed) in existing:
                    continue
                predict(run, tmp / 'xyz.npy', tmp / 'labels.npz')
                with np.load(tmp / 'labels.npz') as pred:
                    index = truth * classes + pred['labels']
                cm = np.bincount(index, minlength=classes**2).reshape(classes, classes)
                canonical = json.loads(result_file.read_text())['metrics']
                np.testing.assert_array_equal(cm, canonical['confusion'])
                filtered_cm = np.bincount(index[keep], minlength=classes**2).reshape(classes, classes)
                filtered = scores(filtered_cm)
                existing[stage, seed] = dict(stage=stage, seed=seed, original_points=len(truth),
                                             retained_points=int(keep.sum()), published_split_mIoU=canonical['mIoU'],
                                             filtered_mIoU=filtered['mIoU'], filtered_OA=filtered['OA'])
    if existing:
        partial = csv_path.with_suffix('.partial')
        with partial.open('w', encoding='utf-8-sig', newline='') as file:
            writer = csv.DictWriter(file, fieldnames=next(iter(existing.values())).keys())
            writer.writeheader()
            writer.writerows(existing.values())
        partial.replace(csv_path)
    print(audit, f'{len(existing)} re-scored trials.', flush=True)


if __name__ == '__main__':
    check()
