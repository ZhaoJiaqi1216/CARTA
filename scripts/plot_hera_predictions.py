"""Render every original evaluation point from the first predeclared Hera seed."""
import json
import tempfile
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np
from prepare_points import LABELS


def project(xyz):
    centered = xyz - xyz.mean(axis=0)
    _, axes = np.linalg.eigh(np.cov(centered[:, :2].T))
    long = axes[:, -1]
    if long[0] < 0:
        long *= -1
    short = np.array([-long[1], long[0]])
    a, b = np.deg2rad([19, 13])
    u = centered[:, :2] @ (long*np.cos(a) + short*np.sin(a))
    front = centered[:, :2] @ (-long*np.sin(a) + short*np.cos(a))
    v = centered[:, 2]*np.cos(b) - front*np.sin(b)
    depth = front*np.cos(b) + centered[:, 2]*np.sin(b)
    return u, v, np.argsort(depth)


def legend(fig, names, colors, x):
    keys = [Line2D([0], [0], linestyle='none', marker='o', markersize=6,
                   markerfacecolor=color, markeredgewidth=0) for color in colors]
    fig.legend(keys, names, loc='lower center', bbox_to_anchor=(x, .008), frameon=False,
               ncol=len(names), fontsize=8, handletextpad=.15, columnspacing=.8)


def main():
    import torch
    from predict_carta import predict
    torch.set_num_threads(2)
    reference = np.loadtxt('data/hera/Box_Evaluation.txt', usecols=[0, 1, 2, -1])
    xyz, truth = reference[:, :3], reference[:, -1].astype('int64')
    label_colors = np.array(['#bc6944', '#8064aa', '#4585b4', '#dcac42', '#4e8b77'])
    changes = np.array(['#d0d2d4', '#087966', '#ae3771'])
    with tempfile.TemporaryDirectory() as temp:
        path = Path(temp)
        np.save(path / 'xyz.npy', xyz)
        predictions = []
        for stage in ('local', 'carta'):
            run = Path('carta/runs/hera') / stage / 'fold0_seed17'
            predict(run, path / 'xyz.npy', path / 'labels.npz')
            with np.load(path / 'labels.npz') as data:
                preds = data['labels'].astype('int64')
                assert data['class_names'].tolist() == LABELS['hera']
            expected = json.loads((run / 'result.json').read_text())['metrics']['confusion']
            confusion = np.bincount(truth*5 + preds, minlength=25).reshape(5, 5)
            np.testing.assert_array_equal(confusion, expected)
            predictions.append(preds)
    a0, full = predictions
    helped = (a0 != truth) & (full == truth)
    harmed = (a0 == truth) & (full != truth)
    change_class = np.where(helped, 1, np.where(harmed, 2, 0))
    u, v, order = project(xyz)
    fig, panels = plt.subplots(1, 4, figsize=(13.5, 3.35))
    fig.subplots_adjust(left=.012, right=.992, bottom=.16, top=.97, wspace=.05)
    for i, (ax, colors) in enumerate(zip(panels, (label_colors[truth], label_colors[a0],
                                                   label_colors[full], changes[change_class]))):
        ax.scatter(u[order], v[order], c=colors[order], s=1.4, lw=0, rasterized=True)
        ax.set_aspect('equal')
        ax.margins(.025)
        ax.set_axis_off()
        ax.text(.015, .99, f'({chr(97+i)})', transform=ax.transAxes, va='top', fontsize=11, weight='bold')
    legend(fig, [s.capitalize() for s in LABELS['hera']], label_colors, .375)
    legend(fig, ['Other', 'Corrected', 'New error'], changes, .866)
    out = Path('carta/reports')
    out.mkdir(parents=True, exist_ok=True)
    fig.savefig(out / 'Hera_seed17_predictions.png', dpi=190, facecolor='white')
    plt.close(fig)
    info = (f'The same {len(truth):,} held-out points are shown in all four panels. '
            '(a) Ground truth. (b) Local PTv3. (c) CARTA with the margin gate. (d) Changes in point-wise correctness. '
            f'Green marks {helped.sum():,} corrected points and magenta marks {harmed.sum():,} new errors. '
            'All panels use the same orthographic view and draw order for seed 17.')
    (out / 'Hera_seed17_predictions.txt').write_text(info + '\n', encoding='utf-8')
    print(info)


if __name__ == '__main__':
    main()
