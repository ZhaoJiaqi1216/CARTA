"""Plot matched original points and export colored point clouds for desktop 3D viewers."""
import argparse
import json
import zipfile
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import to_rgb
from matplotlib.lines import Line2D
from matplotlib.patches import Rectangle
import numpy as np

from plot_hera_predictions import project
from prepare_points import LABELS

MODELS = {'dgcnn': 'DGCNN', 'pointnext': 'PointNeXt-L', 'litept': 'LitePT-S',
          'spt': 'SPT-2', 'ptv3': 'PTv3', 'carta': 'CARTA + gate'}
COLORS = np.array(['#bc6944', '#8064aa', '#4585b4', '#dcac42', '#4e8b77'])
ERROR_COLORS = np.array(['#d6d9dc', '#594569', '#007c67', '#bc3e68'])


def read_predictions(out):
    raw = np.loadtxt('data/hera/Box_Evaluation.txt', usecols=(0, 1, 2, -1))
    arrays = {'xyz': raw[:, :3], 'truth': raw[:, 3].astype('u1')}
    folder = Path('carta/figure_data/hera_seed17')
    for name in MODELS:
        arrays[name] = np.load(folder / (name + '.npy'))
        run = Path('carta/runs/hera/carta' if name == 'carta' else f'runs/hera/{name}') / 'fold0_seed17'
        reference = json.loads((run / 'result.json').read_text())['metrics']['confusion']
        cm = np.bincount(arrays['truth'].astype(int)*5 + arrays[name], minlength=25).reshape(5, 5)
        np.testing.assert_array_equal(cm, reference, err_msg=name)
    np.savez_compressed(out / 'aligned_predictions.npz', **arrays)
    return arrays


def example_masks(xyz, truth):
    xyz = xyz - xyz.mean(0)
    direction = np.linalg.eigh(np.cov(xyz[:, :2].T))[1][:, -1]
    direction *= np.sign(direction[0])
    along = xyz[:, :2] @ direction
    shaft = np.sort(along[truth == 2])
    breaks = np.sort(np.argsort(np.diff(shaft))[-2:] + 1)
    centers = [np.median(group) for group in np.split(shaft, breaks)]
    upper = np.median(xyz[truth == 1, 2])
    base = np.median(xyz[truth == 3, 2])
    # Select all classes/depths inside each physical window; no model output enters selection.
    return [(np.abs(along - center) <= 1.10) & (xyz[:, 2] >= lo) & (xyz[:, 2] <= hi)
            for center, lo, hi in [(centers[0], upper-.85, upper+.75),
                                   (centers[1], base-.65, base+.95),
                                   (centers[2], upper-.85, upper+.75)]]


def key(fig, colors, labels):
    handles = [Line2D([], [], marker='o', ms=7, linestyle='none', markerfacecolor=color,
                      markeredgewidth=0) for color in colors]
    fig.legend(handles, labels, ncol=len(labels), loc='lower center', bbox_to_anchor=(.5,.003),
               frameon=False, fontsize=10, columnspacing=1.35, handletextpad=.25)


def scatter(ax, u, v, order, color, size):
    ax.scatter(u[order], v[order], c=color[order], s=size, linewidths=0, rasterized=True)
    ax.set_aspect('equal')
    ax.set_axis_off()
    ax.margins(.04)


def label(ax, index, name):
    ax.set_title(f'({chr(97 + index)})   {name}', loc='left', fontsize=11,
                 fontweight='semibold', pad=3, color='#25323c')


def save(fig, out, name):
    for ext in ('png','pdf'):
        fig.savefig(out / f'{name}.{ext}', dpi=215, facecolor='white')
    plt.close(fig)


def export_ply(arrays, out):
    palette = (np.array([to_rgb(c) for c in COLORS])*255).round().astype('u1')
    xyz = arrays['xyz']
    points = np.empty(len(xyz), dtype=[(s, '<f8') for s in ('x','y','z')] +
                      [(s, 'u1') for s in ('red','green','blue','class_id')])
    for i, field in enumerate(('x','y','z')):
        points[field] = xyz[:, i]
    header = ('ply\nformat binary_little_endian 1.0\ncomment Hera official evaluation, original point order\n'
              f'element vertex {len(xyz)}\nproperty double x\nproperty double y\nproperty double z\n'
              'property uchar red\nproperty uchar green\nproperty uchar blue\nproperty uchar class_id\nend_header\n')
    with zipfile.ZipFile(out/'Hera_3D_clouds.zip','w',zipfile.ZIP_DEFLATED,compresslevel=5) as archive:
        for name in ('truth', *MODELS):
            labels = arrays[name]
            for i, field in enumerate(('red','green','blue')):
                points[field] = palette[labels, i]
            points['class_id'] = labels
            archive.writestr(name+'.ply', header.encode('ascii') + points.tobytes())


def main(data, out):
    out.mkdir(parents=True, exist_ok=True)
    if data:
        with np.load(data) as loaded:
            arrays = dict(loaded)
    else:
        arrays = read_predictions(out)
    xyz, truth = arrays['xyz'], arrays['truth']
    u, v, order = project(xyz)
    regions = example_masks(xyz, truth)
    classes = [x.capitalize() for x in LABELS['hera']]
    shade = np.empty((len(xyz), 4))
    shade[order] = plt.cm.Greys(np.linspace(.43, .76, len(xyz)))
    fig, axes = plt.subplots(2, 4, figsize=(12.0, 6.0))
    fig.subplots_adjust(left=.022, right=.985, bottom=.085, top=.96, hspace=.16, wspace=.10)
    for i, (ax, name) in enumerate(zip(axes.flat, ('geometry','truth',*MODELS))):
        label(ax, i, {'geometry':'Input XYZ','truth':'Ground truth'}.get(name, MODELS.get(name)))
        scatter(ax, u, v, order, shade if name == 'geometry' else COLORS[arrays[name]], 1.25)
        if name == 'geometry':
            for j, mask in enumerate(regions, start=1):
                left, low = u[mask].min(), v[mask].min()
                ax.add_patch(Rectangle((left, low), np.ptp(u[mask]), np.ptp(v[mask]), fill=False,
                                       edgecolor='#142836', lw=.9))
                ax.annotate(str(j), (left, low+np.ptp(v[mask])), xytext=(2,-2), textcoords='offset points',
                            color='white', fontsize=7.5, weight='bold', va='top',
                            bbox=dict(facecolor='#142836', edgecolor='none', pad=1.7))
    key(fig, COLORS, classes)
    save(fig,out,'01_whole_scene')

    # Every method sees all points in a row through the same orthographic camera.
    fig, axes = plt.subplots(3, 4, figsize=(10.7, 6.9))
    fig.subplots_adjust(left=.04, right=.985, bottom=.071, top=.965, hspace=.21, wspace=.09)
    for row, mask in enumerate(regions):
        roi = order[mask[order]]
        for col, name in enumerate(('truth','ptv3','spt','carta')):
            ax = axes[row,col]
            label(ax, row*4+col, 'Ground truth' if name=='truth' else MODELS[name])
            scatter(ax, u, v, roi, COLORS[arrays[name]], 3.1)
            if col == 0:
                ax.text(-.08, .50, f'ROI {row+1}', transform=ax.transAxes, rotation=90,
                        ha='center', va='center', fontsize=9, color='#455460')
    key(fig, COLORS, classes)
    save(fig,out,'02_component_details')

    fig, axes = plt.subplots(1, 2, figsize=(9.7, 4.3))
    fig.subplots_adjust(left=.03, right=.985, bottom=.12, top=.93, wspace=.05)
    full_ok = arrays['carta'] == truth
    changes = {}
    for i, name in enumerate(('ptv3','spt')):
        base_ok = arrays[name] == truth
        codes = np.select([~base_ok & ~full_ok, ~base_ok & full_ok, base_ok & ~full_ok],
                          [1, 2, 3], default=0)
        changes[name] = np.bincount(codes, minlength=4).tolist()
        label(axes[i], i, MODELS[name]+' / CARTA + gate')
        scatter(axes[i], u, v, order, ERROR_COLORS[codes], 2.0)
    key(fig, ERROR_COLORS, ['Both correct','Both wrong','Only CARTA + gate correct','Only baseline correct'])
    save(fig,out,'03_pointwise_errors')
    export_ply(arrays, out)
    stats = {}
    for i, mask in enumerate([np.ones(len(xyz), dtype=bool), *regions]):
        stats[i] = {'points':int(mask.sum()),'class_counts':np.bincount(truth[mask],minlength=5).tolist(),
                    'correct':{name:int(np.sum(arrays[name][mask] == truth[mask])) for name in MODELS}}
    (out/'sample_counts.json').write_text(json.dumps({'regions':stats,'change_counts':changes},indent=2))


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--data', type=Path, help='Verified aligned_predictions.npz from the exported figure set')
    p.add_argument('--out', type=Path, default=Path('carta/reports/hera_qualitative'))
    args = p.parse_args()
    main(args.data, args.out)
