"""Make a human-readable comparison after all matched Hera trials have finished."""
import csv
import json
from pathlib import Path
from statistics import mean, stdev

from run_carta_queue import SEEDS, STAGES


ROOT = Path('carta/runs/hera')
OUT = Path('carta/reports/hera-stages.md')
CLASSES = ('Architrave', 'Capital', 'Column', 'Stylobate', 'Stereobate')
VERSIONS = ('Local PTv3', 'Scan regions', 'Candidate retrieval', 'Candidate evidence with margin gate')


def load(path):
    return json.loads(path.read_text(encoding='utf-8'))


def rows(path):
    with path.open(encoding='utf-8-sig', newline='') as file:
        return list(csv.DictReader(file))


def trial(stage, seed):
    return ROOT / stage / f'fold0_seed{seed}'


def report():
    results = {stage: [load(trial(stage, s) / 'result.json') for s in SEEDS] for stage in STAGES}
    support = results['local'][0]['metrics']['support']
    assert all(r['metrics']['support'] == support for items in results.values() for r in items)
    lines = ['# Temple of Hera: stage diagnostics', '',
             f'Test support: {sum(support):,} original labeled points. Scores are percentages.', '',
             '| Stage | Seed 17 mIoU | Seed 29 mIoU | Seed 43 mIoU | Mean mIoU ± SD | Mean mAcc | Mean OA | Mean boundary mIoU |',
             '|---|---:|---:|---:|---:|---:|---:|---:|']
    for stage, name in zip(STAGES, VERSIONS):
        measured = results[stage]
        miou = [r['metrics']['mIoU'] for r in measured]
        macc = mean(r['metrics']['mAcc'] for r in measured)
        oa = mean(r['metrics']['OA'] for r in measured)
        boundary = mean(r['diagnostic_metrics']['boundary']['mIoU'] for r in measured)
        columns = [name, *[f'{v:.2f}' for v in miou], f'{mean(miou):.2f} ± {stdev(miou):.2f}',
                   f'{macc:.2f}', f'{oa:.2f}', f'{boundary:.2f}']
        lines.append('| ' + ' | '.join(columns) + ' |')
    boundary_support = results['carta'][0]['mechanism']['boundary_raw_points']
    lines += ['', f'The boundary mask contains {boundary_support:,} points.', '',
              '## Matched baselines', '',
              '| Model | Mean mIoU ± SD | Gated stage minus baseline (pp) |', '|---|---:|---:|']
    full = results['carta']
    full_mean = mean(r['metrics']['mIoU'] for r in full)
    for model in ('ptv3', 'spt', 'dgcnn', 'litept', 'pointnext'):
        values = [load(Path('runs/hera') / model / f'fold0_seed{s}' / 'result.json')['metrics']['mIoU']
                  for s in SEEDS]
        lines.append(f'| {model} | {mean(values):.2f} ± {stdev(values):.2f} | {full_mean - mean(values):+.2f} |')
    lines += ['', '## Component IoU', '',
              '| Component | Test points | Local PTv3 | Gated stage | Difference (pp) |', '|---|---:|---:|---:|---:|']
    for i, (label, count) in enumerate(zip(CLASSES, support)):
        base = mean(r['metrics']['per_class_IoU'][i] for r in results['local'])
        final = mean(r['metrics']['per_class_IoU'][i] for r in full)
        lines.append(f'| {label} | {count:,} | {base:.2f} | {final:.2f} | {final - base:+.2f} |')
    lines += ['', '## Evidence at fixed weights', '',
              '| Seed | Before evidence mIoU | Final mIoU | Shuffled mIoU | Corrected points | New errors | Active gate (%) | Top-two coverage (%) |',
              '|---|---:|---:|---:|---:|---:|---:|---:|']
    for seed, r in zip(SEEDS, full):
        diag, m = r['diagnostic_metrics'], r['mechanism']
        lines.append(f"| {seed} | {diag['prior']['mIoU']:.2f} | {r['metrics']['mIoU']:.2f} | {diag['perturbed']['mIoU']:.2f} "
                     f"| {m['final_evidence_corrected_points']:,} | {m['final_evidence_spoiled_points']:,} "
                     f"| {100*m['gated_raw_points']/sum(support):.2f} | {100*m['top2_ground_truth_coverage']:.2f} |")
    evidence_gain = [r['metrics']['mIoU'] - r['diagnostic_metrics']['prior']['mIoU'] for r in full]
    shuffle_drop = [r['metrics']['mIoU'] - r['diagnostic_metrics']['perturbed']['mIoU'] for r in full]
    lines += ['', f'Mean final minus pre-evidence mIoU: {mean(evidence_gain):+.2f} pp. '
              f'Mean final minus shuffled mIoU: {mean(shuffle_drop):+.2f} pp.', '',
              '## Training and gradients', '',
              '| Seed | Modules | Snapshots per module | Nonfinite | Missing | All zero | Clipped steps / total | First 40 steps loss | Last 40 steps loss |',
              '|---|---:|---:|---:|---:|---:|---:|---:|---:|']
    for seed in SEEDS:
        path = trial('carta', seed)
        grads = rows(path / 'gradient_summary.csv')
        training = rows(path / 'training.csv')
        steps = results['carta'][SEEDS.index(seed)]['config']['steps']
        assert [int(v['step']) for v in training] == list(range(1, steps + 1))
        snapshots, = {int(g['snapshots']) for g in grads}
        nonfinite, missing, zero = [sum(int(g[key]) for g in grads) for key in
                                   ('nonfinite_snapshots', 'missing_tensor_snapshots', 'zero_norm_snapshots')]
        clipped = sum(float(v['clip_multiplier']) < 1 for v in training)
        first, last = [mean(float(v['loss']) for v in window) for window in (training[:40], training[-40:])]
        lines.append(f'| {seed} | {len(grads)} | {snapshots} | {nonfinite} | {missing} | {zero} | {clipped} / {steps} | {first:.4f} | {last:.4f} |')
    split = load(OUT.parent / 'Hera_split_check.json')
    filtered = rows(OUT.parent / 'Hera_split_sensitivity.csv')
    assert {(r['stage'], int(r['seed'])) for r in filtered} == {(a, s) for a in ('local', 'carta') for s in SEEDS}
    filtered_mean = {a: mean(float(r['filtered_mIoU']) for r in filtered if r['stage'] == a) for a in ('local', 'carta')}
    lines += ['', '## Spatial overlap with training points', '',
              f"Exact coordinate matches: {split['matched_xyz']:,}. "
              f"Test points within 2 cm of training: {split['within_2cm_of_training']:,}. "
              f"Retained test points: {int(filtered[0]['retained_points']):,}.", '',
              f"Filtered mean mIoU: local PTv3 {filtered_mean['local']:.3f}%, "
              f"gated stage {filtered_mean['carta']:.3f}%.", '']
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text('\n'.join(lines), encoding='utf-8')


if __name__ == '__main__':
    report()
