"""Unique matched fits and full-scene endpoints in the paper."""
from pathlib import Path

ROOT = Path('carta/paper')
SEEDS = (17, 29, 43)
DATASETS = ('hera', '3dita', 'imagespc')
# The main run is a train_carta.py stage. Named controls use worker.py.
MAIN_STAGE = 'carta'
MAIN_OPTIONS = dict(k=8, tau=0.60, pair_identity=True, margin_gate=True)
AUX_WEIGHT = 0.20
TABLE_VARIANTS = (MAIN_STAGE, 'candidates', 'regions', 'local', 'no_identity', 'no_gate', 'no_aux')


def model_options(control=None):
    return {**MAIN_OPTIONS, **(control['model'] if control else {})}


ARMS = {
    'no_identity': (AUX_WEIGHT, {'pair_identity': False}),
    'no_gate': (AUX_WEIGHT, {'margin_gate': False}),
    'no_aux': (0., {}),
    'reference': (AUX_WEIGHT, {}),
}
ARMS.update({f'lambda{n:02}': (n/100, {}) for n in (5, 10, 35, 50)})
ARMS.update({'k4': (.2, {'k': 4}), 'k16': (.2, {'k': 16}),
             'tau04': (.2, {'tau': .4}), 'tau08': (.2, {'tau': .8})})


def path(ds, arm, fold, seed):
    return ROOT / 'runs' / ds / arm / f'fold{fold}_seed{seed}'


def design():
    for seed in SEEDS:
        for ds in DATASETS:
            for fold in range(5 if ds == 'imagespc' else 1):
                for arm in ('no_identity', 'no_gate', 'no_aux'):
                    yield (ds, arm, fold, seed), ('test', 'validation') if (ds, arm) == ('3dita', 'no_aux') else ('test',)
        for arm in ('reference', 'lambda05', 'lambda10', 'lambda35', 'lambda50', 'k4', 'k16', 'tau04', 'tau08'):
            yield ('3dita', arm, 0, seed), ('validation',)


# Optional combinations outside the seven table configurations.
UNGATED_CONTROLS = ('ungated_no_evidence', 'ungated_no_pair_identity')
ARMS.update({
    'ungated_no_evidence': (.2, {'margin_gate': False}),
    'ungated_no_pair_identity': (.2, {'margin_gate': False, 'pair_identity': False}),
})


def revision_jobs():
    for seed in SEEDS:
        for ds in DATASETS:
            for fold in range(5 if ds == 'imagespc' else 1):
                for arm in UNGATED_CONTROLS:
                    yield (ds, arm, fold, seed), 'trained'
                    yield (ds, arm, fold, seed), 'test'
                yield (ds, 'no_gate', fold, seed), 'diagnostics'
        yield ('3dita', 'no_gate', 0, seed), 'validation'
    yield ('imagespc', 'no_gate', 0, 17), 'retrieval_case'
