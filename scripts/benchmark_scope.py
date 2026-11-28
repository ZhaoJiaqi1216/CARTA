"""Dataset selection shared by the active experiment queues and reports."""

ACTIVE_DATASETS = ('hera', '3dita', 'imagespc')
SEEDS = (17, 29, 43)


def fold_count(dataset):
    return 5 if dataset == 'imagespc' else 1


BASELINE_MODELS = ('dgcnn', 'pointnext', 'ptv3', 'litept', 'spt')
BASELINE_TOTAL = len(BASELINE_MODELS) * len(SEEDS) * sum(fold_count(ds) for ds in ACTIVE_DATASETS)
