# Model and evaluation

CARTA labels each point using a local Point Transformer V3 (PTv3) encoder and a bank of regions from the same scan. Point-wise semantic labels supervise training. Region features are computed from XYZ coordinates. Each held-out scan supplies its own region bank at inference.

| Module | Operation |
|---|---|
| Local encoder | PTv3 encodes a spatial patch and produces local point features and class logits. |
| Scan-wide region reader | Partition the scan into 2 × 2 × 2 and 4 × 4 × 4 grids. Encode each occupied cell using its centroid, covariance, occupancy and scale. Each point reads the available regions to obtain a provisional class distribution. |
| Candidate-conditioned retrieval | Select the two highest-scoring classes. Combine the sum and absolute difference of their embeddings with the point and scan context. Use this query to select up to eight regions based on content and relative geometry. |
| Shared evidence reader | Score each candidate against the scan regions using shared weights. Add the difference in support to the first candidate's logit and subtract it from the second. The other class scores keep their pre-evidence values. |

The paper configuration (`no_gate`) applies the pair and evidence updates with unit weight. The `reference` configuration uses the provisional class margin to scale them. The default loss combines final and local cross-entropy with weights of 0.8 and 0.2. [Model implementation](../scripts/carta/model.py) · [Region geometry](../scripts/carta/regions.py) · [Configuration definitions](../scripts/paper/design.py)

## Run an ablation

The paper runner accepts a dataset, configuration, fold, seed and task. Use `trained` to fit a checkpoint and `test` to evaluate it. For a matched ablation, keep the dataset, fold and seed fixed.

| Configuration | Change from the paper model |
|---|---|
| `ungated_no_evidence` | Stop after candidate-conditioned retrieval. |
| `ungated_no_pair_identity` | Omit the candidate-identity features when querying regions. |
| `reference` | Apply the confidence-margin gate to the candidate and evidence updates. |

```bash
envs/bench/bin/python scripts/paper/worker.py hera ungated_no_evidence 0 17 trained
envs/bench/bin/python scripts/paper/worker.py hera ungated_no_evidence 0 17 test
```

For the incremental architecture study, `scripts/train_carta.py` accepts `local`, `regions`, `candidates` and `carta`. These stages add the rows of the module table in order. The last two stages use the margin gate. The final stage also provides the checkpoint used by the paper runner when evaluating the `reference` configuration. Each stage writes to its own directory under `carta/runs/`.

## Score a held-out scan

The evaluator covers each occupied voxel once and weights its prediction by the class histogram of the original points in that voxel. Rows of the confusion matrix are true classes and columns are predicted classes. Mean IoU averages classes with a nonempty union. Mean class accuracy (mAcc) averages recall over classes present in the ground truth. Overall accuracy (OA) is the fraction of correctly labeled points.

For the five-building protocol, pool all five test confusion matrices within a seed before computing metrics. The main comparison summarizes complete seeds 17, 29 and 43 using the mean and sample standard deviation. To generate the method-by-dataset table from local evaluations, run `envs/bench/bin/python scripts/report_main.py`. It refreshes `carta/reports/main-comparison.md` until all expected evaluations are available.

The `diagnostics` task compares the final output with predictions before evidence scoring and after shuffling relative geometry among occupied regions of the same scale. It also measures boundary mIoU, top-two ground-truth coverage, and the number of raw points corrected or newly misclassified by the evidence update. Run this after the matching `test` task.

## Monitor and export

Each training run records losses, the learning rate, pre-clipping gradient norms and the clipping multiplier. Layer snapshots record gradient L2, RMS, zero and nonfinite counts. Use TensorBoard to inspect the run directory. An exported checkpoint contains model weights, class names and the configuration required for prediction.

```bash
envs/bench/bin/python -m tensorboard.main --logdir carta/paper/runs
envs/bench/bin/python scripts/export_carta.py \
  carta/paper/runs/hera/no_gate/fold0_seed17 carta/weights/hera.pt
envs/bench/bin/python scripts/predict_carta.py \
  carta/weights/hera.pt scan_xyz.npy prediction.npz
```
