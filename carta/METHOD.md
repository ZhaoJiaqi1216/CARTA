# Model and evaluation

CARTA labels each point using a local Point Transformer V3 (PTv3) encoder and a bank of regions from the same scan. Point-wise semantic labels supervise training. Region features are computed from XYZ coordinates. Each held-out scan supplies its own region bank at inference.

| Module | Operation |
|---|---|
| Local encoder | PTv3 encodes a spatial patch and produces local point features and class logits. |
| Scan-wide region reader | Partition the scan into 2 × 2 × 2 and 4 × 4 × 4 grids. Encode each occupied cell using its centroid, covariance, occupancy and scale. Each point reads the available regions to obtain a provisional class distribution. |
| Candidate-conditioned retrieval | Select the two highest-scoring classes. Combine the sum and absolute difference of their embeddings with the point and scan context. Use this query to select up to eight regions based on content and relative geometry. |
| Shared evidence reader | Score each candidate against the scan regions using shared weights. Add the difference in support to the first candidate's logit and subtract it from the second. The other class scores keep their pre-evidence values. |

## Model options

The default `carta` stage uses a margin gate with a cutoff of 0.60, up to eight regions per sparse read and an auxiliary loss weight of 0.20. The gate scales the pair correction and the two signed evidence updates.

Use `local`, `regions` or `candidates` to stop after the local encoder, the scan-wide read or the pair correction. The controls `no_identity`, `no_gate` and `no_aux` disable the joint class embeddings, margin gate and auxiliary supervision, respectively.

[Model implementation](../scripts/carta/model.py) · [Region geometry](../scripts/carta/regions.py) · [Configuration definitions](../scripts/paper/design.py)

### Run a matched comparison

Run these commands from the repository root for each dataset, fold and seed. Use `hera` and `3dita` with fold 0, and `imagespc` with folds 0 through 4. The three seeds are 17, 29 and 43. The final checkpoint is taken at 640 updates for Hera and 3200 for the other datasets.

```bash
ds=hera
fold=0
seed=17
for stage in carta candidates regions local; do
  envs/bench/bin/python scripts/train_carta.py "$ds" "$stage" --fold "$fold" --seed "$seed"
done
for arm in no_identity no_gate no_aux; do
  envs/bench/bin/python scripts/paper/worker.py "$ds" "$arm" "$fold" "$seed" trained
  envs/bench/bin/python scripts/paper/worker.py "$ds" "$arm" "$fold" "$seed" test
done
```

Stage runs are saved under `carta/runs/` and control runs under `carta/paper/runs/`. Each run directory includes its effective settings in `config.json`.

## Score a held-out scan

The evaluator covers each occupied voxel once and weights its prediction by the class histogram of the original points in that voxel. Rows of the confusion matrix are true classes and columns are predicted classes. Mean IoU averages classes with a nonempty union. Mean class accuracy (mAcc) averages recall over classes present in the ground truth. Overall accuracy (OA) is the fraction of correctly labeled points.

For the five-building protocol, pool all five test confusion matrices within a seed before computing metrics. The main comparison summarizes complete seeds 17, 29 and 43 using the mean and sample standard deviation. To generate the method-by-dataset table from local evaluations, run `envs/bench/bin/python scripts/report_main.py`. It refreshes `carta/reports/main-comparison.md` until all expected evaluations are available.

Run `python3 scripts/paper/check_tables.py` to validate complete runs and compute scores from the confusion matrices. Use `--dataset hera` to select a dataset or `--main-only` to evaluate CARTA alone.

The gated stage includes diagnostics in `result.json`. For a control, the `diagnostics` task compares the final output with predictions before evidence scoring and after shuffling relative geometry among occupied regions of the same scale. It also measures boundary mIoU, top-two ground-truth coverage, and the number of raw points corrected or newly misclassified by the evidence update. Run this after the matching `test` task.

## Monitor and export

Each training run records losses, the learning rate, pre-clipping gradient norms and the clipping multiplier. Layer snapshots record gradient L2, RMS, zero and nonfinite counts. Use TensorBoard to inspect the run directory. An exported checkpoint contains model weights, class names and the configuration required for prediction.

```bash
envs/bench/bin/python -m tensorboard.main --logdir carta/runs
envs/bench/bin/python scripts/export_carta.py \
  carta/runs/hera/carta/fold0_seed17 carta/weights/hera.pt
envs/bench/bin/python scripts/predict_carta.py \
  carta/weights/hera.pt scan_xyz.npy prediction.npz
```
