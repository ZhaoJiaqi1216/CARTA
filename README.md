# CARTA

**Candidate-Aware Relational Transformer for Architecture** segments 3D scans of historic buildings into architectural components. At a junction, an arch and a vault can have nearly identical local curvature. CARTA uses the two leading class predictions at a point to retrieve regions from the same scan and compare the spatial evidence for each interpretation.

## Installation

Run the commands below from the repository root on Linux with an NVIDIA GPU. Start with a Python interpreter that has CUDA-enabled PyTorch. The setup script uses that interpreter to create `envs/bench`. Set `CARTA_PYTHON` to select it explicitly. Install the `spconv` build matching your CUDA environment for the PTv3 backbone.

```bash
bash scripts/setup_base.sh
envs/bench/bin/python scripts/get_models.py scripts/upstream.json

# Example for a CUDA 12.6 environment
envs/bench/bin/python -m pip install spconv-cu126
```

## Prepare a dataset

| Dataset | CLI name | Evaluation split | Source |
|---|---|---|---|
| Temple of Hera | `hera` | Five component classes. Train on Box_Training and evaluate on Box_Evaluation, two labeled regions of the same temple. | [Mendeley Data](https://data.mendeley.com/datasets/ydpn8xnx24/1) |
| 3DITA | `3dita` | Five classes. Areas 1–4 are used for training, Area 5 for validation and Area 6 for testing. | [Zenodo](https://zenodo.org/records/17295322) |
| Images and Point Clouds | `imagespc` | Ten component classes across five Italian buildings. Each fold holds out one building for testing and a second for validation. Fold indices are 0–4. | [Zenodo](https://zenodo.org/records/14626611) |

Download and prepare the dataset you want to use. The model reads geometry in metres. Preprocessing records a class histogram for every 2 cm voxel so that each original labeled point contributes to evaluation. On the Italian collection, semantic colors are excluded from the inputs and label 10 lies outside the ten-class vocabulary.

```bash
envs/bench/bin/python scripts/fetch_files.py scripts/hera_files.json
envs/bench/bin/python scripts/prepare_points.py hera

envs/bench/bin/python scripts/fetch_files.py scripts/3dita_files.json
envs/bench/bin/python scripts/prepare_points.py 3dita

envs/bench/bin/python scripts/fetch_imagespc.py
envs/bench/bin/python scripts/prepare_points.py imagespc
```

## Train and evaluate

The following example trains the paper model on Hera and evaluates the final checkpoint on the held-out region. The configuration name `no_gate` selects a unit-weight candidate update. Training and testing take the same dataset, configuration, fold and seed.

```bash
envs/bench/bin/python scripts/paper/worker.py hera no_gate 0 17 trained
envs/bench/bin/python scripts/paper/worker.py hera no_gate 0 17 test

# DGCNN on the same split
envs/bench/bin/python scripts/train_baseline.py hera dgcnn --fold 0 --seed 17
```

The baseline runner also supports `ptv3`, `pointnext` and `litept`. Build the PointNeXt CUDA operators with `bash scripts/setup_pointnext.sh`. SPT uses its own environment and training entry point.

```bash
bash scripts/setup_spt.sh
bash scripts/finish_spt_env.sh
envs/spt/bin/python scripts/train_spt.py hera spt --fold 0 --seed 17
```

## Segment a new scan

Save XYZ coordinates in metres as an `N × 3` NumPy array. Predictions follow the original point order. The output contains `labels`, `confidence` and `class_names` for the trained vocabulary.

```bash
envs/bench/bin/python scripts/predict_carta.py \
  carta/paper/runs/hera/no_gate/fold0_seed17 scan_xyz.npy prediction.npz
```

The [method guide](carta/METHOD.md) describes the modules, ablations, scoring and gradient monitoring. Downloaded scans, checkpoints, predictions, logs and generated reports are local outputs and are excluded from version control.

## License

CARTA source code is available under the [MIT License](LICENSE). The setup scripts fetch third-party model implementations at the [pinned revisions](scripts/upstream.json). Those implementations and the datasets listed above retain their respective licenses.
