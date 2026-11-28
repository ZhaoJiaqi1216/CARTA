#!/usr/bin/env bash
set -euo pipefail
cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.."
export PIP_CACHE_DIR="$PWD/cache/pip"
mkdir -p "$PIP_CACHE_DIR"
test -x envs/bench/bin/python || "${CARTA_PYTHON:-python3}" -m venv --system-site-packages envs/bench
envs/bench/bin/python -m pip install scipy scikit-learn plyfile laspy lazrs py7zr ninja h5py einops addict timm matplotlib tensorboard tqdm
envs/bench/bin/python -m pip freeze > envs/bench-packages.txt
