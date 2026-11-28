#!/usr/bin/env bash
set -euo pipefail
cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.."
w="$PWD"
export PIP_CACHE_DIR="$w/cache/pip" MAX_JOBS=3 TORCH_CUDA_ARCH_LIST="${TORCH_CUDA_ARCH_LIST:-7.5}" CUDA_HOME="${CUDA_HOME:-/usr/local/cuda}"
p="$w/envs/bench/bin/python"
"$p" -m pip install easydict pyyaml termcolor shortuuid tqdm
cd "$w/upstream/openpoints/cpp/pointnet2_batch"
"$p" -m pip install --no-build-isolation --no-deps .
"$p" -c 'import torch,pointnet2_batch_cuda; print("PointNeXt kernels ready")'
