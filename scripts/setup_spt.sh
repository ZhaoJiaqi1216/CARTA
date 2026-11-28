#!/usr/bin/env bash
set -euo pipefail
cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.."
rootdir="$PWD"
export CONDA_PKGS_DIRS="$rootdir/cache/conda" PIP_CACHE_DIR="$rootdir/cache/pip"
export TORCH_CUDA_ARCH_LIST="${TORCH_CUDA_ARCH_LIST:-7.5}" MAX_JOBS=4
conda=${CARTA_CONDA:-conda}
prefix="$rootdir/envs/spt"
if [ ! -x "$prefix/bin/python" ]; then
  "$conda" create -y -p "$prefix" --override-channels -c conda-forge python=3.10 pip
fi
export PATH="$prefix/bin:$PATH"
python -m pip install 'numpy<2' torch==2.2.0 torchvision==0.17.0
python -c 'import torch; print(torch.__version__,torch.version.cuda); assert torch.version.cuda=="12.1"; print(torch.rand(3,device="cuda"))'
python -m pip install scipy
python -m pip install --no-index --no-deps --only-binary=:all: -f https://data.pyg.org/whl/torch-2.2.0+cu121.html pyg_lib torch_scatter torch_cluster
python -m pip install 'torch_geometric==2.3.0' 'torchmetrics==0.11.4' 'pytorch-lightning>=2.0,<2.4' 'open3d>=0.16,<0.20' pgeof pycut-pursuit pygrid-graph torch-ransac3d plotly==5.9.0 matplotlib colorhash seaborn numba h5py pyrootutils hydra-core hydra-colorlog hydra-submitit-launcher 'rich<=14' torch_tb_profiler wandb gdown ipyfilechooser ninja plyfile ipywidgets ipykernel
