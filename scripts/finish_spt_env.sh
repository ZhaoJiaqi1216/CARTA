#!/usr/bin/env bash
set -euo pipefail
cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.."
export PIP_CACHE_DIR="$PWD/cache/pip"
p=envs/spt/bin/python
"$p" -m pip install 'setuptools<81' 'numpy<2' 'plyfile<1.1.3' torch-graph-components GitPython
"$p" -m pip freeze > envs/spt-packages.txt
"$p" -c 'import sys;sys.path.insert(0,"scripts");import train_spt; m,*_=train_spt.setup("hera"); print("SPT constructed",sum(p.numel() for p in m.parameters()))'
