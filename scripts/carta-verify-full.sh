#!/usr/bin/env bash
set -euo pipefail
cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.."
run=carta/runs/hera/carta/fold0_seed17
while [ ! -f "$run/result.json" ]; do sleep 12; done
envs/bench/bin/python scripts/export_carta.py "$run" carta/weights/CARTA-Hera-seed17.pt
envs/bench/bin/python scripts/plot_carta.py "$run" carta/reports/gradient_monitor_A3.png
env OMP_NUM_THREADS=2 envs/bench/bin/python - <<'PY'
from pathlib import Path
import sys,tempfile,json
import numpy as np
sys.path.insert(0,'scripts')
from predict_carta import predict
with tempfile.TemporaryDirectory(dir='carta') as d:
    d=Path(d)
    data=np.loadtxt('data/hera/Box_Evaluation.txt',usecols=(0,1,2,-1))
    np.save(d/'input.npy',data[:,:3])
    predict(Path('carta/weights/CARTA-Hera-seed17.pt'),d/'input.npy',d/'output.npz')
    with np.load(d/'output.npz') as p:
        y=p['labels'].astype('i8')
        assert len(y)==61514 and np.all((p['confidence']>=0)&(p['confidence']<=1))
        cm=np.bincount(data[:,3].astype('i8')*5+y,minlength=25).reshape(5,5)
        exp=json.loads(Path('carta/runs/hera/carta/fold0_seed17/result.json').read_text())['metrics']['confusion']
        assert np.array_equal(cm,exp)
        print('Exported A3 weights verified against the complete 61,514-point confusion matrix.',flush=True)
PY
sha256sum carta/weights/CARTA-Hera-seed17.pt >carta/reports/Hera_seed17_weights.sha256
