"""One GPU, three fixed seeds, metrics are emitted only by completed held-out evaluation."""
import json
import fcntl
import os
import time
import subprocess
from pathlib import Path
from benchmark_scope import ACTIVE_DATASETS as DATASETS, BASELINE_MODELS as MODELS, SEEDS, fold_count

ROOT=Path(__file__).resolve().parents[1]
os.chdir(ROOT)
jobroot=Path('benchmarks/jobs');jobroot.mkdir(exist_ok=True,parents=True)
def write_atomic(p,data):
    tmp=p.with_suffix('.partial');tmp.write_text(json.dumps(data,indent=2));tmp.replace(p)
def available(ds,model):
    if not (Path('prepared')/ds/'READY').is_file():return False
    return (Path('benchmarks/enabled')/model).is_file()
def run():
    Path('logs').mkdir(exist_ok=True)
    Path('carta').mkdir(exist_ok=True)
    while True:
        outstanding=0
        did_work=False
        for ds in DATASETS:
            for seed in SEEDS:
                for fold in range(fold_count(ds)):
                    for model in MODELS:
                        key=f'{ds}_{model}_f{fold}_s{seed}'
                        statusfile=jobroot/(key+'.json')
                        previous=json.loads(statusfile.read_text()) if statusfile.exists() else {}
                        out=Path('runs')/ds/model/f'fold{fold}_seed{seed}'/'result.json'
                        if out.exists():continue
                        outstanding+=1
                        if previous.get('status')=='failed' or not available(ds,model):continue
                        exe='envs/spt/bin/python' if model=='spt' else 'envs/bench/bin/python'
                        script='scripts/train_spt.py' if model=='spt' else 'scripts/train_baseline.py'
                        args=[exe,'-u',script,ds,model,'--fold',str(fold),'--seed',str(seed)]
                        log=Path('logs')/(key+'.log')
                        with Path('carta/gpu.lock').open('a') as gpu:
                            fcntl.flock(gpu,fcntl.LOCK_EX)
                            now=time.time();write_atomic(statusfile,dict(status='running',args=args,started=now))
                            with log.open('a') as f:code=subprocess.run(args,stdout=f,stderr=subprocess.STDOUT,check=False).returncode
                        status='completed' if code==0 and out.exists() else 'failed'
                        write_atomic(statusfile,dict(status=status,exit=code,started=now,finished=time.time(),log=str(log)))
                        print(key,status,code,flush=True);did_work=True
                        # A dependency or training failure needs one diagnosis, not a stack of failed copies.
                        if status=='failed':
                            enabled=Path('benchmarks/enabled')/model
                            if enabled.exists(): enabled.replace(enabled.with_suffix('.needs-review'))
                        break
                    if did_work:break
                if did_work:break
            if did_work:break
        if not outstanding:return
        if not did_work:time.sleep(25)
if __name__=='__main__':run()
