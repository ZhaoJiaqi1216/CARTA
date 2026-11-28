"""Run all preregistered ablations; arbitrate one GPU with the baseline queue."""
import fcntl
import json
import os
import subprocess
import time
from pathlib import Path
from benchmark_scope import ACTIVE_DATASETS as DATASETS, SEEDS, fold_count

STAGES=('local','regions','candidates','carta')
PROJECT=Path(__file__).resolve().parents[1]


def jobs():
    # Establish a three-seed diagnostic on Hera before the larger building transfers.
    if 'hera' in DATASETS:
        for seed in SEEDS:
            for stage in STAGES:
                yield 'hera',stage,0,seed
    for seed in SEEDS:
        for fold in range(5):
            for ds in DATASETS:
                if ds == 'hera' or fold >= fold_count(ds):continue
                for stage in STAGES:
                    yield ds,stage,fold,seed


def directory(job):
    ds,stage,fold,seed=job
    return Path('carta/runs')/ds/stage/f'fold{fold}_seed{seed}'


def write_status(path,data):
    tmp=path.with_suffix('.tmp');tmp.write_text(json.dumps(data,indent=2));tmp.replace(path)


def run(job):
    ds,stage,fold,seed=job
    out=directory(job);out.mkdir(parents=True,exist_ok=True)
    if (out/'result.json').exists():return
    status=out/'job.json'
    args=['envs/bench/bin/python','-u','scripts/train_carta.py',ds,stage,'--fold',str(fold),'--seed',str(seed)]
    attempts=json.loads(status.read_text()).get('attempts',0)+1 if status.exists() else 1
    start=time.time()
    write_status(status,dict(state='running',started=start,pid=os.getpid(),args=args,attempts=attempts))
    log=Path('carta/logs')/f'{ds}_{stage}_f{fold}_s{seed}.log'
    with log.open('a') as h:
        rc=subprocess.run(args,stdout=h,stderr=subprocess.STDOUT).returncode
    ok=rc==0 and (out/'result.json').exists()
    write_status(status,dict(state='complete' if ok else 'failed',exit=rc,started=start,
                             finished=time.time(),log=str(log),attempts=attempts))
    if not ok:print(f'{job} failed, attempt {attempts}; details in {log}',flush=True)


def main():
    os.chdir(PROJECT)
    Path("carta/logs").mkdir(parents=True, exist_ok=True)
    # Finish the main-table arms before remaining ablations; keep every registered run.
    dataset_order = DATASETS
    suite=sorted(jobs(),key=lambda job: (job[1]!='carta',dataset_order.index(job[0])))
    assert len(suite) == len(set(suite)) == len(STAGES) * len(SEEDS) * sum(map(fold_count, DATASETS))
    while True:
        todo=[j for j in suite if not (directory(j)/'result.json').exists()]
        if not todo:return
        ready=[]
        for j in todo:
            if not (Path('prepared')/j[0]/'READY').exists():continue
            file=directory(j)/'job.json'
            previous=json.loads(file.read_text()) if file.exists() else {}
            if previous.get('state')=='failed' and previous.get('attempts',0)>=2:continue
            ready.append(j)
        if not ready:
            time.sleep(50);continue
        # A short Hera block acquires the lock once; thereafter each building job yields it.
        group=[j for j in ready if j[0]=='hera'] or ready[:1]
        with Path('carta/gpu.lock').open('a') as gpu:
            fcntl.flock(gpu,fcntl.LOCK_EX)
            for job in group:run(job)


if __name__=='__main__':main()
