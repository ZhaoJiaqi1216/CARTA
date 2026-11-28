"""Maintain detached, resumable downloads and write a compact status snapshot."""
import collections
import json
import os
from pathlib import Path
import shlex
import subprocess
import time
from benchmark_scope import ACTIVE_DATASETS, BASELINE_TOTAL

ROOT = Path(__file__).resolve().parents[1]
os.chdir(ROOT)
DATASETS = {'hera': ('carta-hera', 3), '3dita': ('carta-3dita', 8),
            'imagespc': ('carta-imagespc', 4)}
DATASETS = {key: value for key, value in DATASETS.items() if key in ACTIVE_DATASETS}
plans = {d: json.loads(Path(f'scripts/{d}_files.json').read_text()) for d in DATASETS}
retry_after = {}

def alive(name):
    return subprocess.run(['tmux', 'has-session', '-t', '='+name], capture_output=True).returncode == 0

def ensure(name, command, cooldown=180):
    if alive(name) or time.monotonic() < retry_after.get(name, 0):
        return
    subprocess.run(['tmux', 'new-session', '-d', '-s', name, '-c', str(ROOT), command], check=True)
    retry_after[name] = time.monotonic()+cooldown

def snapshot():
    info = {}
    for ds, (session, workers) in DATASETS.items():
        files = plans[ds]
        finished = [r for r in files if Path(r['path']).is_file() and Path(r['path']).stat().st_size == r['size']]
        partial_bytes = 0
        complete_paths = {r['path'] for r in finished}
        for r in files:
            if r['path'] in complete_paths:
                continue
            part = Path(r['path']+'.partial')
            try:
                st=part.stat()
            except FileNotFoundError:
                continue
            partial_bytes += min(r['size'],st.st_size,st.st_blocks*512)
        if ds=='imagespc':
            for r in files:
                if r['path'] in complete_paths or r['size']<10_000_000: continue
                chunkdir=Path('downloads/imagespc-parts')/Path(r['path']).parts[2]
                for piece in chunkdir.glob('*'):
                    if piece.suffix not in ('.part','.incoming'):continue
                    try:partial_bytes+=piece.stat().st_size
                    except FileNotFoundError:pass
        ready = (Path('prepared')/ds/'READY').is_file()
        if len(finished) < len(files):
            script = ('scripts/fetch_imagespc.py' if ds == 'imagespc'
                      else f'scripts/fetch_files.py scripts/{ds}_files.json --workers {workers}')
            ensure(session, f'envs/bench/bin/python -u {script} >>logs/{ds}-retry.log 2>&1', 600)
        if not ready:
            if not alive('carta-prepare') and not (ds == '3dita' and alive('carta-prep-india')):
                cmd = f'envs/bench/bin/python -u scripts/prepare_points.py {shlex.quote(ds)}'
                ensure('carta-prep-'+ds, f'{cmd} >>logs/prepare-{ds}.log 2>&1', 120)
        info[ds] = dict(complete_files=len(finished), expected_files=len(files),
                        complete_file_bytes=sum(r['size'] for r in finished), partial_bytes_on_disk=partial_bytes, expected_bytes=sum(r['size'] for r in files),
                        prepared_scenes=sum(1 for _ in (Path('prepared')/ds).glob('*/meta.json')), ready_for_training=ready)
    states = collections.Counter()
    failures = []
    for job in Path('benchmarks/jobs').glob('*.json'):
        if job.stem.split('_', 1)[0] not in DATASETS:
            continue
        record = json.loads(job.read_text())
        states[record['status']] += 1
        if record['status'] == 'failed':
            failures.append(job.stem)
    measured = sum(1 for ds in DATASETS for _ in (Path('runs')/ds).glob('*/*/result.json'))
    total = BASELINE_TOTAL
    if measured < total:
        ensure('carta-benchmarks', 'export OMP_NUM_THREADS=3 OPENBLAS_NUM_THREADS=2 MKL_NUM_THREADS=3; flock -n benchmarks/queue.lock envs/bench/bin/python -u scripts/run_queue.py >>logs/queue.log 2>&1')
        ensure('carta-report', 'bash scripts/watch_report.sh >>logs/report.log 2>&1')
    status = dict(as_of_utc=time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime()),datasets=info,
                  completed_runs=measured,expected_runs=total,
                  job_states=dict(states),failed_jobs=failures)
    tmp=Path('benchmarks/status.partial');tmp.write_text(json.dumps(status,indent=2)+'\n')
    tmp.replace('benchmarks/status.json')
    return measured == total and all(i['complete_files']==i['expected_files'] for i in info.values())

if __name__ == '__main__':
    Path('logs').mkdir(exist_ok=True)
    Path('benchmarks').mkdir(exist_ok=True)
    while not snapshot():
        time.sleep(60)
    subprocess.run(['envs/bench/bin/python','scripts/report.py'],check=True)
