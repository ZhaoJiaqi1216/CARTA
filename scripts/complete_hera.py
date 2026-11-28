"""Independently fetch the remaining ranges of slow label files, verifying Mendeley SHA256."""
import concurrent.futures
import hashlib
import json
import os
import subprocess
from pathlib import Path
ds=json.loads(Path('scripts/hera_files.json').read_text())
def one(r):
    p=Path(r['path'])
    if p.is_file():return
    stage=Path('downloads/hera-ranges')/p.stem;stage.mkdir(parents=True,exist_ok=True)
    src=p.with_name(p.name+'.partial')
    start=stage/'prefix'
    if not start.exists():
        offset=src.stat().st_size if src.exists() else 0
        tmp=start.with_suffix('.tmp')
        with tmp.open('wb') as w:
            if offset:
                with src.open('rb') as f:w.write(f.read(offset))
        tmp.replace(start)
    offset=start.stat().st_size
    size=r['size']
    step=384*1024
    def piece(bounds):
        lo,hi=bounds;out=stage/str(lo)
        if out.exists() and out.stat().st_size==hi-lo+1:return out
        subprocess.run(['curl','-fsSL','--retry-all-errors','--retry-delay','3','--retry','7','--max-time','180','-r',f'{lo}-{hi}','-o',str(out),r['url']],check=True)
        if out.stat().st_size!=hi-lo+1:raise ValueError('bad range')
        return out
    spans=[(lo,min(lo+step,size)-1) for lo in range(offset,size,step)]
    with concurrent.futures.ThreadPoolExecutor(max_workers=3) as pool:others=list(pool.map(piece,spans))
    tmp=stage/'combined'
    with tmp.open('wb') as w:
        for part in [start]+others:w.write(part.read_bytes())
    if tmp.stat().st_size!=size or hashlib.sha256(tmp.read_bytes()).hexdigest()!=r['sha256']:raise ValueError('failed SHA256 '+p.name)
    os.replace(tmp,p);print('verified',p,flush=True)
with concurrent.futures.ThreadPoolExecutor(max_workers=2) as pool:list(pool.map(one,ds))
