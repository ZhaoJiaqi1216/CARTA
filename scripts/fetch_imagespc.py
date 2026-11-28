"""Resume existing sequential transfers and parallelize verified HTTP ranges."""
import concurrent.futures
import hashlib
import itertools
import json
import subprocess
from pathlib import Path
from fetch_files import fetch

plans=json.loads(Path('scripts/imagespc_files.json').read_text())
root=Path('downloads/imagespc-parts')
root.mkdir(exist_ok=True,parents=True)
large=[]
for rec in plans:
    out=Path(rec['path'])
    if out.exists():continue
    if rec['size']<10_000_000:
        fetch(rec)
        continue
    out.parent.mkdir(parents=True,exist_ok=True)
    prefix=out.with_name(out.name+'.partial')
    stage=root/out.parts[2];stage.mkdir(exist_ok=True)
    size0=prefix.stat().st_size if prefix.exists() else 0
    offset=stage/'start'
    if offset.exists() and int(offset.read_text())!=size0:
        raise RuntimeError(f'{out}: existing prefix size changed')
    offset.write_text(str(size0))
    ranges=[]
    for lo in range(size0,rec['size'],8<<20):
        hi=min(lo+(8<<20),rec['size'])-1
        ranges.append((lo,hi,stage/f'{lo:012}.part',rec['url']))
    large.append((rec,out,prefix,stage,ranges))

def piece(job):
    lo,hi,p,url=job
    if p.is_file() and p.stat().st_size==hi-lo+1:return
    tmp=p.with_suffix('.incoming');headers=p.with_suffix('.headers')
    cmd=['curl','-fsSL','--retry-all-errors','--retry','4','--retry-delay','4',
         '--connect-timeout','25','--speed-time','120','--speed-limit','256','--max-time','900',
         '-r',f'{lo}-{hi}','-D',str(headers),'-o',str(tmp),url]
    subprocess.run(cmd,check=True)
    expected=f'content-range: bytes {lo}-{hi}/'
    if tmp.stat().st_size!=hi-lo+1 or expected not in headers.read_text(errors='replace').lower():
        raise ValueError(f'{p}: publisher range mismatch')
    tmp.replace(p);headers.unlink(missing_ok=True)

def finish(entry):
    rec,out,prefix,stage,ranges=entry
    h=hashlib.sha256();tmp=stage/'combined.tmp'
    with tmp.open('wb') as dest:
        for p in ([prefix] if prefix.exists() else [])+[t[2] for t in ranges]:
            with p.open('rb') as src:
                for data in iter(lambda:src.read(4<<20),b''):
                    dest.write(data);h.update(data)
    if tmp.stat().st_size!=rec['size'] or h.hexdigest()!=rec['sha256']:
        # Next attempt obtains a fresh copy, preserving the failed reconstruction for diagnosis.
        quarantine=stage.with_name(stage.name+'-failed-'+h.hexdigest()[:12])
        stage.rename(quarantine)
        if prefix.is_file():prefix.rename(quarantine/'original-prefix')
        raise ValueError(f'{out}: publisher SHA-256 mismatch')
    tmp.replace(out)
    prefix.unlink(missing_ok=True)
    for _,_,p,_ in ranges:p.unlink(missing_ok=True)
    print('verified',out,h.hexdigest(),flush=True)

futures={}
with concurrent.futures.ThreadPoolExecutor(max_workers=10) as pool:
    left={str(e[1]):len(e[4]) for e in large}
    for es in itertools.zip_longest(*(e[4] for e in large)):
        for e,task in zip(large,es):
            if task is not None:futures[pool.submit(piece,task)]=e
    for f in concurrent.futures.as_completed(futures):
        entry=futures[f];f.result()
        k=str(entry[1]);left[k]-=1
        if left[k]==0:finish(entry)
    for e in large:
        if not e[4]:finish(e)
print('ALL VERIFIED',len(plans),flush=True)
