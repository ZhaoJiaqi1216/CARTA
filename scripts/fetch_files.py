"""Fetch published benchmark files into relative paths, with restart and integrity checks."""
import argparse
import concurrent.futures
import hashlib
import json
import os
import pathlib
import subprocess

def fetch(item):
    path = pathlib.Path(item['path'])
    path.parent.mkdir(parents=True, exist_ok=True)
    hash_name = next((name for name in ('sha256','md5') if item.get(name)), None)
    def valid(p):
        if not p.exists() or p.stat().st_size != item['size']:
            return False
        if hash_name:
            h = hashlib.new(hash_name)
            with p.open('rb') as f:
                for buf in iter(lambda: f.read(4 << 20), b''):
                    h.update(buf)
            if h.hexdigest() != item[hash_name]:
                return False
        if 'crc' in item:
            import zlib
            crc = 0
            with p.open('rb') as f:
                for buf in iter(lambda: f.read(4 << 20), b''):
                    crc = zlib.crc32(buf,crc)
            return crc == item['crc']
        return True
    if valid(path): return
    partial = path.with_name(path.name+'.partial')
    print('fetch',path,flush=True)
    cmd=['curl','--fail','--silent','--show-error','--location','--connect-timeout','25','--speed-time','120','--speed-limit','256','--retry','5','--retry-delay','8','--continue-at','-','--output',str(partial),item['url']]
    for attempt in range(2):
        if valid(partial):
            partial.replace(path);print('verified',path,flush=True);return
        status = subprocess.run(cmd,check=False).returncode
        if status == 0 and valid(partial):
            partial.replace(path);print('verified',path,flush=True);return
        if status in (0,33,36) and partial.exists():
            partial.replace(partial.with_name(partial.name+'.invalid'))
        if status not in (0,18,33,36,56,28):break
    raise RuntimeError(f'{path}: HTTP transfer or content verification failed')

if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('manifest',type=pathlib.Path)
    parser.add_argument('--workers',type=int,default=3)
    args=parser.parse_args()
    records=json.loads(args.manifest.read_text())
    if args.manifest.name=='3dita_files.json':
        records.sort(key=lambda r: pathlib.Path(r['path']).parent.name not in ('Annotations','Anotations'))
    errors=[]
    with concurrent.futures.ThreadPoolExecutor(max_workers=args.workers) as pool:
        futures={pool.submit(fetch,r):r for r in records}
        for f in concurrent.futures.as_completed(futures):
            try: f.result()
            except Exception as e: errors.append(str(e));print('FAILED',e,flush=True)
    if errors: raise SystemExit(f'{len(errors)} incomplete files')
    print('ALL VERIFIED',len(records),flush=True)
