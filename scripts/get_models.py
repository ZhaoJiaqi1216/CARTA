"""Fetch pinned upstream sources on the training host."""
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
import json
import subprocess
import sys
import tarfile
import tempfile

def run(entry):
    name,rec=entry
    path=Path('upstream')/name
    if (path/'.carta-upstream-revision').is_file():
        if (path/'.carta-upstream-revision').read_text().strip()!=rec['rev']:
            raise RuntimeError('Upstream revision differs: '+name)
        return
    path.parent.mkdir(exist_ok=True)
    with tempfile.TemporaryDirectory(dir=path.parent) as temp:
        tmp=Path(temp)
        url=f"https://codeload.github.com/{rec['repo']}/tar.gz/{rec['rev']}"
        subprocess.run(['curl','-fLsS','--connect-timeout','25','--retry','4','-o',str(tmp/'source.tgz'),url],check=True)
        with tarfile.open(tmp/'source.tgz') as archive:
            archive.extractall(tmp/'src',filter='data') if sys.version_info >= (3,12) else archive.extractall(tmp/'src')
        source=next((tmp/'src').iterdir())
        (source/'.carta-upstream-revision').write_text(rec['rev']+'\n')
        source.rename(path)
        print('ready',name,rec['rev'],flush=True)

if __name__=='__main__':
    data=json.loads(Path(sys.argv[1]).read_text())
    with ThreadPoolExecutor(max_workers=6) as pool:list(pool.map(run,data.items()))
