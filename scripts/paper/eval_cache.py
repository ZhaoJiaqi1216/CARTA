"""Cache the original disjoint test cores and their context without changing their order."""
import fcntl
import json
from pathlib import Path
import sys

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import numpy as np
from design import ROOT
from carta.evaluation import boundary_voxels
from train_baseline import Scene


def geometry(scene_dir,n):
    meta=json.loads((scene_dir/'meta.json').read_text())
    stamps=[(scene_dir/(k+'.npy')).stat() for k in ('pos','grid','counts')]
    signature='_'.join(str(x.st_mtime_ns) for x in stamps)
    version=ROOT/'eval-cache-v1'/scene_dir.parent.name/scene_dir.name/(f'{n}_'+signature)
    version.mkdir(parents=True,exist_ok=True)
    with (version/'build.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX)
        if not (version/'ready.json').is_file():
            scene=Scene(scene_dir)
            # The original generator emits variable-length rows for small scenes; store offsets.
            cores=[];ends=[0]
            with (version/'ids.i32').open('wb') as stream:
                for ids,core in scene.eval_parts(n):
                    ids.astype('<i4').tofile(stream)
                    cores.append(core);ends.append(ends[-1]+len(ids))
            assert sum(cores)==len(scene.pos)==meta['voxels'] and len(scene.pos)<2**31
            np.save(version/'cores.npy',np.asarray(cores,np.int32))
            np.save(version/'ends.npy',np.asarray(ends,np.int64))
            np.save(version/'boundary.npy',boundary_voxels(scene))
            tmp=version/'ready.tmp';tmp.write_text(json.dumps(dict(voxels=len(scene.pos),blocks=len(cores))))
            tmp.replace(version/'ready.json')
    return version


class CachedScene:
    def __init__(self,source,n):
        cache=geometry(source,n)
        self.pos=np.load(source/'pos.npy',mmap_mode='r')
        self.grid=np.load(source/'grid.npy',mmap_mode='r')
        self.counts=np.load(source/'counts.npy',mmap_mode='r')
        self.boundary=np.load(cache/'boundary.npy',mmap_mode='r')
        self.cores=np.load(cache/'cores.npy',mmap_mode='r')
        self.ends=np.load(cache/'ends.npy',mmap_mode='r')
        self.ids=np.memmap(cache/'ids.i32',dtype='<i4',mode='r')
        assert len(self.ids)==self.ends[-1] and self.cores.sum()==len(self.pos)
    def parts(self):
        for i,core in enumerate(self.cores):
            yield self.ids[self.ends[i]:self.ends[i+1]],int(core)


if __name__=='__main__':
    for ds,scans in [('hera',['test']),
                     ('3dita',sorted(i.name for i in Path('prepared/3dita').glob('Area_[56]_*'))),
                     ('imagespc',json.loads(Path('prepared/imagespc/READY').read_text()))]:
        for scan in scans:
            p=geometry(Path('prepared',ds,scan),2048)
            print(ds,scan,p,flush=True)
