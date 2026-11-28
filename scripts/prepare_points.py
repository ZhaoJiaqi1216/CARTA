"""Build label-independent, centimeter voxel geometry and raw-point label histograms."""
import argparse
import json
import os
from pathlib import Path
import tempfile
import numpy as np

LABELS = {
    'hera': ['architrave','capital','column','stylobate','stereobate'],
    'imagespc': ['arch','column','moulding','floor','door_window','wall','stair','vault','roof','other'],
    '3dita': ['Walls','Mandapa','Shikhara','Garbhagriha','Amalaka'],
}
ITALY = ['1_SC','2_OSA','3_SS','4_CG','5_CB']
GRID = 0.02

def sources(dataset):
    base=Path('data')/dataset
    if dataset=='hera':
        return [(split,[(base/('Box_'+filename+'.txt'),-1,None)]) for split,filename in [('train','Training'),('test','Evaluation')]]
    if dataset=='imagespc':
        return [(b,[(base/b/'2_PointCloud/1_point_cloud.txt',6,None)]) for b in ITALY]
    if dataset=='3dita':
        entries=json.loads(Path('scripts/3dita_files.json').read_text())
        result={}
        for record in entries:
            path=Path(record['path'])
            if path.parent.name not in ('Annotations','Anotations'): continue
            class_name=path.stem.rsplit('_',1)[0]
            temple=path.parents[1]; name='_'.join([temple.parent.name,temple.name])
            result.setdefault(name,[]).append((path,None,LABELS[dataset].index(class_name)))
        if len(result)!=47:raise ValueError(f'expected 47 structures, got {len(result)}')
        return sorted(result.items())
    raise ValueError(dataset)

def read_scene(inputs):
    pieces=[]
    for path,col,fixed in inputs:
        with path.open('rb') as f:
            header=f.readline().decode(errors='replace').strip()
        skip=int(header.startswith(('/','#','X ')))
        columns=(0,1,2) if fixed is not None else (0,1,2,col)
        a=np.loadtxt(path,usecols=columns,dtype=np.float64,skiprows=skip,ndmin=2)
        if fixed is not None:
            y=np.full(len(a),fixed,dtype=np.int16)
        else:
            if not np.all(a[:,3]==a[:,3].astype(np.int16)):raise ValueError('Non-integer labels '+str(path))
            y=a[:,3].astype(np.int16)
        pieces.append((a[:,:3],y))
    return np.concatenate([p[0] for p in pieces]),np.concatenate([p[1] for p in pieces])

def save_scene(out, xyz, y, classes, ignored=None):
    if not np.isfinite(xyz).all() or y.min()<0 or y.max()>=classes:raise ValueError(f'invalid coordinates or labels {out}')
    origin=xyz.min(axis=0)
    local=xyz-origin
    ijk=np.floor(local/GRID).astype(np.int64)
    dims=tuple(ijk.max(0)+1)
    key=np.ravel_multi_index(ijk.T,dims)
    ids,inv=np.unique(key,return_inverse=True)
    inv=inv.ravel()
    grid=np.column_stack(np.unravel_index(ids,dims)).astype(np.int32)
    points_per_cell=np.bincount(inv)
    pos=np.column_stack([np.bincount(inv,weights=local[:,d])/points_per_cell for d in range(3)]).astype(np.float32)
    counts=np.bincount(inv*classes+y,minlength=len(ids)*classes).reshape(-1,classes).astype(np.int32)
    assert int(counts.sum())==len(y)
    with tempfile.TemporaryDirectory(dir=out.parent) as tmp:
        tmp=Path(tmp)
        np.save(tmp/'pos.npy',pos);np.save(tmp/'grid.npy',grid);np.save(tmp/'counts.npy',counts)
        (tmp/'meta.json').write_text(json.dumps(dict(raw_points=len(y), source_points=len(y)+sum((ignored or {}).values()), ignored_label_counts=ignored or {}, voxels=len(pos),origin=origin.tolist(),grid_m=GRID,class_counts=counts.sum(0).tolist()),indent=2))
        os.rename(tmp,out)
    print('ready',out,len(y),len(pos),flush=True)

def prepare(ds):
    root=Path('prepared')/ds
    root.mkdir(parents=True,exist_ok=True)
    records=sources(ds)
    for name,inputs in records:
        out=root/name
        if (out/'meta.json').is_file() or any(not path.is_file() for path,_,_ in inputs):continue
        xyz,y=read_scene(inputs)
        ignored={}
        if ds=='imagespc':
            valid=y!=10
            if not valid.all():
                ignored['10']=int((~valid).sum())
                xyz,y=xyz[valid],y[valid]
                print('excluded non-component ID 10',name,ignored['10'],flush=True)
        save_scene(out,xyz,y,len(LABELS[ds]),ignored)
    if all((root/name/'meta.json').is_file() for name,_ in records):
        (root/'READY').write_text(json.dumps([name for name,_ in records]))
        return True
    return False
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('dataset',choices=['hera','imagespc','3dita']); d=p.parse_args().dataset
    raise SystemExit(0 if prepare(d) else 75)
