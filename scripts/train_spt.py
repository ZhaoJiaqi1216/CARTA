"""Run the official SPT-2 architecture and cut-pursuit preprocessing on labeled heritage clouds."""
import argparse
import copy
import fcntl
import hashlib
import json
import math
import os
import random
import sys
import types
os.environ.setdefault('OMP_NUM_THREADS', '3')
os.environ.setdefault('MKL_NUM_THREADS', '3')
from pathlib import Path
import numpy as np
from scipy.spatial import cKDTree
import torch
from prepare_points import LABELS, GRID
from train_baseline import scores,split_names,atomic_save

ROOT=Path.cwd()
UP=ROOT/'upstream/spt'

def frnn_grid_points(query,search,K,r):
    """Exact bounded, sorted Euclidean neighbors with FRNN squared-distance conventions."""
    k=int(K.item()) if torch.is_tensor(K) else int(K)
    rad=float(r.item()) if torch.is_tensor(r) else float(r)
    dist=[];idx=[]
    for q,s in zip(query.detach().cpu().numpy(),search.detach().cpu().numpy()):
        dd,ii=cKDTree(s).query(q,k=list(range(1,k+1)),distance_upper_bound=rad,workers=3)
        bad=~np.isfinite(dd);ii[bad]=-1;dd[bad]=-1
        dist.append(np.where(bad,-1.,dd*dd).astype(np.float32));idx.append(ii)
    return torch.as_tensor(np.stack(dist),device=query.device),torch.as_tensor(np.stack(idx),device=query.device),None,None

class TwoLevelCutPursuit:
    def __init__(self,transform):
        self.transform=transform
    def __call__(self,data):
        for factor in (1.,4.,16.,64.):
            part=copy.copy(self.transform)
            if factor>1:
                part.regularization=[v/factor for v in self.transform.regularization]
                part.spatial_weight=[v*factor for v in self.transform.spatial_weight]
            result=part(data.clone())
            if result.absolute_num_levels>=3 and min(result[i].num_nodes for i in (1,2))>=2:
                if factor>1:print('Refined a collapsed cut-pursuit hierarchy, factor',factor,flush=True)
                return result
        raise ValueError('Cut pursuit could not build two nontrivial levels for this spatial block')

class BuildingElevationFallback:
    def __init__(self, transform):
        self.transform=transform
    def __call__(self,data):
        try:
            result=self.transform(data)
        except TypeError as exc:
            if "'NoneType' object is not subscriptable" not in str(exc):raise
        else:
            if torch.isfinite(result.elevation).all():return result
        # A vertical or ground-free tile may not admit the upstream RANSAC plane.
        # The input heights are expressed relative to the building's minimum Z.
        data.elevation=data.pos[:,2:3]/self.transform.scale
        return data

def setup(ds):
    sys.path.insert(0,str(UP));os.environ['PROJECT_ROOT']=str(UP)
    # Radius-neighbor backend only. The official CutPursuitPartition and SPT layers remain unchanged.
    optional=types.ModuleType('src.dependencies.FRNN')
    optional.frnn=types.SimpleNamespace(frnn_grid_points=frnn_grid_points)
    sys.modules['src.dependencies.FRNN']=optional
    from hydra import compose,initialize_config_dir
    from hydra.utils import instantiate
    from omegaconf import OmegaConf,ListConfig
    from src.transforms import instantiate_transforms
    if not OmegaConf.has_resolver('eval'):
        OmegaConf.register_new_resolver('eval',lambda x:eval(x,{'ListConfig':ListConfig}))
    levels=[] if ds=='hera' else ['datamodule.pcp_regularization=[0.1,0.2]','datamodule.pcp_spatial_weight=[0.1,0.01]','datamodule.pcp_cutoff=[10,30]','datamodule.graph_gap=[5,30]','datamodule.graph_chunk=[1000000,100000]']
    with initialize_config_dir(version_base='1.2',config_dir=str(UP/'configs')):
        cfg=compose(config_name='train',overrides=['datamodule=semantic/dales','model=semantic/spt-2',
          'datamodule.num_classes='+str(len(LABELS[ds])),'datamodule.trainval=false','datamodule.val_on_test=false',
          'datamodule.point_hf=[linearity,planarity,scattering,verticality,elevation]',
          'datamodule.voxel=0.02','datamodule.sample_segment_by_class=false','model.weighted_loss=false']+levels)
    pre=[t for t in cfg.datamodule.pre_transform if t.transform not in ('GridSampling3D','SaveNodeIndex')]
    pre=instantiate_transforms(pre)
    if ds!='hera':
        wrappers={'GroundElevation':BuildingElevationFallback,'CutPursuitPartition':TwoLevelCutPursuit}
        pre.transforms=[wrappers[type(t).__name__](t) if type(t).__name__ in wrappers else t for t in pre.transforms]
    return (instantiate(cfg.model),pre,instantiate_transforms(cfg.datamodule.on_device_train_transform),instantiate_transforms(cfg.datamodule.on_device_test_transform))

def load_graph(path):
    from src.data import NAG
    point_keys=['pos','pos_offset','y','super_index','linearity','planarity','scattering','verticality','elevation']
    return NAG.load(str(path),keys_low=point_keys)

def partition_tiles(pos,n=120000):
    stack=[np.arange(len(pos))]
    while stack:
        idx=stack.pop()
        if len(idx)<=n:yield idx;continue
        p=pos[idx];j=int(np.ptp(p,axis=0).argmax());k=len(p)//2;ar=np.argpartition(p[:,j],k)
        stack.extend((idx[ar[k:]],idx[ar[:k]]))

def prepare_cache(ds,names,transform):
    from src.data import Data
    all_tiles=[]
    for name in names:
        path=ROOT/'prepared'/ds/name
        dest=ROOT/'spt_graphs'/('v1' if ds=='hera' else 'v2')/ds/name;dest.mkdir(exist_ok=True,parents=True)
        manifest=dest/'tiles.json'
        with (dest/'prepare.lock').open('a') as lock:
            fcntl.flock(lock,fcntl.LOCK_EX)
            if not manifest.exists():
                pos=np.load(path/'pos.npy',mmap_mode='r');counts=np.load(path/'counts.npy',mmap_mode='r')
                record=[]
                for j,idx in enumerate(partition_tiles(pos)):
                    f=dest/f'tile{j}.h5';record.append(f.name)
                    if f.exists():continue
                    if ds!='hera':
                        seed=int.from_bytes(hashlib.sha256(f'{ds}/{name}/{j}'.encode()).digest()[:4],'little')
                        torch.manual_seed(seed);np.random.seed(seed);random.seed(seed)
                    x=torch.as_tensor(np.array(pos[idx]));hist=torch.as_tensor(np.array(counts[idx]),dtype=torch.long)
                    hist=torch.nn.functional.pad(hist,(0,1))
                    graph=transform(Data(pos=x,y=hist))
                    assert int(graph[1].y.sum())==int(hist.sum())
                    tmp=f.with_suffix('.partial');graph.save(str(tmp));os.replace(tmp,f)
                tmp=manifest.with_suffix('.partial');tmp.write_text(json.dumps(record));tmp.replace(manifest)
            all_tiles.extend((name,dest/f) for f in json.loads(manifest.read_text()))
    return all_tiles

def run(a):
    from functools import lru_cache
    torch.set_num_threads(3)
    # Partition is label-independent, shared across seeds and splits.
    torch.manual_seed(730);np.random.seed(730);random.seed(730)
    net,pre,train_t,eval_t=setup(a.dataset)
    from src.data import NAG,NAGBatch
    ds=a.dataset;root=ROOT/'prepared'/ds;names=json.loads((root/'READY').read_text())
    train,val,test=split_names(ds,a.fold,names)
    assert set(train).isdisjoint(test) and set(train).isdisjoint(val)
    out=ROOT/'runs'/ds/'spt'/f'fold{a.fold}_seed{a.seed}';out.mkdir(exist_ok=True,parents=True)
    if (out/'result.json').exists():return
    tr=prepare_cache(ds,train,pre);te=prepare_cache(ds,test,pre)
    k=len(LABELS[ds]);steps=640 if ds=='hera' else 3200
    config=dict(dataset=ds,model='spt',seed=a.seed,fold=a.fold,train=train,validation_reserved=val,test=test,train_steps=steps,features='XYZ-derived geometric features; cut-pursuit, SPT-2',grid_m=GRID,max_tile_voxels=120000,neighbor_backend='exact cKDTree with FRNN returned squared-distance convention',source=json.loads((ROOT/'scripts/upstream.json').read_text())['spt'])
    config['ground_elevation']='DALES RANSAC' if ds=='hera' else 'DALES RANSAC with building-height fallback for degenerate tiles'
    (out/'config.json').write_text(json.dumps(config,indent=2))
    torch.manual_seed(a.seed);np.random.seed(a.seed);random.seed(a.seed)
    net,_,_,_=setup(ds);net.cuda().train()
    optimizer=torch.optim.AdamW(net.parameters(),lr=.001,weight_decay=.01)
    start=0;last=out/'last.pt'
    if last.exists():
        ck=torch.load(last,map_location='cpu')
        net.net.load_state_dict(ck['backbone']);net.head.load_state_dict(ck['head']);optimizer.load_state_dict(ck['optimizer'])
        random.setstate(ck['python']);np.random.set_state(ck['numpy']);torch.set_rng_state(ck['rng']);torch.cuda.set_rng_state(ck['cuda']);start=ck['step'];del ck
    @lru_cache(maxsize=3)
    def load(p):return load_graph(p)
    for i in range(start,steps):
        name,path=random.choice(tr)
        graph=NAGBatch.from_nag_list([load(path).clone()]).cuda()
        graph=train_t(graph)
        optimizer.zero_grad(set_to_none=True)
        loss,_=net.model_step(graph)
        if not torch.isfinite(loss):raise FloatingPointError('SPT loss is not finite')
        optimizer.param_groups[0]['lr']=.001*(.02+.98*(1+math.cos(math.pi*i/steps))*.5)
        loss.backward();torch.nn.utils.clip_grad_norm_(net.parameters(),5.,error_if_nonfinite=True);optimizer.step()
        if i==0 or (i+1)%40==0:print('step',i+1,'loss',float(loss.item()),flush=True)
        if (i+1)%200==0 or i+1==steps:
            atomic_save(dict(step=i+1,backbone=net.net.state_dict(),head=net.head.state_dict(),optimizer=optimizer.state_dict(),python=random.getstate(),numpy=np.random.get_state(),rng=torch.get_rng_state(),cuda=torch.cuda.get_rng_state()),last)
    net.eval();cms={name:np.zeros((k,k),dtype=np.int64) for name in test}
    with torch.no_grad():
        for name,p in te:
            graph=eval_t(NAGBatch.from_nag_list([load(p).clone()]).cuda());pred=net(graph).semantic_pred().cpu().numpy()
            hist=graph[1].y[:,:k].cpu().numpy()
            for j in np.unique(pred):cms[name][:,j]+=hist[pred==j].sum(0,dtype=np.int64)
    for s,c in cms.items():
        assert int(c.sum())==json.loads((root/s/'meta.json').read_text())['raw_points']
    result=dict(status='measured',config=config,metrics=scores(sum(cms.values())),per_scene={s:scores(c) for s,c in cms.items()})
    tmp=out/'result.partial';tmp.write_text(json.dumps(result,indent=2));tmp.replace(out/'result.json')
    print('test',result['metrics']['mIoU'],flush=True)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('dataset');p.add_argument('model',choices=['spt']);p.add_argument('--fold',type=int,default=0);p.add_argument('--seed',type=int,default=17);run(p.parse_args())
