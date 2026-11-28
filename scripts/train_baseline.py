"""Train an upstream architecture with XYZ input and score every original labeled point."""
import argparse
import hashlib
import inspect
import json
import math
import os
from pathlib import Path
import random
import time
import numpy as np
from scipy.spatial import cKDTree
import torch
from torch.nn import functional as F
from backbones import DGCNN,PTv3,PointNeXt,LitePT
from prepare_points import ITALY,LABELS,GRID

BACKBONES={'dgcnn':DGCNN,'ptv3':PTv3,'pointnext':PointNeXt,'litept':LitePT}
class Scene:
    def __init__(self,path):
        self.name=path.name
        self.pos=np.load(path/'pos.npy',mmap_mode='r')
        self.grid=np.load(path/'grid.npy',mmap_mode='r')
        self.counts=np.load(path/'counts.npy',mmap_mode='r')
        self.y=np.asarray(self.counts.argmax(1),dtype=np.int64)
        self.tree=cKDTree(self.pos)
    def patch(self,rng,n):
        center=self.pos[rng.integers(len(self.pos))]
        return self.tree.query(center,min(len(self.pos),n))[1].reshape(-1)
    def eval_parts(self,n):
        # Disjoint spatial cores. Fill each core with neighboring context for inference.
        stack=[np.arange(len(self.pos))]
        while stack:
            ids=stack.pop()
            if len(ids)>n//2:
                p=self.pos[ids]; dim=int(np.ptp(p,axis=0).argmax()); k=len(ids)//2
                order=np.argpartition(p[:,dim],k)
                stack.extend((ids[order[k:]],ids[order[:k]]));continue
            center=self.pos[ids].mean(0)
            ctx=self.tree.query(center,min(n,len(self.pos)))[1].reshape(-1)
            ctx=ctx[~np.isin(ctx,ids)]
            yield np.concatenate([ids,ctx[:n-len(ids)]]),len(ids)

def split_names(ds,fold,all_names):
    if ds=='hera':return ['train'],[],['test']
    if ds=='3dita':
        split=[[n for n in all_names if n.startswith(tuple('Area_'+str(i)+'_' for i in areas))] for areas in [(1,2,3,4),(5,),(6,)]]
        if list(map(len,split))!=[34,8,5]:raise ValueError('bad 3DITA split')
        return split
    if ds=='imagespc':
        test=ITALY[fold];val=ITALY[(fold+1)%5]
        return [n for n in ITALY if n not in [val,test]],[val],[test]
    raise ValueError(ds)

def input_one(scene,ids,n=None,turn=0):
    p=np.array(scene.pos[ids]);g=np.array(scene.grid[ids])
    if turn:
        for _ in range(turn):
            p[:,[0,1]]=np.column_stack([-p[:,1],p[:,0]])
            g[:,[0,1]]=np.column_stack([-g[:,1],g[:,0]])
    p-=p.mean(0);g-=g.min(0)
    return p,g

def scores(cm):
    sup=cm.sum(1); union=sup+cm.sum(0)-cm.diagonal()
    iou=np.divide(cm.diagonal(),union,where=union>0,out=np.full(len(cm),np.nan))
    acc=np.divide(cm.diagonal(),sup,where=sup>0,out=np.full(len(cm),np.nan))
    return {'mIoU':float(np.nanmean(iou)*100),'mAcc':float(np.nanmean(acc)*100),'OA':float(cm.trace()/cm.sum()*100),'per_class_IoU':[round(float(v*100),6) if np.isfinite(v) else None for v in iou],'support':sup.tolist(),'confusion':cm.tolist()}
def atomic_save(obj,p):
    tmp=p.with_name(p.name+'.partial');torch.save(obj,tmp);os.replace(tmp,p)

def evaluate(net,collection,n,k):
    net.eval()
    reports={};total=np.zeros((k,k),dtype=np.int64)
    with torch.inference_mode():
        for scene in collection:
            cm=np.zeros_like(total)
            for ids,core in scene.eval_parts(n):
                p,g=input_one(scene,ids)
                logits=net(torch.as_tensor(p[None],device='cuda'),torch.as_tensor(g[None],device='cuda'))
                pred=logits[0,:core].argmax(1).cpu().numpy()
                for j in np.unique(pred):cm[:,j]+=scene.counts[ids[:core][pred==j]].sum(axis=0)
            assert cm.sum()==scene.counts.sum(dtype=np.int64)
            total+=cm;reports[scene.name]=scores(cm)
    return scores(total),reports

def main(args):
    torch.manual_seed(args.seed);np.random.seed(args.seed);random.seed(args.seed)
    rng=np.random.default_rng(args.seed)
    torch.set_num_threads(3)
    root=Path('prepared')/args.dataset
    all_names=json.loads((root/'READY').read_text())
    train,val,test=split_names(args.dataset,args.fold,all_names)
    assert train and test and not set(train)&set(test) and not set(train)&set(val) and not set(test)&set(val)
    out=Path('runs')/args.dataset/args.model/f'fold{args.fold}_seed{args.seed}'
    out.mkdir(parents=True,exist_ok=True)
    if (out/'result.json').is_file():return
    n=args.points or 2048
    steps=args.steps or (640 if args.dataset=='hera' else 3200)
    batch=2
    config={'model':args.model,'dataset':args.dataset,'seed':args.seed,'fold':args.fold,'train':train,'validation_reserved':val,'test':test,
      'features':'XYZ only','grid_m':GRID,'train_steps':steps,'batch':batch,'points_per_crop':n,'training':'fixed final checkpoint; uniform scene then uniform voxel center; 90-degree yaw; CE; AdamW cosine','source':json.loads(Path('scripts/upstream.json').read_text())[args.model],'code_hash':hashlib.sha256(Path(__file__).read_bytes()+inspect.getsource(BACKBONES[args.model]).encode()).hexdigest(),'gpu':torch.cuda.get_device_name(0)}
    cfile=out/'config.json'
    if cfile.exists() and json.loads(cfile.read_text())!=config:raise RuntimeError('run configuration differs; select a new run directory')
    cfile.write_text(json.dumps(config,indent=2))
    scenes=[Scene(root/t) for t in train]
    classes=len(LABELS[args.dataset])
    net=BACKBONES[args.model](classes).cuda()
    lr=.001 if args.model=='dgcnn' else .0005
    optim=torch.optim.AdamW(net.parameters(),lr=lr,weight_decay=.01)
    start=0;checkpoint=out/'last.pt'
    if checkpoint.exists():
        ck=torch.load(checkpoint,weights_only=False,map_location='cpu')
        net.load_state_dict(ck['model']);optim.load_state_dict(ck['optimizer']);rng.bit_generator.state=ck['rng'];torch.set_rng_state(ck['torch_rng']);torch.cuda.set_rng_state(ck['cuda_rng']);start=ck['step'];del ck
    print('training',args.model,args.dataset,'steps',steps,'resuming',start,flush=True)
    t0=time.monotonic();net.train()
    for step in range(start,steps):
        batch_scenes=[scenes[rng.integers(len(scenes))] for _ in range(batch)]
        size=min(n,*(len(s.pos) for s in batch_scenes)); pp=[];gg=[];yy=[]
        for s in batch_scenes:
            ids=s.patch(rng,size);ids=rng.permutation(ids);p,g=input_one(s,ids,turn=int(rng.integers(4)))
            pp.append(p);gg.append(g);yy.append(s.y[ids])
        p,g,y=(torch.as_tensor(np.stack(v),device='cuda') for v in [pp,gg,yy])
        optim.param_groups[0]['lr']=lr*(.02+.98*(1+math.cos(math.pi*step/steps))*.5)
        optim.zero_grad(set_to_none=True)
        logits=net(p,g);loss=F.cross_entropy(logits.transpose(1,2),y)
        if not torch.isfinite(loss):raise RuntimeError('nonfinite training loss')
        loss.backward();torch.nn.utils.clip_grad_norm_(net.parameters(),5.,error_if_nonfinite=True);optim.step()
        if step==0 or (step+1)%40==0:print('step',step+1,'loss',round(loss.item(),5),'elapsed_s',round(time.monotonic()-t0,1),flush=True)
        if (step+1)%200==0 or step+1==steps:
            atomic_save({'step':step+1,'model':net.state_dict(),'optimizer':optim.state_dict(),'rng':rng.bit_generator.state,'torch_rng':torch.get_rng_state(),'cuda_rng':torch.cuda.get_rng_state()},checkpoint)
    del scenes
    metrics,per_scene=evaluate(net,[Scene(root/t) for t in test],n,classes)
    result=dict(status='measured',config=config,metrics=metrics,per_scene=per_scene)
    tmp=out/'result.partial';tmp.write_text(json.dumps(result,indent=2));tmp.replace(out/'result.json')
    print('test',metrics['mIoU'],metrics['mAcc'],metrics['OA'],flush=True)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('dataset',choices=LABELS);p.add_argument('model',choices=BACKBONES)
    p.add_argument('--fold',type=int,default=0);p.add_argument('--seed',type=int,default=17)
    p.add_argument('--steps',type=int);p.add_argument('--points',type=int)
    main(p.parse_args())
