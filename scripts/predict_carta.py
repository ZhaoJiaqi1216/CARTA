"""Apply a trained CARTA run to an unlabeled, complete scan in metric XYZ coordinates."""
import argparse
import json
from pathlib import Path

import numpy as np
import torch
from scipy.spatial import cKDTree

from carta.model import CARTA
from carta.regions import summarize
from prepare_points import GRID,LABELS
from train_baseline import Scene,input_one


class Scan:
    eval_parts=Scene.eval_parts

    def __init__(self, xyz):
        if xyz.ndim!=2 or len(xyz)==0 or xyz.shape[1]!=3 or not np.isfinite(xyz).all():
            raise ValueError('Expected a nonempty finite N by 3 array in metres.')
        origin=xyz.min(0)
        local=xyz-origin
        grid=np.floor(local/GRID).astype('int64')
        grid-=grid.min(0)
        dims=tuple(grid.max(0)+1)
        keys,self.inverse=np.unique(np.ravel_multi_index(grid.T,dims),return_inverse=True)
        self.inverse=self.inverse.ravel()
        self.grid=np.column_stack(np.unravel_index(keys,dims)).astype('i4')
        count=np.bincount(self.inverse)
        self.pos=np.column_stack([np.bincount(self.inverse,weights=v)/count for v in local.T]).astype('f4')
        self.tree=cKDTree(self.pos)


@torch.inference_mode()
def predict(run,xyz_file,destination):
    if run.is_file():
        state=torch.load(run,map_location='cpu',weights_only=True)
        config=state['config']
        if state['class_names']!=LABELS[config['dataset']]:raise ValueError('Exported class order differs')
    else:
        config=json.loads((run/'config.json').read_text())
        state=torch.load(run/'last.pt',map_location='cpu',weights_only=False)
    if state['step']!=config['steps']:raise ValueError('Select a run that finished training.')
    ds=config['dataset'];classes=LABELS[ds]
    options = config.get('model_options', config.get('paper_control', {}).get('model', {}))
    model = CARTA(len(classes), config['stage'], **options)
    model.load_state_dict(state['model'])
    model.cuda().eval()
    if 'torch' in state and 'cuda' in state:
        torch.set_rng_state(state['torch'])
        torch.cuda.set_rng_state(state['cuda'])
    del state
    xyz=np.load(xyz_file,mmap_mode='r')
    scene=Scan(np.asarray(xyz,dtype=np.float64))
    bank=summarize(scene.pos) if model.depth else None
    labels=np.empty(len(scene.pos),dtype='i2');confidence=np.empty(len(scene.pos),dtype='f4')
    for ids,core in scene.eval_parts(config['points']):
        p,g=input_one(scene,ids)
        inputs=[p,g]
        if bank:
            inputs.extend(((scene.pos[ids]-bank['center'])/bank['diameter'],bank['features'],bank['valid']))
        pred=model(*(torch.as_tensor(t,device='cuda')[None] for t in inputs))['final'][0,:core]
        prob,idx=pred.softmax(-1).max(-1)
        labels[ids[:core]]=idx.cpu().numpy();confidence[ids[:core]]=prob.cpu().numpy()
    with destination.open('wb') as out:
        np.savez(out,labels=labels[scene.inverse],confidence=confidence[scene.inverse],class_names=np.asarray(classes))


if __name__=='__main__':
    p=argparse.ArgumentParser()
    for name in ('run','xyz_npy','output_npz'):p.add_argument(name,type=Path)
    args=p.parse_args();predict(args.run,args.xyz_npy,args.output_npz)
