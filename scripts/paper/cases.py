"""First corrected and spoiled arch/vault query on Italy fold 0 in fixed core order."""
import json
import math
from pathlib import Path
import sys

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import numpy as np
import torch
from carta.evaluation import one_input
from carta.model import CARTA
from carta.monitor import atomic_json
from carta.regions import RegionBank
from train_baseline import Scene
from design import ROOT


@torch.inference_mode()
def run(ungated_run=None):
    ds='imagespc'; scan='1_SC';seed=17
    root=Path('prepared',ds,scan)
    source = ungated_run or Path('carta/runs/imagespc/carta/fold0_seed17')
    ck=torch.load(source/'last.pt',map_location='cpu',weights_only=False)
    assert ck['step']==3200
    net=CARTA(10, margin_gate=ungated_run is None).cuda().eval()
    net.load_state_dict(ck['model'])
    torch.set_rng_state(ck['torch']);torch.cuda.set_rng_state(ck['cuda'])
    del ck
    scene=Scene(root);bank=RegionBank(root)
    # Sample the background independently of predictions and retain its true projection.
    bg=np.asarray(scene.pos[np.linspace(0,len(scene.pos)-1,16000,dtype=int)])
    saved={}
    trace=[]
    def cache(module,args,output):
        trace.append(args[:4])
    hook=net.evidence_reader.register_forward_hook(cache)
    counts={'corrected':0,'spoiled':0}
    for block,(ids,core) in enumerate(scene.eval_parts(2048)):
        trace.clear()
        pred=net(*(torch.as_tensor(a,device='cuda').unsqueeze(0) for a in one_input(scene,bank,ids,0)))
        pair=pred['pair'][0,:core].cpu().numpy()
        prior=pred['prior'][0,:core].argmax(-1).cpu().numpy()
        final=pred['final'][0,:core].argmax(-1).cpu().numpy()
        cls=scene.y[ids[:core]]
        unique=(scene.counts[ids[:core]]>0).sum(1)==1
        allowed=unique & np.all(np.sort(pair,axis=1)==[0,7],axis=1) & np.isin(cls,[0,7])
        for role,mask in [('corrected',allowed&(prior!=cls)&(final==cls)),('spoiled',allowed&(prior==cls)&(final!=cls))]:
            counts[role]+=int(mask.sum())
            if role in saved or not mask.any():
                continue
            i=int(np.flatnonzero(mask)[0])
            ref=[]
            reader=net.evidence_reader
            for query,tokens,relations,valid in trace:
                q=query[:,i:i+1]
                logits=q@reader.key(tokens).transpose(1,2)/math.sqrt(q.shape[-1])
                logits=logits+(reader.direction(q).unsqueeze(2)*relations[:,i:i+1]).sum(-1)/math.sqrt(8)
                vals,indices=logits.masked_fill(~valid[:,None],-torch.inf).topk(reader.k,-1)
                weights=vals.softmax(-1)[0,0].cpu().numpy();idx=indices[0,0].cpu().numpy()
                ref.append([dict(cell=int(cell),weight=float(w),xyz=(bank.frames[0][cell,:3]*bank.diameter+bank.center).tolist(),
                                 scale=2 if cell<8 else 4) for cell,w in zip(idx,weights) if w>0])
            assert len(ref)==2
            order=pair[i].tolist()
            deltas=(pred['final']-pred['prior'])[0,i,order].cpu().tolist()
            saved[role]=dict(voxel=int(ids[i]),xyz=scene.pos[ids[i]].tolist(),block=block,query=i,
                pair=order,gt=int(cls[i]),prior=int(prior[i]),final=int(final[i]),references=ref,deltas=deltas)
        if block%1000==0:print('case blocks',block,counts,flush=True)
    hook.remove()
    destination = ungated_run or ROOT
    np.save(destination/'case_background.npy',bg)
    atomic_json(destination/('retrieval_case.json' if ungated_run else 'cases.json'),dict(dataset=ds,scan=scan,seed=seed,eligible_voxels=counts,cases=saved,
                selection='First pure-label voxel per outcome among provisional arch/vault pairs, deterministic core order.'))
if __name__=='__main__':
    torch.set_num_threads(2)
    run()
