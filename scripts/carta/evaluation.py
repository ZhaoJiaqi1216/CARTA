"""Raw-point evaluation, boundary subsets and fixed relation-shuffling control."""
import numpy as np
import torch

from train_baseline import Scene,input_one,scores
from .regions import RegionBank


def boundary_voxels(scene):
    # Six-connected 2-cm voxels. Both sides of a change and mixed-label voxels count.
    g=scene.grid
    dims=tuple(int(x)+1 for x in g.max(0))
    key=np.ravel_multi_index(g.T,dims)
    order=np.argsort(key)
    sorted_key=key[order]
    mask=np.empty(len(g),dtype=bool)
    for begin in range(0,len(g),250_000):
        end=min(begin+250_000,len(g))
        mask[begin:end]=(scene.counts[begin:end]>0).sum(1)>1
    for begin in range(0,len(g),250_000):
        end=min(begin+250_000,len(g))
        for axis,stride in enumerate((dims[1]*dims[2],dims[2],1)):
            idx=np.flatnonzero(g[begin:end,axis]+1 < dims[axis])+begin
            target=key[idx]+stride
            j=np.searchsorted(sorted_key,target).clip(max=len(g)-1)
            good=sorted_key[j]==target
            i,j=idx[good],order[j[good]]
            change=scene.y[i]!=scene.y[j]
            mask[i[change]]=True;mask[j[change]]=True
    return mask


def to_device(arrays,device):
    return tuple(torch.as_tensor(np.stack(a),device=device) for a in arrays)


def one_input(scene,bank,ids,turn):
    p,g=input_one(scene,ids,turn=turn)
    if bank is None:return p,g
    return p,g,bank.positions(scene.pos[ids],turn),bank.frames[turn],bank.valid


def histogram(pred,counts,classes):
    out=np.zeros((classes,classes),dtype=np.int64)
    for cls in np.unique(pred):
        out[:,cls]=counts[pred==cls].sum(0,dtype=np.int64)
    return out


@torch.inference_mode()
def evaluate(net,root,names,n,classes,log=print):
    net.eval()
    sums={};per_scene={};helped=harmed=eligible=top2=0;gate_sum=0.
    device=next(net.parameters()).device
    for name in names:
        scene=Scene(root/name)
        bank=RegionBank(root/name) if net.depth else None
        bound=boundary_voxels(scene)
        local={};seen=0
        for i,(ids,core) in enumerate(scene.eval_parts(n)):
            tensors=one_input(scene,bank,ids,0)
            pred=net(*(torch.as_tensor(t,device=device).unsqueeze(0) for t in tensors),perturb=net.depth==3)
            counts=scene.counts[ids[:core]]
            idx=ids[:core]; row=np.arange(core)
            predictions={}
            for key in ('final','base','prior','perturbed'):
                if key not in pred:continue
                p=pred[key][0,:core].argmax(-1).cpu().numpy()
                predictions[key]=p
                cm=histogram(p,counts,classes)
                local[key]=local.get(key,0)+cm
            m=bound[idx]
            local['boundary']=local.get('boundary',0)+histogram(predictions['final'][m],counts[m],classes)
            if 'gate' in pred:
                gate=pred['gate'][0,:core].cpu().numpy();pair=pred['pair'][0,:core].cpu().numpy()
                weight=counts.sum(1,dtype=np.int64)
                gate_sum+=float((gate*weight).sum());eligible+=int(weight[gate>0].sum())
                top2+=int((counts[row,pair[:,0]]+counts[row,pair[:,1]]).sum())
            if 'prior' in predictions:
                old,new=predictions['prior'],predictions['final'];changed=old!=new
                helped+=int(counts[row[changed],new[changed]].sum())
                harmed+=int(counts[row[changed],old[changed]].sum())
            seen+=int(counts.sum())
            if (i+1)%1000==0:log(f'eval {name} blocks={i+1} raw_points={seen}')
        assert seen==int(scene.counts.sum(dtype=np.int64))==int(local['final'].sum())
        per_scene[name]=scores(local['final'])
        for key,cm in local.items():sums[key]=sums.get(key,0)+cm
        del scene,bank
    metrics={key:scores(cm) if cm.sum() else None for key,cm in sums.items()}
    mech=dict(boundary_raw_points=int(sums['boundary'].sum()))
    if net.depth>=2:
        total=sums['final'].sum()
        mech.update(gated_raw_points=eligible,mean_gate=gate_sum/total,top2_ground_truth_coverage=top2/total)
    if net.depth==3:mech.update(final_evidence_corrected_points=helped,final_evidence_spoiled_points=harmed)
    return dict(metrics=metrics.pop('final'),per_scene=per_scene,diagnostic_metrics=metrics,mechanism=mech)
