"""Full-scene endpoints with shared geometry and one device transfer per prediction block."""
import numpy as np
import torch
from eval_cache import CachedScene
from carta.evaluation import histogram,one_input
from carta.regions import RegionBank
from train_baseline import scores


@torch.inference_mode()
def measured_eval(net, root, names, n, k, validation, diagnostics=False):
    net.eval()
    total=np.zeros((k,k),np.int64);base=np.zeros_like(total);boundary=np.zeros_like(total)
    prior = np.zeros_like(total)
    shuffled = np.zeros_like(total)
    changed = corrected = spoiled = 0
    active=top2=0;per_scene={}
    for name in names:
        scene=CachedScene(root/name,n);bank=RegionBank(root/name);local=np.zeros_like(total)
        for step,(ids,core) in enumerate(scene.parts(),1):
            inp=one_input(scene,bank,ids,0)
            p=net(*(torch.as_tensor(t,device='cuda').unsqueeze(0) for t in inp),
                  perturb=diagnostics and net.depth==3)
            ix=ids[:core];counts=scene.counts[ix]
            final=p['final'][0,:core].argmax(-1)
            if validation or diagnostics:
                pair=p['pair'][0,:core]
                data=torch.stack((final,p['base'][0,:core].argmax(-1),*pair.unbind(1),p['gate'][0,:core]>0),dim=1).cpu().numpy()
                pred,low,c0,c1,gate=data.T
                base+=histogram(low,counts,k)
                mask=scene.boundary[ix]
                boundary+=histogram(pred[mask],counts[mask],k)
                active+=int(counts[gate.astype(bool)].sum(dtype=np.int64))
                idx=np.arange(core);top2+=int((counts[idx,c0].astype(np.int64)+counts[idx,c1]).sum())
                if diagnostics and net.depth == 3:
                    before, after_shuffle = torch.stack(
                        [p[key][0,:core].argmax(-1) for key in ('prior','perturbed')]
                    ).cpu().numpy()
                    prior += histogram(before, counts, k)
                    shuffled += histogram(after_shuffle, counts, k)
                    mask = before != pred
                    changed += int(counts[mask].sum(dtype=np.int64))
                    corrected += int(counts[idx[mask],pred[mask]].sum(dtype=np.int64))
                    spoiled += int(counts[idx[mask],before[mask]].sum(dtype=np.int64))
            else:pred=final.cpu().numpy()
            local+=histogram(pred,counts,k)
            if step%1000==0:print('eval',name,step,'/',len(scene.cores),flush=True)
        per_scene[name]=scores(local);total+=local
    diag={};mech={}
    if validation or diagnostics:
        diag=dict(base=scores(base),boundary=scores(boundary))
        mech=dict(boundary_raw_points=int(boundary.sum()),gated_raw_points=active,top2_ground_truth_coverage=top2/total.sum())
    if diagnostics and net.depth == 3:
        assert total.trace() - prior.trace() == corrected - spoiled
        np.testing.assert_array_equal(total.sum(1), shuffled.sum(1))
        diag.update(prior=scores(prior), perturbed=scores(shuffled))
        mech.update(changed_points=changed, final_evidence_corrected_points=corrected,
                    final_evidence_spoiled_points=spoiled)
    return dict(metrics=scores(total),per_scene=per_scene,diagnostic_metrics=diag,mechanism=mech)
