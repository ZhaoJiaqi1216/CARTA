"""Train a predeclared CARTA ablation with a fixed budget and auditable gradients."""
import argparse
import fcntl
import hashlib
import json
import math
import random
import time
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

from carta.evaluation import evaluate,histogram,one_input,to_device
from carta.model import CARTA,STAGES
from carta.monitor import Monitor,atomic_json
from carta.regions import RegionBank
from paper.design import AUX_WEIGHT, model_options
from prepare_points import LABELS,GRID
from train_baseline import Scene,atomic_save,scores,split_names


def validation_probes(root,names,stage):
    probes=[]
    rng=np.random.default_rng(26011)
    for name in names:
        scene=Scene(root/name)
        bank=RegionBank(root/name) if stage!='local' else None
        for _ in range(8):
            ids=scene.patch(rng,2048)
            probes.append((one_input(scene,bank,ids,0),np.array(scene.counts[ids])))
        del scene
    return probes


@torch.inference_mode()
def validate(net,probes,k):
    net.eval()
    cm=np.zeros((k,k),dtype=np.int64)
    for inputs,counts in probes:
        pred=net(*(torch.as_tensor(t,device='cuda').unsqueeze(0) for t in inputs))
        label=pred['final'][0].argmax(-1).cpu().numpy()
        cm+=histogram(label,counts,k)
    net.train()
    m=scores(cm)
    return {key:m[key] for key in ('mIoU','OA','mAcc')}


def train(args,out,control=None):
    ds,stage,seed=args.dataset,args.stage,args.seed
    root=Path('prepared')/ds
    names=json.loads((root/'READY').read_text())
    training,val,test=split_names(ds,args.fold,names)
    assert training and test and not (set(training)&set(val) or set(training)&set(test) or set(test)&set(val))
    steps=640 if ds=='hera' else 3200
    sources=[Path(__file__),*sorted((Path(__file__).parent/'carta').glob('*.py'))]
    sources += [Path(__file__).with_name(x) for x in ('train_baseline.py','backbones.py')]
    sources.append(Path(__file__).parent/'paper'/'design.py')
    digest=hashlib.sha256(b''.join(p.read_bytes() for p in sources)).hexdigest()
    options=model_options(control)
    aux=control['aux'] if control else AUX_WEIGHT
    config=dict(dataset=ds,stage=stage,seed=seed,fold=args.fold,train=training,validation=val,test=test,
                steps=steps,batch=2,points=2048,grid_metres=GRID,region_divisions=[2,4],
                feature='XYZ only; region moments computed separately on each scan',backbone=json.loads(Path('scripts/upstream.json').read_text())['ptv3'],
                optimizer='AdamW, 0.0005 cosine to 2%, weight decay 0.01, grad clip 5',
                loss='0.8 final CE + 0.2 local CE; local control uses CE',
                checkpoint='fixed final update',monitor='training every step, tensorboard every 10, raw leaf gradients at step 1, every 40 and final',code_hash=digest)
    if stage in ('candidates', 'carta'):
        config['model_options']=options
    config['auxiliary_weight']=aux if stage!='local' else 0.
    if control:
        config.update(paper_control=control, loss=f"auxiliary weight {control['aux']}")
    path=out/'config.json'
    if path.exists() and config!=json.loads(path.read_text()):raise ValueError('Run configuration changed')
    atomic_json(path,config)
    torch.manual_seed(seed);np.random.seed(seed);random.seed(seed)
    rng=np.random.default_rng(seed)
    k=len(LABELS[ds]);net=CARTA(k,stage,**options).cuda()
    opt=torch.optim.AdamW(net.parameters(),lr=.0005,weight_decay=.01)
    ckpt=out/'last.pt';start=0
    if ckpt.exists():
        ck=torch.load(ckpt,map_location='cpu',weights_only=False)
        if ck['code_hash']!=digest:raise ValueError('Checkpoint provenance mismatch')
        net.load_state_dict(ck['model']);opt.load_state_dict(ck['optimizer'])
        torch.set_rng_state(ck['torch']);torch.cuda.set_rng_state(ck['cuda'])
        rng.bit_generator.state=ck['rng'];random.setstate(ck['python']);np.random.set_state(ck['numpy'])
        start=ck['step'];del ck
    mon=Monitor(out,start)
    try:
        if start<steps:
            probes=validation_probes(root,val,stage)
            scenes=[Scene(root/name) for name in training]
            banks=[RegionBank(root/name) if net.depth else None for name in training]
            net.train()
            torch.cuda.reset_peak_memory_stats()
            for step in range(start+1,steps+1):
                chosen=[rng.integers(len(scenes)) for _ in range(2)]
                size=min(2048,*(len(scenes[j].pos) for j in chosen))
                inputs=[];ys=[]
                for j in chosen:
                    scene=scenes[j]
                    ids=rng.permutation(scene.patch(rng,size))
                    turn=int(rng.integers(4))
                    inputs.append(one_input(scene,banks[j],ids,turn));ys.append(scene.y[ids])
                tensors=to_device(zip(*inputs),'cuda')
                y=torch.as_tensor(np.stack(ys),device='cuda')
                lr=.0005*(.02+.98*(1+math.cos(math.pi*(step-1)/steps))*.5)
                opt.param_groups[0]['lr']=lr
                opt.zero_grad(set_to_none=True)
                pred=net(*tensors)
                loss_final=F.cross_entropy(pred['final'].transpose(1,2),y)
                loss_base=F.cross_entropy(pred['base'].transpose(1,2),y) if net.depth else loss_final
                loss=(1-aux)*loss_final+aux*loss_base if net.depth else loss_final
                if not torch.isfinite(loss):
                    atomic_json(out/'anomaly.json',dict(step=step,issue='nonfinite loss'))
                    raise FloatingPointError('Nonfinite loss')
                loss.backward()
                parameters=[p for p in net.parameters() if p.grad is not None]
                norm=torch.linalg.vector_norm(torch.stack(torch._foreach_norm([p.grad for p in parameters])))
                pre_norm=float(norm)
                if step==1 or step%40==0 or step==steps or not math.isfinite(pre_norm):
                    mon.sample(net,step,'nonfinite' if not math.isfinite(pre_norm) else 'scheduled')
                if not math.isfinite(pre_norm):
                    atomic_json(out/'anomaly.json',dict(step=step,issue='nonfinite gradient'))
                    raise FloatingPointError('Nonfinite gradient; layer snapshot recorded')
                torch.nn.utils.clip_grad_norm_(parameters,5.,error_if_nonfinite=True)
                opt.step()
                batch_acc=(pred['final'].detach().argmax(-1)==y).float().mean().item()
                row=dict(loss=float(loss.detach()),final_ce=float(loss_final.detach()),local_ce=float(loss_base.detach()),
                         train_accuracy=batch_acc,lr=lr,grad_l2_before_clip=pre_norm,
                         clip_multiplier=min(1.,5./(pre_norm+1e-6)),
                         gpu_peak_MiB=torch.cuda.max_memory_allocated()/2**20,
                         elapsed_session_s=time.monotonic()-mon.start_time)
                if net.depth>=2:
                    row.update(gate_mean=float(pred['gate'].detach().mean()),
                               retrieval_max_weight=float(pred['retrieval_peak'].detach().mean()))
                mon.record('training',step,row,live=step==1 or step%10==0 or step==steps)
                if step==1 or step%80==0:
                    print(f'{ds}/{stage} seed={seed} step={step}/{steps} loss={row["loss"]:.4f} grad={pre_norm:.3f}',flush=True)
                if probes and step%(steps//4)==0:
                    mon.record('validation',step,validate(net,probes,k),live=True)
                if step%200==0 or step==steps:
                    atomic_save(dict(step=step,code_hash=digest,model=net.state_dict(),optimizer=opt.state_dict(),
                                     rng=rng.bit_generator.state,torch=torch.get_rng_state(),cuda=torch.cuda.get_rng_state(),
                                     python=random.getstate(),numpy=np.random.get_state()),ckpt)
            del scenes,banks,probes,scene,tensors,pred,loss,loss_final,loss_base,parameters
        del opt
        torch.cuda.empty_cache()
        if control:
            atomic_json(out/'trained.json', dict(step=steps, code_hash=digest))
            return
        result=evaluate(net,root,test,2048,k,lambda msg:print(msg,flush=True))
        result.update(config=config,parameter_count=sum(p.numel() for p in net.parameters()),status='measured')
        atomic_json(out/'result.json',result)
        for key in ('mIoU','mAcc','OA'):
            mon.tb.add_scalar('test_final/'+key,result['metrics'][key],steps)
        print('final',result['metrics']['mIoU'],flush=True)
    finally:
        mon.close()


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('dataset',choices=LABELS)
    parser.add_argument('stage',choices=STAGES)
    parser.add_argument('--seed',type=int,required=True)
    parser.add_argument('--fold',type=int,default=0)
    args=parser.parse_args()
    torch.set_num_threads(3)
    out=Path('carta/runs')/args.dataset/args.stage/f'fold{args.fold}_seed{args.seed}'
    out.mkdir(parents=True,exist_ok=True)
    with (out/'train.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX)
        if not (out/'result.json').exists():train(args,out)
