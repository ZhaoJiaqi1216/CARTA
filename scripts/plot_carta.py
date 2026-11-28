"""Render training loss and preclip gradient RMS for every parameter-bearing leaf."""
import argparse
import csv
import gzip
import json
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

def plot(run,output):
    with (run/'training.csv').open() as h: rows=list(csv.DictReader(h))
    files=sorted((run/'gradients').glob('step_*.json.gz'))
    if not rows or not files:return
    data=[]
    for path in files:
        with gzip.open(path,'rt') as h:data.append(json.load(h))
    labels=[v['layer'] for v in data[0]['layers']]
    heat=np.full((len(labels),len(data)),np.nan)
    for j,snap in enumerate(data):
        assert labels==[v['layer'] for v in snap['layers']]
        for i,v in enumerate(snap['layers']):
            if v['rms'] is not None:heat[i,j]=np.log10(max(1e-8,v['rms']))
    steps=np.array([int(r['step']) for r in rows])
    loss=np.array([float(r['loss']) for r in rows])
    norm=np.array([float(r['grad_l2_before_clip']) for r in rows])
    cfg=json.loads((run/'config.json').read_text())
    fig,(upper,lower)=plt.subplots(2,1,figsize=(10,7),gridspec_kw={'height_ratios':[1,1.6]},layout='constrained')
    fig.suptitle(f"CARTA training monitor  |  {cfg['dataset']} / {cfg['stage']} / seed {cfg['seed']}",x=.01,ha='left')
    upper.plot(steps,loss,color='#b9c9d0',lw=.7,label='Batch loss')
    window=min(25,len(loss))
    upper.plot(steps[window-1:],np.convolve(loss,np.ones(window)/window,'valid'),color='#126764',label=f'Loss, {window}-step mean')
    upper.set_ylabel('Cross-entropy');upper.set_xlabel('Optimizer step')
    rhs=upper.twinx()
    rhs.plot(steps[window-1:],np.convolve(norm,np.ones(window)/window,'valid'),color='#b15a2d',lw=1.1,label='Gradient norm, moving mean')
    rhs.axhline(5,color='#b15a2d',ls=':',lw=.8,label='Clipping threshold');rhs.set_ylabel('Global L2 before clipping')
    upper.legend(loc='upper left',fontsize=8);rhs.legend(loc='upper right',fontsize=8)
    colors=plt.get_cmap('viridis').copy();colors.set_bad('#dedede')
    im=lower.imshow(np.ma.masked_invalid(heat),aspect='auto',interpolation='nearest',cmap=colors,vmin=-8,vmax=0)
    groups=[]
    for i,n in enumerate(labels):
        parts=n.split('.')
        group='.'.join(parts[:3]) if n.startswith('local.net.') else parts[0]
        if not groups or group!=groups[-1][1]:groups.append((i,group))
    starts=[g[0] for g in groups];ends=starts[1:]+[len(labels)]
    for y in starts[1:]:lower.axhline(y-.5,color='white',lw=.45,alpha=.7)
    ticks=[];names=[]
    for (start,name),end in zip(groups,ends):
        mid=(start+end-1)/2
        if not ticks or mid-ticks[-1]>=len(labels)/12:ticks.append(mid);names.append(name)
    lower.set_yticks(ticks,names,fontsize=8)
    chosen=np.unique(np.round(np.linspace(0,len(data)-1,min(9,len(data)))).astype(int))
    lower.set_xticks(chosen,[data[i]['step'] for i in chosen])
    lower.set_xlabel('Optimizer step');lower.set_ylabel(f'{len(labels)} leaf layers, model order')
    lower.set_title('Pre-clipping gradient RMS per layer',loc='left',fontsize=11)
    fig.colorbar(im,ax=lower,label='log10 RMS (floor at −8)')
    output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output,dpi=155)
    plt.close(fig)

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('run',type=Path);p.add_argument('output',type=Path)
    args=p.parse_args();plot(args.run,args.output)
