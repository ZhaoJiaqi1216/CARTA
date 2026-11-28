"""Durable training metrics and pre-clipping gradients of every parameter-bearing layer."""
import csv
import gzip
import json
import math
import time

import torch
from torch.utils.tensorboard import SummaryWriter


def atomic_json(path, data):
    tmp=path.with_suffix('.tmp')
    tmp.write_text(json.dumps(data, indent=2, allow_nan=False))
    tmp.replace(path)


def finite(value):
    return value if math.isfinite(value) else None


class Monitor:
    def __init__(self, path, start):
        self.path=path
        self.grad_dir=path/'gradients'
        self.grad_dir.mkdir(exist_ok=True)
        for f in self.grad_dir.glob('step_*.json.gz'):
            if int(f.name.split('_')[1].split('.')[0]) > start:
                f.unlink()
        self.tb=SummaryWriter(str(path/'tensorboard'),purge_step=start+1 if start else None,flush_secs=10)
        self.handles={}
        for name in ('training','validation'):
            f=path/(name+'.csv')
            if f.exists():
                with f.open() as h:
                    reader=csv.DictReader(h)
                    keys=reader.fieldnames
                    rows=[r for r in reader if r.get('step') and int(r['step'])<=start]
                tmp=f.with_suffix('.tmp')
                with tmp.open('w',newline='') as h:
                    if keys:
                        writer=csv.DictWriter(h,fieldnames=keys)
                        writer.writeheader();writer.writerows(rows)
                tmp.replace(f)
            self.handles[name]=f.open('a',newline='')
        self.start_time=time.monotonic()
        self.start_step=start

    def sample(self, network, step, reason='scheduled'):
        rows=[];values=[]
        for name,module in network.named_modules():
            params=[p for p in module.parameters(recurse=False) if p.requires_grad]
            if not params:continue
            grads=[p.grad.detach() for p in params if p.grad is not None]
            count=sum(g.numel() for g in grads)
            rows.append(dict(layer=name,num_parameters=sum(p.numel() for p in params),
                             grad_elements=count,missing_tensors=len(params)-len(grads)))
            if not grads:continue
            pnorm=torch.stack([p.detach().norm() for p in params]).norm()
            l2=torch.stack([g.norm() for g in grads]).norm()
            mx=torch.stack([g.abs().amax() for g in grads]).amax()
            zeros=sum((g==0).sum() for g in grads)
            nonfinite=sum((~torch.isfinite(g)).sum() for g in grads)
            values.append(torch.stack((l2,l2/math.sqrt(count),mx,zeros/count,nonfinite,
                                       pnorm,l2/pnorm.clamp_min(1e-12))))
        keys=('l2','rms','max_abs','zero_fraction','nonfinite_elements','weight_l2','grad_to_weight')
        active=iter(torch.stack(values).cpu().tolist() if values else [])
        for row in rows:
            if row['grad_elements']:
                row.update(zip(keys,map(finite,next(active))))
                if row['l2'] is not None:
                    self.tb.add_scalar('layer_grad_l2/'+row['layer'],row['l2'],step)
            else:
                row.update(dict.fromkeys(keys,None))
        target=self.grad_dir/f'step_{step:06}.json.gz'
        tmp=target.with_suffix('.tmp')
        with gzip.open(tmp,'wt',compresslevel=2) as h:
            json.dump(dict(step=step,reason=reason,layers=rows),h,allow_nan=False)
        tmp.replace(target)

    def record(self, kind, step, metrics, live=False):
        h=self.handles[kind]
        row={'step':step,**metrics}
        w=csv.DictWriter(h,fieldnames=list(row))
        if h.tell()==0:w.writeheader()
        w.writerow(row)
        if live:
            h.flush()
            for key,value in metrics.items():
                if isinstance(value,(float,int)) and math.isfinite(value):
                    self.tb.add_scalar(kind+'/'+key,value,step)
            self.tb.flush()
            atomic_json(self.path/(kind+'_latest.json'),dict(utc=time.time(),**row))

    def close(self):
        for h in self.handles.values():h.close()
        self.tb.close()
