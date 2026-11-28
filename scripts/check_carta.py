"""Check A0 parity, region rotation, padding and evidence gradients on the actual device."""
import tempfile
from pathlib import Path
import numpy as np
import torch
from train_baseline import PTv3
from carta.model import CARTA
from carta.regions import RegionBank,summarize

torch.set_num_threads(2)
with tempfile.TemporaryDirectory() as home:
    src=Path(home)/'geometry'/'probe'
    src.mkdir(parents=True)
    points=np.random.default_rng(7).normal(size=(4000,3)).astype('f4')
    np.save(src/'pos.npy',points)
    import os
    current=os.getcwd()
    os.chdir(home)
    bank=RegionBank(src)
    rot=points.copy();rot[:,:2]=np.column_stack((-points[:,1],points[:,0]))
    other=summarize(rot)
    for level in [0,1]:
        keep=bank.valid&(bank.frames[0][:,10]==level)
        keep2=other['valid']&(other['features'][:,10]==level)
        a=bank.frames[1][keep];b=other['features'][keep2]
        np.testing.assert_allclose(a[np.argsort(a[:,0])],b[np.argsort(b[:,0])],atol=1e-5)
    os.chdir(current)
    p=torch.as_tensor(points[:1024].reshape(2,512,3),device='cuda')
    grid=(p*20).floor().int();grid-=grid.amin(1,keepdim=True)
    f=torch.tensor(np.stack([bank.frames[0]]*2),device='cuda')
    m=torch.tensor(np.stack([bank.valid]*2),device='cuda')
    m[:,::3]=False
    u=p/8
    torch.manual_seed(17);ref=PTv3(5).cuda().eval()
    torch.manual_seed(17);a0=CARTA(5,'local').cuda().eval()
    with torch.no_grad():torch.testing.assert_close(a0(p,grid)['final'],ref(p,grid))
    for stage in ('regions','candidates','carta'):
        torch.manual_seed(17)
        model=CARTA(5,stage).cuda().eval()
        out=model(p,grid,u,f,m,perturb=stage=='carta')
        assert all(t.isfinite().all() for t in out.values())
        masked=f.clone();masked[~m]=33
        with torch.no_grad():torch.testing.assert_close(out['final'],model(p,grid,u,masked,m)['final'])
        if stage=='carta':
            delta=out['final']-out['prior']
            rest=delta.scatter(-1,out['pair'],0)
            assert rest.abs().max()==0 and delta.sum(-1).abs().max()<1e-5
            assert (out['perturbed']-out['final']).abs().max()>0
        out['final'].square().mean().backward()
        for name,module in model.named_children():
            grads=[v.grad for v in module.parameters() if v.grad is not None]
            assert grads and all(torch.isfinite(g).all() for g in grads) and any(g.abs().max()>0 for g in grads),name
        print(stage,'passed',flush=True)
