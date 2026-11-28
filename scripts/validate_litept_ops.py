import sys
sys.path.insert(0,'scripts')
import torch
from litept_turing import flash_attn_varlen_qkvpacked_func as op,segment_csr
torch.manual_seed(1042)
qkv=torch.randn(19,3,4,8,device='cuda',dtype=torch.float64,requires_grad=True)
offsets=torch.tensor([0,6,14,19],dtype=torch.int32,device='cuda')
scale=.31
a=op(qkv,offsets,8,0.,scale)
parts=[]
for block in (qkv[:6],qkv[6:14],qkv[14:]):
 q,k,v=block.unbind(1)
 weights=torch.einsum('thd,shd->hts',q,k).mul(scale).softmax(-1)
 parts.append(torch.einsum('hts,shd->thd',weights,v))
b=torch.cat(parts);v=torch.randn_like(a)
ga,=torch.autograd.grad((a*v).sum(),qkv);gb,=torch.autograd.grad((b*v).sum(),qkv)
torch.testing.assert_close(a,b,rtol=1e-9,atol=1e-10);torch.testing.assert_close(ga,gb,rtol=1e-9,atol=1e-10)
print('max absolute difference forward/gradient',float((a-b).abs().max()),float((ga-gb).abs().max()))
x=torch.randn(19,7,device='cuda')
for mode in ('sum','mean','max','min'):
 y=segment_csr(x,offsets.to(torch.long),mode)
 exp=torch.stack([getattr(z,mode)(0) if mode in ('sum','mean') else getattr(z,mode)(0).values for z in (x[:6],x[6:14],x[14:])])
 torch.testing.assert_close(y,exp)
print('four CSR reductions passed')
