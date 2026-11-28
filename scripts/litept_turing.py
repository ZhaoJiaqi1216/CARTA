"""Operators matching LitePT's packed attention and CSR reductions on sm75."""
import torch
from torch.nn import functional as F

def flash_attn_varlen_qkvpacked_func(qkv,cu_seqlens,max_seqlen,dropout_p,softmax_scale):
    parts=[]
    for block in torch.tensor_split(qkv,cu_seqlens[1:-1].cpu().long()):
        q,k,v=block.unbind(1)
        q,k,v=(x.transpose(0,1).unsqueeze(0) for x in (q,k,v))
        out=F.scaled_dot_product_attention(q,k,v,dropout_p=dropout_p,scale=softmax_scale)
        parts.append(out.squeeze(0).transpose(0,1))
    return torch.cat(parts,dim=0)

def segment_csr(inputs,indptr,reduce='sum'):
    return torch.segment_reduce(inputs,reduce='max' if reduce=='max' else reduce,offsets=indptr,axis=0)
