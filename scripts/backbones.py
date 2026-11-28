from pathlib import Path
import importlib
import importlib.util
import sys
import types
from types import SimpleNamespace
import torch
from torch import nn
from torch.nn import functional as F

UP=Path('upstream').resolve()

class DGCNN(nn.Module):
    def __init__(self, classes):
        super().__init__()
        p=UP/'dgcnn/model.py'
        if not p.is_file():p=UP/'dgcnn-min/model.py'
        spec=importlib.util.spec_from_file_location('carta_dgcnn_upstream',p)
        upstream=importlib.util.module_from_spec(spec);spec.loader.exec_module(upstream)
        self.net=upstream.DGCNN_semseg_s3dis(SimpleNamespace(k=20,emb_dims=1024,dropout=.5))
        self.net.conv9=nn.Conv1d(256,classes,1,bias=False)
    def forward(self, xyz, grid):
        denom=xyz.amax(1,keepdim=True)-xyz.amin(1,keepdim=True)
        relative=(xyz-xyz.amin(1,keepdim=True))/denom.clamp_min(1e-5)
        x=torch.cat([xyz,torch.zeros_like(xyz),relative],-1)
        return self.net(x.transpose(1,2).contiguous()).transpose(1,2)

class PTv3(nn.Module):
    def __init__(self,classes):
        super().__init__()
        sys.path.insert(0,str(UP/'ptv3/src'))
        from point_transformer_v3 import PointTransformerV3
        self.net=PointTransformerV3.from_preset('ptv3',in_channels=3)
        self.net.precision='fp32'
        self.head=nn.Linear(self.net.out_channels,classes)
    def forward(self,xyz,grid):
        b,n,_=xyz.shape
        point=self.net(dict(feat=xyz.reshape(-1,3),coord=xyz.reshape(-1,3),grid_coord=grid.reshape(-1,3),offset=torch.arange(1,b+1,device=xyz.device)*n))
        return self.head(point.feat).reshape(b,n,-1)

def namespace(name,path):
    mod=types.ModuleType(name);mod.__path__=[str(path)];sys.modules[name]=mod

class PointNeXt(nn.Module):
    def __init__(self,classes):
        super().__init__()
        import yaml
        from easydict import EasyDict
        # Load only the official segmentation components. The top-level package imports
        # unrelated reconstruction and dataset extensions even for semantic segmentation.
        for name in ['openpoints','openpoints.models','openpoints.models.backbone','openpoints.models.segmentation','openpoints.utils']:
            namespace(name,UP/Path(*name.split('.')))
        from openpoints.utils import ckpt_util
        for key in ("get_missing_parameters_message","get_unexpected_parameters_message"):
            setattr(sys.modules["openpoints.utils"],key,getattr(ckpt_util,key))
        from openpoints.models.backbone import pointnext
        from openpoints.models.segmentation import base_seg
        from openpoints.models.build import build_model_from_cfg
        cfg=EasyDict(yaml.safe_load((UP/'pointnext/cfgs/s3dis/pointnext-l.yaml').read_text())['model'])
        cfg.encoder_args.in_channels=3;cfg.cls_args.num_classes=classes
        self.net=build_model_from_cfg(cfg)
    def forward(self,xyz,grid):
        return self.net(dict(pos=xyz.contiguous(),x=xyz.transpose(1,2).contiguous())).transpose(1,2)

class LitePT(nn.Module):
    def __init__(self,classes):
        super().__init__()
        import runpy
        sys.path.insert(0,str(UP/'litept'))
        # Bind the two fused APIs to equivalent PyTorch operations on Turing. Source stays pinned.
        from litept_turing import flash_attn_varlen_qkvpacked_func,segment_csr
        for name,fn in [('flash_attn',flash_attn_varlen_qkvpacked_func),('torch_scatter',segment_csr)]:
            module=types.ModuleType(name);setattr(module,fn.__name__,fn);sys.modules[name]=module
        from litept.model import LitePT as Official
        cfg=runpy.run_path(str(UP/'litept/configs/scannet/semseg-litept-small-v1m1.py'))['model']['backbone'].copy()
        cfg.pop('type');cfg['in_channels']=3
        self.net=Official(**cfg)
        self.head=nn.Linear(72,classes)
    def forward(self,xyz,grid):
        b,n,_=xyz.shape
        p=self.net(dict(feat=xyz.reshape(-1,3),coord=xyz.reshape(-1,3),grid_coord=grid.reshape(-1,3),offset=torch.arange(1,b+1,device=xyz.device)*n))
        return self.head(p.feat).reshape(b,n,-1)
