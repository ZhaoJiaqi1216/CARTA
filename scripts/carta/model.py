"""CARTA, a PTv3 local encoder with candidate-conditioned building-region retrieval."""
import math

import torch
from torch import nn

from backbones import PTv3
from .regions import WIDTH

STAGES = ('local', 'regions', 'candidates', 'carta')
DIM = 32


def mlp(inputs, outputs):
    return nn.Sequential(nn.Linear(inputs, DIM), nn.LayerNorm(DIM), nn.GELU(), nn.Linear(DIM, outputs))


def gather_regions(values, ids):
    batch = torch.arange(len(values), device=ids.device).view(-1, 1, 1)
    return values[batch, ids]


def geometry(points, regions):
    delta = regions[:, None, :, :3] - points[:, :, None, :]
    spread = regions[:, None, :, 3:6].clamp_min(0).sqrt()
    scaled = torch.tanh(delta / (spread + .02))
    return torch.cat((delta, scaled, delta[..., :2].norm(dim=-1, keepdim=True),
                      delta.norm(dim=-1, keepdim=True)), dim=-1)


class RegionReader(nn.Module):
    def __init__(self, k=8):
        super().__init__()
        self.k = k
        self.key = nn.Linear(DIM, DIM)
        self.value = nn.Linear(DIM, DIM)
        self.direction = nn.Linear(DIM, 8)
        self.relative_value = nn.Linear(8, DIM)

    def forward(self, query, tokens, relations, valid, sparse):
        scores = query @ self.key(tokens).transpose(1, 2) / math.sqrt(DIM)
        scores = scores + (self.direction(query).unsqueeze(2)*relations).sum(-1)/math.sqrt(8)
        scores = scores.masked_fill(~valid[:, None], -torch.inf)
        values = self.value(tokens)
        if sparse:
            best, ids = scores.topk(min(self.k, scores.shape[-1]), dim=-1)
            weight = best.softmax(-1)
            relative = relations.gather(2, ids.unsqueeze(-1).expand(-1,-1,-1,8))
            context = (weight.unsqueeze(-1)*gather_regions(values, ids)).sum(2)
            relative = (weight.unsqueeze(-1)*relative).sum(2)
        else:
            weight = scores.softmax(-1)
            context = weight @ values
            relative = (weight.unsqueeze(-1)*relations).sum(2)
        return context + self.relative_value(relative), relative, weight.amax(-1)


class CARTA(nn.Module):
    def __init__(self, classes, stage='carta', *, k=8, tau=.6, pair_identity=True, margin_gate=True):
        super().__init__()
        self.depth = STAGES.index(stage)
        self.tau, self.pair_identity, self.margin_gate = tau, pair_identity, margin_gate
        self.local = PTv3(classes)
        if not self.depth:
            return
        # Match the backbone initialization and initial training RNG in every arm.
        with torch.random.fork_rng(devices=[]):
            self.region_encoder = mlp(WIDTH, DIM)
            self.point_query = mlp(self.local.net.out_channels+3, DIM)
            self.global_reader = RegionReader()
            self.global_head = mlp(2*DIM, classes)
            if self.depth >= 2:
                self.class_tokens = nn.Embedding(classes, DIM)
                self.pair_query = mlp(4*DIM, DIM)
                self.pair_reader = RegionReader(k)
                self.pair_head = mlp(2*DIM, classes)
            if self.depth == 3:
                self.hypothesis = mlp(3*DIM, DIM)
                self.evidence_reader = RegionReader(k)
                self.evidence = mlp(3*DIM+8, 1)

    def forward(self, xyz, grid, building=None, features=None, valid=None, perturb=False):
        if not self.depth:
            base = self.local(xyz, grid)
            return {'final':base, 'base':base}
        b,n,_ = xyz.shape
        point = self.local.net(dict(coord=xyz.reshape(-1,3),feat=xyz.reshape(-1,3),
                                    grid_coord=grid.reshape(-1,3),
                                    offset=torch.arange(1,b+1,device=xyz.device)*n))
        feat = point.feat.reshape(b,n,-1)
        base = self.local.head(feat)
        tokens = self.region_encoder(features)
        q = self.point_query(torch.cat((feat,building),dim=-1))
        rel = geometry(building, features)
        global_ctx, _, _ = self.global_reader(q, tokens, rel, valid, False)
        provisional = base + self.global_head(torch.cat((q,global_ctx),dim=-1))
        out = {'base':base, 'final':provisional}
        if self.depth == 1:
            return out
        vals, pair = provisional.topk(2,dim=-1)
        first, second = self.class_tokens(pair).unbind(2)
        identity_sum, identity_gap = first+second, (first-second).abs()
        if not self.pair_identity:
            identity_sum, identity_gap = torch.zeros_like(first), torch.zeros_like(second)
        pair_q = self.pair_query(torch.cat((q,global_ctx,identity_sum,identity_gap),-1))
        ctx, _, peak = self.pair_reader(pair_q,tokens,rel,valid,True)
        # Confidence of the top two under their conditional two-class distribution.
        gate = (1 - (vals[...,0]-vals[...,1]).mul(.5).tanh()/self.tau).clamp(0,1)
        if not self.margin_gate:
            gate = torch.ones_like(gate)
        prior = provisional + gate.unsqueeze(-1)*self.pair_head(torch.cat((pair_q,ctx),-1))
        out.update(final=prior, gate=gate, retrieval_peak=peak, pair=pair)
        if self.depth == 2:
            return out

        def compare(relations):
            support = []
            for token in (first,second):
                h = self.hypothesis(torch.cat((pair_q,ctx,token),-1))
                ref, spatial, _ = self.evidence_reader(h,tokens,relations,valid,True)
                support.append(self.evidence(torch.cat((h,token,ref,spatial),-1)).squeeze(-1))
            difference = (support[0] - support[1])*gate
            return prior.scatter_add(-1,pair,torch.stack((difference,-difference),dim=-1))
        out.update(final=compare(rel), prior=prior)
        if perturb:
            # Break the geometry-to-token pairing among occupied regions of each scale.
            # Keep content, the valid mask, the provisional pair and all local features fixed.
            perm = torch.arange(valid.shape[1],device=xyz.device).expand(b,-1).clone()
            for row in range(b):
                for scale in (0,1):
                    ids = torch.nonzero(valid[row] & (features[row,:,10] == scale)).flatten()
                    perm[row,ids] = ids.roll(1)
            out['perturbed'] = compare(rel.gather(2,perm[:,None,:,None].expand(-1,n,-1,8)))
        return out
