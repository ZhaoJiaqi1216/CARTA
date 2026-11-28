from pathlib import Path
import numpy as np
import torch
from train_spt import setup,prepare_cache,load_graph
net,pre,train_t,eval_t=setup('hera')
from src.data import NAG,NAGBatch
tiles=prepare_cache('hera',['train'],pre)
nag=load_graph(tiles[0][1])
model=net.cuda().train()
batch=train_t(NAGBatch.from_nag_list([nag.clone()]).cuda())
loss,_=model.model_step(batch);loss.backward()
assert torch.isfinite(loss)
model.eval()
with torch.no_grad():
    graph=eval_t(NAGBatch.from_nag_list([nag.clone()]).cuda())
    pred=model(graph).semantic_pred()
assert len(pred)==len(graph[1].y)
a,b=model.net.state_dict(),model.head.state_dict()
model.net.load_state_dict(a);model.head.load_state_dict(b)
assert all(name.startswith(('net.','head.')) for name,_ in model.named_parameters())
print('SPT smoke passed',loss.item(),int(graph[1].y.sum()),flush=True)
