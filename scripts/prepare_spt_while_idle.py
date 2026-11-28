"""Cache label-independent SPT partitions for complete scenes while the GPU queue waits for data."""
import json
import time
from pathlib import Path
import torch
from train_spt import setup,prepare_cache
torch.set_num_threads(2)
root=Path.cwd()
datasets=('imagespc','3dita')
failed={}
transforms={}
while True:
    if all((root/'prepared'/d/'READY').is_file() for d in datasets):
        break
    if any(json.loads(p.read_text()).get('status')=='running' for p in (root/'benchmarks/jobs').glob('*.json')):
        time.sleep(30)
        continue
    chosen=None
    for ds in datasets:
        for info in sorted((root/'prepared'/ds).glob('*/meta.json')):
            name=info.parent.name
            if not (root/'spt_graphs/v2'/ds/name/'tiles.json').exists() and (ds,name) not in failed:
                chosen=ds,name
                break
        if chosen:break
    if not chosen:
        time.sleep(30)
        continue
    ds,name=chosen
    if ds not in transforms:
        transforms[ds]=setup(ds)[1]
    try:
        tiles=prepare_cache(ds,[name],transforms[ds])
        print('cached',ds,name,len(tiles),flush=True)
    except Exception as exc:
        failed[ds,name]=str(exc)
        import traceback
        traceback.print_exc()
