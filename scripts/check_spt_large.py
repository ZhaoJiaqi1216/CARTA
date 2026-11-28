import sys
from pathlib import Path
import numpy as np
import torch
from tempfile import TemporaryDirectory
sys.path.insert(0,'scripts')
from train_spt import setup,partition_tiles,load_graph
torch.set_num_threads(2)
for ds in ('imagespc','3dita'):
    model,transform,_,test=setup(ds)
    from src.data import Data,NAGBatch
    scene=sorted(Path('prepared',ds).glob('*/meta.json'))[0].parent
    pos=np.load(scene/'pos.npy',mmap_mode='r')
    count=np.load(scene/'counts.npy',mmap_mode='r')
    ids=next(partition_tiles(pos))
    x=torch.tensor(np.array(pos[ids]))
    hist=torch.nn.functional.pad(torch.tensor(np.array(count[ids]),dtype=torch.long),(0,1))
    graph=transform(Data(pos=x,y=hist))
    with TemporaryDirectory(dir='cache') as home:
        path=Path(home,'tile.h5');graph.save(str(path))
        g=test(NAGBatch.from_nag_list([load_graph(path)]).cuda())
        with torch.inference_mode():pred=model.cuda().eval()(g).semantic_pred()
        assert len(pred)==len(g[1].y) and int(g[1].y.sum())==int(hist.sum())
        print(ds,scene.name,len(ids),'voxels',len(pred),'superpoints',int(hist.sum()),'raw labels')
    del model,graph,g,pred
    torch.cuda.empty_cache()
