import sys,json,tempfile
from pathlib import Path
import numpy as np
sys.path.insert(0,'scripts')
from predict_carta import predict
run=Path(sys.argv[1])
with tempfile.TemporaryDirectory(dir='carta') as d:
    src=Path(d)/'unlabelled.npy';out=Path(d)/'predictions.npz'
    data=np.loadtxt('data/hera/Box_Evaluation.txt',usecols=(0,1,2,-1))
    np.save(src,data[:,:3])
    predict(run,src,out)
    with np.load(out) as p:
        labels=p['labels'].astype('i8');k=len(p['class_names'])
        assert len(labels)==len(data)==61514 and np.all((p['confidence']>=0)&(p['confidence']<=1))
        cm=np.bincount(data[:,3].astype('i8')*k+labels,minlength=k*k).reshape(k,k)
        expected=np.array(json.loads((run/'result.json').read_text())['metrics']['confusion'])
        print('raw_point_count',len(labels),'confusion_equal',np.array_equal(cm,expected),'max_cell_diff',int(np.abs(cm-expected).max()),flush=True)
        assert np.array_equal(cm,expected)
