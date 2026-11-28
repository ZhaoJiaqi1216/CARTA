"""Export the trained model and class metadata without optimizer or RNG state."""
import argparse
import json
import os
from pathlib import Path

import torch
from prepare_points import LABELS

def export(run,dest):
    config=json.loads((run/'config.json').read_text())
    checkpoint=torch.load(run/'last.pt',map_location='cpu',weights_only=False)
    if checkpoint['step']!=config['steps'] or checkpoint['code_hash']!=config['code_hash']:
        raise ValueError('Expected final checkpoint and matching configuration.')
    dest.parent.mkdir(parents=True,exist_ok=True)
    tmp=dest.with_suffix('.partial')
    torch.save(dict(model=checkpoint['model'],config=config,step=checkpoint['step'],
                    class_names=LABELS[config['dataset']]),tmp)
    os.replace(tmp,dest)

if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('run',type=Path);parser.add_argument('output',type=Path)
    args=parser.parse_args();export(args.run,args.output)
