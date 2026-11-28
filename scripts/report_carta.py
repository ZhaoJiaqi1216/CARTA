"""Report paired scores using identical completed seeds and held-out folds only."""
import csv
import fcntl
import gzip
import json
import os
import time
from pathlib import Path

import numpy as np
from run_carta_queue import DATASETS,STAGES,SEEDS,jobs,directory
from prepare_points import LABELS
from train_baseline import scores

OUT=Path('carta/reports')
MODELS=('ptv3','dgcnn','pointnext','litept','spt')


def read(p):
    return json.loads(p.read_text()) if p.is_file() else {}


def write_csv(name,fields,rows):
    path=OUT/name
    tmp=path.with_suffix('.tmp')
    with tmp.open('w',newline='',encoding='utf-8-sig') as h:
        w=csv.DictWriter(h,fieldnames=fields);w.writeheader();w.writerows(rows)
    tmp.replace(path)


def running(out):
    path=out/'train.lock'
    if not path.is_file():return False
    with path.open() as h:
        try:fcntl.flock(h,fcntl.LOCK_EX|fcntl.LOCK_NB)
        except BlockingIOError:return True
    return False


def delta(results,ds,arm,seed,folds):
    subset=[results.get((ds,arm,f,seed)) for f in folds]
    if not all(subset):return None
    return scores(sum(np.array(x['metrics']['confusion'],dtype='int64') for x in subset))


def audit_gradients(out,budget):
    target=out/'gradient_summary.csv'
    if target.is_file():return
    steps=[];samples={}
    for f in sorted((out/'gradients').glob('step_*.json.gz')):
        with gzip.open(f,'rt') as h:snapshot=json.load(h)
        steps.append(snapshot['step'])
        for row in snapshot['layers']:samples.setdefault(row['layer'],[]).append(row)
    if steps!=[1,*range(40,budget+1,40)]:raise ValueError(f'Incomplete gradient trace in {out}')
    rows=[]
    for layer,traces in samples.items():
        norms=[v['l2'] for v in traces if v['l2'] is not None]
        rms=[v['rms'] for v in traces if v['rms'] is not None]
        rows.append(dict(layer=layer,snapshots=len(traces),missing_tensor_snapshots=sum(v['missing_tensors']>0 for v in traces),
                         nonfinite_snapshots=sum(bool(v['nonfinite_elements']) for v in traces),
                         zero_norm_snapshots=sum(x==0 for x in norms),
                         min_L2=min(norms) if norms else None,median_L2=np.median(norms) if norms else None,
                         max_L2=max(norms) if norms else None,median_RMS=np.median(rms) if rms else None))
    tmp=target.with_suffix('.tmp')
    with tmp.open('w',newline='',encoding='utf-8-sig') as h:
        w=csv.DictWriter(h,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
    tmp.replace(target)


def make_report():
    OUT.mkdir(parents=True,exist_ok=True)
    results={};status=[];measured=[];summary=[];pairs=[]
    for ds,arm,fold,seed in jobs():
        tags=dict(dataset=ds,stage=arm,fold=fold,seed=seed)
        out=directory((ds,arm,fold,seed))
        j=read(out/'result.json');step=read(out/'training_latest.json').get('step',0)
        if j:
            state='complete';results[ds,arm,fold,seed]=j
            audit_gradients(out,j['config']['steps'])
            m=j['metrics'];diag=j['diagnostic_metrics'];mech=j['mechanism']
            measured.append(dict(**tags,mIoU=m['mIoU'],mAcc=m['mAcc'],OA=m['OA'],
                raw_points=sum(m['support']),parameters=j['parameter_count'],
                boundary_mIoU=(diag.get('boundary') or {}).get('mIoU'),
                pre_evidence_mIoU=(diag.get('prior') or {}).get('mIoU'),
                shuffled_relations_mIoU=(diag.get('perturbed') or {}).get('mIoU'),
                corrected=mech.get('final_evidence_corrected_points'),spoiled=mech.get('final_evidence_spoiled_points')))
        elif running(out):state='evaluating' if step==(640 if ds=='hera' else 3200) else 'training'
        elif read(out/'job.json').get('state')=='failed':state='failed'
        elif not (Path('prepared')/ds/'READY').exists():state='waiting_data'
        else:state='queued'
        status.append(dict(**tags,state=state,step=step))
    for ds in DATASETS:
        folds=list(range(5 if ds=='imagespc' else 1))
        for model in MODELS:
            for fold in folds:
                for seed in SEEDS:
                    j=read(Path('runs')/ds/model/f'fold{fold}_seed{seed}'/'result.json')
                    if j:results[ds,model,fold,seed]=j
        for arm in STAGES:
            by_seed={s:delta(results,ds,arm,s,folds) for s in SEEDS}
            seeds=[s for s in SEEDS if by_seed[s] is not None]
            row=dict(dataset=ds,stage=arm,completed_runs=sum((ds,arm,f,s) in results for f in folds for s in SEEDS),
                     expected_runs=len(folds)*len(SEEDS),complete_seeds=','.join(map(str,seeds)))
            if seeds:
                vals=[by_seed[s]['mIoU'] for s in seeds]
                row.update(mIoU_mean=np.mean(vals),mIoU_sample_sd=np.std(vals,ddof=1) if len(seeds)>1 else None,
                           mAcc_mean=np.mean([by_seed[s]['mAcc'] for s in seeds]),OA_mean=np.mean([by_seed[s]['OA'] for s in seeds]))
                refs={}
                for model in ('local',*MODELS):
                    matches=[delta(results,ds,model,s,folds) for s in seeds]
                    if all(matches):refs[model]=np.mean([v['mIoU'] for v in matches])
                if 'local' in refs:row['delta_vs_paired_A0']=np.mean(vals)-refs['local']
                if 'ptv3' in refs:row['delta_vs_original_ptv3']=np.mean(vals)-refs['ptv3']
                available=[m for m in MODELS if m in refs]
                if available:
                    best=max(available,key=refs.get)
                    row.update(strongest_available_matched_baseline=best,matched_baselines=','.join(available),
                               delta_vs_strongest_available=np.mean(vals)-refs[best])
            summary.append(row)
        for fold in folds:
            for seed in SEEDS:
                a=results.get((ds,'local',fold,seed));b=results.get((ds,'carta',fold,seed))
                if not (a and b):continue
                for i,src in enumerate(LABELS[ds]):
                    denominator=a['metrics']['support'][i]
                    assert denominator==b['metrics']['support'][i]
                    if not denominator:continue
                    for k,dst in enumerate(LABELS[ds]):
                        if i==k:continue
                        old=a['metrics']['confusion'][i][k]/denominator*100
                        new=b['metrics']['confusion'][i][k]/denominator*100
                        pairs.append(dict(dataset=ds,fold=fold,seed=seed,true_class=src,predicted_class=dst,
                                          support=denominator,A0_error_pct=old,CARTA_error_pct=new,delta_pp=new-old))
    write_csv('job_status.csv',list(status[0]),status)
    write_csv('measured_runs.csv',['dataset','stage','fold','seed','mIoU','mAcc','OA','raw_points','parameters',
                                  'boundary_mIoU','pre_evidence_mIoU','shuffled_relations_mIoU','corrected','spoiled'],measured)
    write_csv('ablation.csv',['dataset','stage','completed_runs','expected_runs','complete_seeds','mIoU_mean',
              'mIoU_sample_sd','mAcc_mean','OA_mean','delta_vs_paired_A0','delta_vs_original_ptv3',
              'strongest_available_matched_baseline','matched_baselines','delta_vs_strongest_available'],summary)
    write_csv('directional_errors.csv',['dataset','fold','seed','true_class','predicted_class','support','A0_error_pct','CARTA_error_pct','delta_pp'],pairs)
    tmp=OUT/'status.tmp'
    tmp.write_text(json.dumps(dict(utc=time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime()),total=len(status),
        completed=len(measured),active=[r for r in status if r['state'] in ('training','evaluating')],
        failed=[r for r in status if r['state']=='failed']),indent=2));tmp.replace(OUT/'status.json')


if __name__=='__main__':
    import sys
    while True:
        OUT.mkdir(parents=True,exist_ok=True)
        with (OUT/'report.lock').open('a') as lock:
            fcntl.flock(lock,fcntl.LOCK_EX);make_report()
        status = read(OUT/'status.json')
        if '--watch' not in sys.argv or status['completed'] == status['total']:break
        time.sleep(40)
