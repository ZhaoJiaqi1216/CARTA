"""Summarize measured seeds only after all their test folds have finished."""
import csv
import json
from pathlib import Path
import numpy as np
from benchmark_scope import ACTIVE_DATASETS, BASELINE_MODELS, BASELINE_TOTAL, SEEDS, fold_count
def confusion_scores(c):
    diag=c.diagonal()
    gf=c.sum(1);union=gf+c.sum(0)-diag
    return [float((diag[union>0]/union[union>0]).mean()*100),
            float((diag[gf>0]/gf[gf>0]).mean()*100),float(diag.sum()/c.sum()*100)]
def write_csv(path,rows):
    tmp=path.with_suffix('.partial')
    with tmp.open('w',encoding='utf-8-sig',newline='') as f:csv.writer(f).writerows(rows)
    tmp.replace(path)
models=BASELINE_MODELS
seeds=SEEDS
out=Path('benchmarks')
out.mkdir(parents=True, exist_ok=True)
allruns=[['dataset','model','seed','fold','mIoU_pct','mAcc_pct','OA_pct','evaluated_raw_points','file']]
plan=[['dataset','model','fold','seed','state','result_file']]
summ=[['dataset','model','origin','completed_folds_times_seeds','expected','fully_evaluated_seeds','mIoU_pct','mIoU_sample_sd','mAcc_pct','OA_pct','status']]
for ds in ACTIVE_DATASETS:
    for model in models:
        full=[];n=0;folds=fold_count(ds)
        for seed in seeds:
            cm=[]
            for fold in range(folds):
                p=Path('runs')/ds/model/f'fold{fold}_seed{seed}'/'result.json'
                if p.is_file():
                    job_state='measured'
                else:
                    key=f'{ds}_{model}_f{fold}_s{seed}'
                    jf=out/'jobs'/(key+'.json')
                    if jf.is_file():
                        job_state=json.loads(jf.read_text()).get('status','scheduled')
                    elif not (Path('prepared')/ds/'READY').is_file():
                        job_state='waiting_for_verified_training_data'
                    elif not (out/'enabled'/model).is_file():
                        job_state='waiting_for_model'
                    else:
                        job_state='ready_in_gpu_queue'
                plan.append([ds,model,fold,seed,job_state,str(p)])
                if not p.is_file():continue
                j=json.loads(p.read_text());c=np.array(j['metrics']['confusion'],dtype=np.int64)
                measured=confusion_scores(c)
                assert all(abs(a-j['metrics'][k])<1e-5 for a,k in zip(measured,['mIoU','mAcc','OA']))
                allruns.append([ds,model,seed,fold,*[round(a,5) for a in measured],int(c.sum()),str(p)])
                cm.append(c);n+=1
            if len(cm)==folds:full.append(confusion_scores(sum(cm)))
        avg=np.array(full).mean(0) if full else ['','','']
        sd=round(float(np.array(full)[:,0].std(ddof=1)),5) if len(full)>1 else ''
        req=len(seeds)*folds
        state='complete' if n==req else 'partial' if n else 'pending'
        if any(json.loads(p.read_text()).get('status')=='failed' for p in (out/'jobs').glob(ds+'_'+model+'_*.json')):state+=' (check failed job)'
        summ.append([ds,model,'server_measured',n,req,len(full),*[round(x,5) if x!='' else '' for x in (avg[0],sd,avg[1],avg[2])],state])
assert len(plan)-1 == BASELINE_TOTAL
write_csv(out/'job_plan.csv',plan)
write_csv(out/'measured_runs.csv',allruns)
write_csv(out/'baseline_matrix.csv',summ)
