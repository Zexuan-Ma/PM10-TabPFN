from __future__ import annotations
import time
from pathlib import Path
import numpy as np,pandas as pd
import common as C
from models import Bundle,NEURAL,FINITE
from tuning import tune

def checkpoint():return "not_required_for_CPU_models"

def input_arrays(data,t,ids):
    features=[f for f in t['features'] if data.loc[ids,f].notna().any()];C.need(features,'No observed historical features')
    return data.loc[ids,features].astype(float),data.loc[ids,t['target']].to_numpy(float),data.loc[t['test_ids'],features].astype(float),data.loc[t['test_ids'],t['target']].to_numpy(float),features


def train_record(root,cfg,data,t,model,seed,mode,phase,ids,pct,sample_seed,selection,fp,log,canonical=None):
    out=C.record_path(root,mode,phase,t,model,seed,pct,sample_seed)
    x,y,xt,yt,features=input_arrays(data,t,ids);den=float(np.std(data.loc[t['train_ids'],t['target']],ddof=0))
    if C.completed(out,fp):
        metrics=C.read(out/'metrics.json');pr=pd.read_csv(out/'predictions.csv.gz',float_precision='round_trip');return None,metrics,pr[pr.Split.eq('test')].Predicted.to_numpy(float)
    tic=time.perf_counter();out.mkdir(parents=True,exist_ok=True)
    assignment={'site':t['site'],'target':t['target'],'task_id':t['task_id'],'model':model,'mode':mode,'phase':phase,'model_seed':seed,'sampling_seed':sample_seed,'training_percent':pct,
      'train_ids':ids,'test_ids':t['test_ids'],'features':features,'excluded_all_missing_features':[f for f in t['features'] if f not in features],'normalization_denominator':den}
    C.write(out/'condition_inputs.json',assignment);files=['condition_inputs.json','predictions.csv.gz','metrics.json']
    obj=None
    if canonical is not None:
        source=C.record_path(root,mode,phase,t,model,42,pct,sample_seed);C.need(C.completed(source,fp),'Deterministic canonical model missing')
        original=pd.read_csv(source/'predictions.csv.gz',float_precision='round_trip');original['Model Seed']=seed;pr=original
        train=canonical['train'];test=canonical['test'];p0=pr[pr.Split.eq('test')].Predicted.to_numpy(float)
        reference={'directory':str(source.relative_to(root)),'done_sha256':C.sha(source/'done.json'),'reason':'Deterministic estimator with identical training data, hyperparameters and preprocessing; not independent seed fits'}
        C.write(out/'model_reference.json',reference);files+=['model_reference.json'];newfit=0
    else:
        params=cfg['tabpfn'] if model=='tabpfn' else selection['params'];obj=Bundle(model,params,seed,mode,checkpoint(),cfg['threads_per_worker']);curve=[]
        obj.fit(x,y,epochs=selection.get('final_epochs') if selection else None,max_epochs=cfg['neural_max_epochs'],patience=cfg['neural_patience'],curve=curve)
        ptr=obj.predict(x);p0=obj.predict(xt);train=C.scores(y,ptr,den);test=C.scores(yt,p0,den);files+=obj.save(out)
        pr=pd.concat([C.prediction_frame(data,t,ids,'train',y,ptr,model,seed,pct,sample_seed,0,mode),C.prediction_frame(data,t,t['test_ids'],'test',yt,p0,model,seed,pct,sample_seed,0,mode)],ignore_index=True)
        if curve:C.csv(out/'training_epochs.csv',pd.DataFrame(curve));files+=['training_epochs.csv']
        newfit=1
    C.csv(out/'predictions.csv.gz',pr)
    metrics={'site':t['site'],'target':t['target'],'task_id':t['task_id'],'model':model,'mode':mode,'phase':phase,'model_seed':seed,'sampling_seed':sample_seed,'training_percent':pct,'top_k':0,
      'n_train':len(ids),'n_test':len(yt),'features':features,'normalization_denominator':den,'train':train,'test':test,'selection':selection,
      'new_model_fits':newfit,'deterministic_seed_reference':canonical is not None,'elapsed_seconds':time.perf_counter()-tic,'completed_at_utc':C.now(),'fingerprint':fp}
    if phase=='budget':
        full=C.record_path(root,'primary','baseline',t,model,42);C.need(C.completed(full,fp),'Matching full-history seed42 baseline missing')
        fullmetrics=C.read(full/'metrics.json');metrics['baseline_test']=fullmetrics['test'];metrics['baseline_directory']=str(full.relative_to(root));metrics['baseline_done_sha256']=C.sha(full/'done.json')
        metrics['delta']={v:test[v]-fullmetrics['test'][v] if test[v] is not None and fullmetrics['test'][v] is not None else None for v in C.METRICS}
    C.write(out/'metrics.json',metrics);C.seal(out,fp,files)
    log(f'DONE {phase} {mode} | {t["site"]} {t["target"]} {model} seed={seed} pct={pct} sample={sample_seed} R2={test["R2"]} seconds={metrics["elapsed_seconds"]:.2f}')
    return obj,metrics,p0


def mask_records(root,cfg,data,t,model,seed,obj,bm,p0,fp,canonical=None):
    x=data.loc[t['test_ids'],bm['features']].astype(float);yt=data.loc[t['test_ids'],t['target']].to_numpy(float);ranking=cfg['ranking'][t['target']];last=p0;previous=x
    base=C.record_path(root,'primary','baseline',t,model,seed)
    for k in range(1,6):
        out=C.record_path(root,'primary','mask',t,model,seed,k=k);z,info=C.masked(x,ranking,k)
        if C.completed(out,fp):last=pd.read_csv(out/'predictions.csv.gz',float_precision='round_trip').Predicted.to_numpy(float);previous=z;continue
        tic=time.perf_counter();out.mkdir(parents=True,exist_ok=True)
        if canonical is not None:
            source=C.record_path(root,'primary','mask',t,model,42,k=k);C.need(C.completed(source,fp),'Deterministic canonical mask missing')
            frame=pd.read_csv(source/'predictions.csv.gz',float_precision='round_trip');frame['Model Seed']=seed;pred=frame.Predicted.to_numpy(float)
        else:
            unchanged=np.array_equal(z.to_numpy(),previous.to_numpy(),equal_nan=True)
            if unchanged:pred=last.copy()
            else:
                if obj is None:
                    obj=Bundle.load(base,checkpoint());restore=obj.predict(x)
                    C.need(np.max(np.abs(restore-p0))<=1e-7+1e-6*max(1,bm['normalization_denominator']),'Restored baseline prediction mismatch; stop without silently relaxing')
                pred=obj.predict(z)
            frame=C.prediction_frame(data,t,t['test_ids'],'test',yt,pred,model,seed,100,None,k,'primary')
        score=C.scores(yt,pred,bm['normalization_denominator']);delta={m:score[m]-bm['test'][m] if score[m] is not None and bm['test'][m] is not None else None for m in C.METRICS}
        a={'site':t['site'],'target':t['target'],'task_id':t['task_id'],'model':model,'mode':'primary','phase':'mask','model_seed':seed,'sampling_seed':None,'training_percent':100,
          'train_ids':t['train_ids'],'test_ids':t['test_ids'],'features':bm['features'],'top_k':k,**info}
        C.write(out/'condition_inputs.json',a)
        tmp=out/'masked_inputs.tmp'
        with tmp.open('wb') as h:np.savez_compressed(h,values=z.to_numpy(float),features=np.asarray(bm['features'],dtype='U'),test_ids=np.asarray(t['test_ids']))
        tmp.replace(out/'masked_inputs.npz');C.csv(out/'predictions.csv.gz',frame)
        meta={**{q:bm[q] for q in ['site','target','task_id','model','model_seed','n_train','n_test','normalization_denominator']},'mode':'primary','phase':'mask','training_percent':100,'sampling_seed':None,'top_k':k,
          'test':score,'train_reference':bm['train'],'baseline_test':bm['test'],'delta':delta,'baseline_directory':str(base.relative_to(root)),'baseline_done_sha256':C.sha(base/'done.json'),
          'new_model_fits':0,'deterministic_seed_reference':canonical is not None,'elapsed_seconds':time.perf_counter()-tic,'completed_at_utc':C.now(),'fingerprint':fp}
        C.write(out/'metrics.json',meta);C.seal(out,fp,['condition_inputs.json','metrics.json','predictions.csv.gz','masked_inputs.npz']);last=pred;previous=z
    return obj


def execute_job(root,cfg,data,t,lookup,job,fp,log,quick):
    kind=job['model'];stage=job['stage'];mode='primary';pct=job['pct'];sample=job['sample_seed']
    ids=t['train_ids'] if stage!='budget' else lookup[(t['task_id'],pct,sample)]
    x,y,xt,yt,features=input_arrays(data,t,ids)
    tuning_folder=root/'tuning'/mode/t['site']/t['slug']/kind/('full' if stage!='budget' else f'p{pct:03}_s{sample}')
    if kind=='tabpfn':selection=None
    else:
        candidates=cfg['candidates'][kind][:cfg['candidate_limit']]
        selection=tune(tuning_folder,kind,x,y,data.loc[ids,'Date'].tolist(),ids,mode,checkpoint(),candidates,cfg,fp)
    seeds=[42] if stage=='budget' else [42] if quick and stage=='control' else cfg['seeds']
    canonical=None
    for seed in seeds:
        obj=None
        try:
            phase='budget' if stage=='budget' else 'baseline'
            obj,bm,p0=train_record(root,cfg,data,t,kind,seed,mode,phase,ids,pct,sample,selection,fp,log,canonical if kind in C.DETERMINISTIC and seed!=42 else None)
            if stage=='baseline':obj=mask_records(root,cfg,data,t,kind,seed,obj,bm,p0,fp,canonical if kind in C.DETERMINISTIC and seed!=42 else None)
            if seed==42:canonical=bm
        finally:
            if obj is not None:obj.close()

