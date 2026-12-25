"""Independent read-only audit of rows, dates, labels, preprocessing and metrics."""
from __future__ import annotations
import gzip,json,sqlite3
from pathlib import Path
import numpy as np,pandas as pd
from sklearn.metrics import mean_absolute_error,mean_squared_error,r2_score
import common as C
from models import FINITE

def expected_records(root,cfg,tasks,models,quick=False):
    for t in tasks:
        for model in models:
            for seed in cfg['seeds']:
                yield C.record_path(root,'primary','baseline',t,model,seed),t,model,seed,'primary','baseline',100,None,0
                for k in range(1,6):yield C.record_path(root,'primary','mask',t,model,seed,k=k),t,model,seed,'primary','mask',100,None,k
            for seed in ([42] if quick else cfg['seeds']):yield C.record_path(root,'common','baseline',t,model,seed),t,model,seed,'common','baseline',100,None,0
            for pct in cfg['fractions'][:-1]:
                for sample in ([42] if quick else cfg['seeds']):yield C.record_path(root,'primary','budget',t,model,42,pct,sample),t,model,42,'primary','budget',pct,sample,0

def resolve_model(root,p,fp):
    seen=set()
    while (p/'model_reference.json').exists():
        C.need(str(p) not in seen,'Cyclic model reference');seen.add(str(p));r=C.read(p/'model_reference.json')
        q=(root/r['directory']).resolve();C.need(q.is_relative_to(root.resolve()),'Model reference leaves output root')
        C.need(C.completed(q,fp) and C.sha(q/'done.json')==r['done_sha256'],'Broken model reference');p=q
    return p

def direct_score(y,p,den):
    return {'R2':float(r2_score(y,p)) if len(y)>1 and np.var(y)>0 else None,'RMSE':float(np.sqrt(mean_squared_error(y,p))),
      'MAE':float(mean_absolute_error(y,p)),'nMAE':float(mean_absolute_error(y,p)/den) if den>0 else None}
def close(a,b):
    for m in C.METRICS:C.need(a[m] is None and b[m] is None or a[m] is not None and b[m] is not None and np.isclose(a[m],b[m],rtol=1e-8,atol=1e-8),'Metric mismatch '+m)

def audit(root,cfg,data,tasks,lookup,fp,models,quick=False):
    report={'at_utc':C.now(),'all_records_complete':False,'full_protocol_complete':False,'checked':0,'expected':0,'missing_count':0,'missing_examples':[],
       'errors':[],'counts':{'baseline':0,'budget':0,'mask':0,'common':0},'native_and_common_preprocessing_verified':True}
    for p,t,model,seed,mode,phase,pct,sample,k in expected_records(root,cfg,tasks,models,quick):
        report['expected']+=1
        if not (p/'done.json').exists():
            report['missing_count']+=1
            if len(report['missing_examples'])<20:report['missing_examples'].append(str(p.relative_to(root)))
            continue
        try:
            C.completed(p,fp);m=C.read(p/'metrics.json');a=C.read(p/'condition_inputs.json');pred=pd.read_csv(p/'predictions.csv.gz',float_precision='round_trip')
            ids=lookup[(t['task_id'],pct,sample)] if phase=='budget' else t['train_ids'];te=t['test_ids']
            features=[f for f in t['features'] if data.loc[ids,f].notna().any()]
            C.need(a['train_ids']==ids and a['test_ids']==te and a['features']==features,'Changed raw IDs/features')
            C.need(a['model_seed']==m['model_seed']==seed and a['model']==m['model']==model and a['mode']==m['mode']==mode,'Wrong model/seed/mode')
            den=float(np.std(data.loc[t['train_ids'],t['target']],ddof=0));C.need(m['normalization_denominator']==den,'nMAE denominator changed')
            required_splits=['test'] if phase=='mask' else ['train','test'];C.need(set(pred.Split)==set(required_splits),'Wrong prediction split')
            for split in required_splits:
                rows=pred[pred.Split.eq(split)];sids=ids if split=='train' else te
                C.need(rows['Data Row Index'].tolist()==sids and rows.Site.eq(t['site']).all() and rows.Source.eq(t['target']).all(),'Wrong prediction rows')
                C.need(rows.Model.eq(model).all() and rows['Model Seed'].eq(seed).all() and rows['Mode'].eq(mode).all() and rows['Top k'].eq(k).all(),'Wrong prediction identities')
                C.need(np.array_equal(rows.Observed.to_numpy(float),data.loc[sids,t['target']].to_numpy(float)),'Reference labels changed')
                C.need(pd.to_datetime(rows.Date,format='mixed').tolist()==pd.to_datetime(data.loc[sids,'Date'],format='mixed').tolist(),'Changed dates')
                C.need(np.isfinite(rows.Predicted).all() and np.allclose(rows.Residual,rows.Observed-rows.Predicted,rtol=1e-10,atol=1e-8),'Nonfinite predictions/wrong residual')
                close(direct_score(rows.Observed,rows.Predicted,den),m[split])
            if phase=='mask':
                base=C.record_path(root,'primary','baseline',t,model,seed);C.need(C.completed(base,fp),'Missing same-seed baseline')
                b=C.read(base/'metrics.json');C.need(m['baseline_directory']==str(base.relative_to(root)) and m['baseline_done_sha256']==C.sha(base/'done.json'),'Wrong paired baseline')
                C.need(m['baseline_test']==b['test'] and m['train_reference']==b['train'] and m['new_model_fits']==0,'Frozen model refitted/changed reference')
                x=data.loc[te,features].astype(float);z,info=C.masked(x,cfg['ranking'][t['target']],k)
                C.need(all(a[key]==v for key,v in info.items()),'Wrong actual mask coverage')
                with np.load(p/'masked_inputs.npz',allow_pickle=False) as v:
                    C.need(v['test_ids'].tolist()==te and v['features'].tolist()==features and np.array_equal(v['values'],z.to_numpy(float),equal_nan=True),'Wrong actual raw mask matrix')
                close({q:m['test'][q]-b['test'][q] if m['test'][q] is not None and b['test'][q] is not None else None for q in C.METRICS},m['delta'])
                if not info['actually_perturbed']:
                    bp=pd.read_csv(base/'predictions.csv.gz',float_precision='round_trip');C.need(np.array_equal(pred.Predicted.to_numpy(),bp[bp.Split.eq('test')].Predicted.to_numpy()),'No-op changed predictions')
            else:
                physical=resolve_model(root,p,fp);proc=C.read(physical/'preprocessing.json');x=data.loc[ids,features].to_numpy(float)
                C.need(proc['finite_input']==(mode=='common' or model in FINITE),'Wrong missing-value policy')
                C.need(proc['input_features']==features,'Saved preprocessing schema mismatch')
                means=np.nanmean(x,axis=0);sd=np.nanstd(x,axis=0);variance=sd**2;count=np.isfinite(x).sum(axis=0);eps=np.finfo(np.float64).eps
                sd[(variance<=count*eps*variance+np.square(count*means*eps))|(sd==0)]=1
                C.need(np.allclose(proc['means'],means,rtol=1e-10,atol=1e-10) and np.allclose(proc['scales'],sd,rtol=1e-10,atol=1e-10),'Scaler used data beyond current training rows')
                if model in C.DETERMINISTIC and seed!=42:C.need(m['new_model_fits']==0 and (p/'model_reference.json').exists(),'Deterministic repeats not identified as shared')
                if phase=='budget':
                    full=C.record_path(root,'primary','baseline',t,model,42);bm=C.read(full/'metrics.json');C.need(m['baseline_test']==bm['test'],'Wrong label-budget full reference')
                    close({q:m['test'][q]-bm['test'][q] if m['test'][q] is not None and bm['test'][q] is not None else None for q in C.METRICS},m['delta'])
                if model!='tabpfn' and not m.get('same_preprocessing_reference'):
                    selected=m['selection'];C.need(selected['requested_candidates']==cfg['candidate_limit'] and selected['cv_folds']==3,'Statistical tuning budget changed')
            report['checked']+=1;report['counts']['common' if mode=='common' else phase]+=1
        except Exception as exc:report['errors'].append({'path':str(p.relative_to(root)),'error':str(exc)})
    # No estimator is loaded for this audit. Per-fold records preserve the training/validation boundary.
    for f in (root/'tuning').glob('**/selected.json'):
        try:
            C.need(C.completed(f.parent,fp),'Incomplete or changed tuning artifacts')
            selection=C.read(f);identity=C.read(f.parent/'identity.json');allowed=set(identity['ids']);C.need(selection['identity']==C.digest(identity),'Tuning identity mismatch')
            memberships=pd.read_csv(f.parent/'cv_membership.csv')
            for fold,g in memberships.groupby('fold'):
                tr=g[g.role.eq('train')];va=g[g.role.eq('validation')]
                C.need(set(tr['Data Row Index'])<=allowed and set(va['Data Row Index'])<=allowed and set(tr['Data Row Index']).isdisjoint(va['Data Row Index']),'CV used forbidden sample')
                C.need(pd.to_datetime(tr.Date,format='mixed').max()<pd.to_datetime(va.Date,format='mixed').min(),'CV chronological leakage')
            for cached in C.read(f.parent/'fold_preprocessing.json'):
                x=data.loc[cached['training_ids'],identity['features']].to_numpy(float);mask=np.isfinite(x);count=mask.sum(axis=0)
                mu=np.divide(np.where(mask,x,0).sum(axis=0),count,out=np.zeros(x.shape[1]),where=count>0)
                C.need(np.allclose(mu,cached['state']['means'],rtol=1e-10,atol=1e-10),'CV scaler mean used validation/test rows')
        except Exception as exc:report['errors'].append({'tuning':str(f.parent.relative_to(root)),'error':str(exc)})
    report['all_records_complete']=not report['errors'] and report['missing_count']==0 and report['checked']==report['expected']
    report['full_protocol_complete']=report['all_records_complete'] and not quick and len(tasks)==cfg['cohort']['n_tasks'] and len({t['site'] for t in tasks})==cfg['cohort']['n_sites'] and set(models)==set(C.MODELS)
    C.write(root/'independent_verification.json',report);return report
