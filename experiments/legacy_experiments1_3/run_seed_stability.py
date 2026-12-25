#!/usr/bin/env python3
"""Paired full-history model-seed stability and paper-defined frozen masking.

No label subsampling, no new hyperparameter search, no test-set reselection.
"""
from __future__ import annotations
import argparse, copy, gc, importlib.metadata, json, os, random, signal
import subprocess, sys, time, traceback
from pathlib import Path
from datetime import datetime, timezone

HERE=Path(__file__).resolve().parent
for k in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','NUMEXPR_MAX_THREADS'):
    os.environ.setdefault(k,'2')
os.environ.setdefault('HF_HUB_OFFLINE','1')
os.environ.setdefault('TABPFN_DISABLE_TELEMETRY','1')
os.environ.setdefault('HF_HUB_DISABLE_TELEMETRY','1')
import frozen_support as F
MODELS=('xgboost','tabpfn')
METRICS=('R2','RMSE','MAE','nMAE')
SEEDS=list(range(42,52))
SMOKE_TASKS={('GRE-fr_UB','Road traffic'),('FLO_SUB','Sea-salt')}

def seed_all(seed):
    import numpy as np, torch
    random.seed(seed);np.random.seed(seed);torch.manual_seed(seed)
    if torch.cuda.is_available():torch.cuda.manual_seed_all(seed)
    torch.set_num_threads(2)
    torch.backends.cudnn.benchmark=False;torch.backends.cudnn.deterministic=True
    torch.set_float32_matmul_precision('highest')

def path1(root,t,model,seed):
    return root/'experiment_1_full_history_10seed'/'runs'/t['site']/t['slug']/f'seed{seed}'/model

def path3(root,t,model,seed,k):
    return root/'experiment_3_paper_top5_10seed'/'runs'/t['site']/t['slug']/f'seed{seed}'/model/f'top{k}'

def complete(p,fp,kind):
    if not (p/'done.json').exists():return False
    d=F.read(p/'done.json')
    F.need(d['fingerprint']==fp,'Protocol/environment changed; use another output directory: '+str(p))
    required={'metrics.json','condition_inputs.json','predictions.csv.gz'}
    if kind=='baseline':required.add('model.ubj' if '/xgboost' in p.as_posix() else 'model.tabpfn_fit')
    else:required.add('masked_inputs.npz')
    F.need(d['status']=='complete' and required<=set(d['files']),'Incomplete seal: '+str(p))
    for name,h in d['files'].items():
        F.need(Path(name).name==name and (p/name).is_file() and F.sha(p/name)==h,'Missing/changed completed file: '+str(p/name))
    return True

def check_prediction(actual,expected,den,label):
    import numpy as np
    error=float(np.max(np.abs(np.asarray(actual,float)-np.asarray(expected,float))))
    tolerance=1e-7+1e-6*max(1.,den)
    F.need(error<=tolerance,f'{label}: prediction difference {error} exceeds {tolerance}; do not relax silently')
    return {'max_absolute_difference':error,'tolerance':tolerance,'passed':True}

def import_vendor(base):
    sys.path.insert(0,str(base/'vendor/tabpfn/src'))

def load_saved(p,model,checkpoint,root,seed):
    seed_all(seed)
    if model=='xgboost':
        from xgboost import XGBRegressor
        obj=XGBRegressor();obj.load_model(p/'model.ubj');obj.set_params(device='cpu',n_jobs=2)
        return obj
    from tabpfn import TabPFNRegressor
    state,_=F.relocated_state(p/'model.tabpfn_fit',checkpoint,root/'restored_fit_cache')
    return TabPFNRegressor.load_from_fit_state(state,device='cuda')

def precheck(a):
    import numpy as np, pandas as pd, torch
    base=a.base.resolve();parent=base/'results';p=F.read(parent/'protocol.json')
    manifest=F.read(HERE/'paper_top5_masking_manifest.json')
    F.need(F.digest(p['identity'])==p['run_fingerprint']==manifest['parent_run_fingerprint'],'Wrong parent scientific protocol')
    for rel in ['data/chemistry_and_pmf_labels.csv','data/tasks_69.json','config.json']:
        F.need(F.sha(base/rel)==p['identity']['manifest']['files'][rel],'Changed parent data/config: '+rel)
    checkpoint=base/'models/tabpfn-v3-regressor-v3_default.ckpt'
    F.need(F.sha(checkpoint)==p['config']['checkpoint_sha256'],'Changed pretrained checkpoint')
    for rel,h in p['identity']['manifest']['files'].items():
        if rel.startswith('vendor/tabpfn/') and rel.endswith(('.py','.pt')):
            F.need(F.sha(base/rel)==h,'Changed original TabPFN source/embedding: '+rel)
    tasks=F.read(base/'data/tasks_69.json');F.need(tasks==p['tasks'] and len(tasks)==69,'Changed task universe')
    df=pd.read_csv(base/'data/chemistry_and_pmf_labels.csv').set_index('Data Row Index',drop=False)
    F.need(df.index.is_unique,'Duplicate sample IDs')
    train_ids=set();test_ids=set()
    for t in tasks:
        tr=t['train_ids'];te=t['test_ids'];train_ids.update(tr);test_ids.update(te)
        F.need(set(tr).isdisjoint(te),'Train/test overlap')
        F.need(df.loc[tr+te,'Site'].eq(t['site']).all(),'Wrong site membership')
        F.need(pd.to_datetime(df.loc[tr,'Date'],format='mixed').max()<pd.to_datetime(df.loc[te,'Date'],format='mixed').min(),'Chronological boundary violated')
        F.need(np.isfinite(df.loc[tr+te,t['target']].astype(float)).all(),'Missing PMF label; never fill with zero')
        for model in MODELS:
            b=F.baseline_folder(parent,t,model);seal=F.read(b/'done.json')
            F.need(seal['run_fingerprint']==p['run_fingerprint'],'Wrong saved baseline seal')
            names=['condition_inputs.json','metrics.json','predictions.csv.gz','model.ubj' if model=='xgboost' else 'model.tabpfn_fit']
            if model=='xgboost':names+=['tuning_results.csv','cv_splits.csv','cv_summary.json']
            for n in names:F.need(F.sha(b/n)==seal['files'][n],'Changed original baseline artifact: '+str(b/n))
            m=F.read(b/'metrics.json');ids=F.read(b/'condition_inputs.json')
            F.need(ids['train_ids']==tr and ids['test_ids']==te and ids['features']==m['features']==t['features'],'Parent sample/feature order mismatch')
            if model=='xgboost':
                search=pd.read_csv(b/'tuning_results.csv')
                F.need(len(search)==32 and m['candidate_count']==32 and m['cv_folds']==3,'Original tuning evidence incomplete')
    F.need(len(train_ids)==1865 and len(test_ids)==472 and train_ids.isdisjoint(test_ids),'Unexpected temporal sample counts')
    current=F.env();current.update(gpu=torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,torch_cuda=torch.version.cuda)
    F.need(torch.cuda.is_available(),'CUDA GPU required; CPU fallback is disabled')
    issues=[];old=p['identity']['environment']
    for k,v in old['packages'].items():
        if current['packages'].get(k)!=v:issues.append(f'{k}: {current["packages"].get(k)} vs {v}')
    if current['python'].split('.')[:2]!=['3','11']:issues.append('Python 3.11 required')
    if current['gpu']!=old['gpu']:issues.append(f'GPU: {current["gpu"]} vs {old["gpu"]}')
    if a.local_qa:
        F.need(a.smoke,'--local-qa is restricted to smoke scope and is never a scientific complete run')
    else:F.need(not issues,'Reuse original server environment: '+'; '.join(issues))
    if a.smoke:tasks=[t for t in tasks if (t['site'],t['target']) in SMOKE_TASKS]
    seeds=SEEDS[:2] if a.smoke else SEEDS
    identity={'protocol':'pm10_full_history_model_seed_stability_paired_top5_v1_20261103',
      'parent_fingerprint':p['run_fingerprint'],'seeds':seeds,'tasks':tasks,'environment':current,
      'scope':'local_QA' if a.local_qa else 'smoke' if a.smoke else 'full',
      'program_sha256':F.sha(Path(__file__)),'support_sha256':F.sha(HERE/'frozen_support.py'),
      'masking_manifest':manifest,'xgboost_policy':'Freeze each task full-history 32-candidate/3-fold tuned parameters; vary final estimator random_state only; no new tuning',
      'tabpfn_policy':'Fixed v3 checkpoint,8 estimators; vary final estimator random_state',
      'split_policy':'Exact parent train/test sample IDs, dates, reference labels and feature order; no label resampling',
      'normalization':'SD(ddof=0) of complete historical labels, unchanged for every condition and seed',
      'negative_values':'Preserve signs, no clipping, no median imputation',
      'uncertainty':'Mean seeds within task, mean available sources within site, equal site weights; paired site bootstrap5000; model-seed SD separately',
      'interpretation':'Chronological prediction against retrospective full-period PMF reference labels, not independent prospective PMF validation'}
    return base,parent,p,manifest,df,tasks,seeds,checkpoint,identity

def prediction_frame(t,ids,split,y,p,df,seed,model,k):
    import numpy as np,pandas as pd
    return pd.DataFrame({'Data Row Index':ids,'Site':t['site'],'Source':t['target'],'Split':split,
       'Date':df.loc[ids,'Date'].to_numpy(),'Observed':np.asarray(y,float),'Predicted':np.asarray(p,float),
       'Residual':np.asarray(y,float)-np.asarray(p,float),'Model Seed':seed,'Model':model,'Top k':k})

def baseline(root,t,model,seed,base,parent,p,df,checkpoint,fp,qa,log):
    import numpy as np,pandas as pd
    dest=path1(root,t,model,seed);origin=F.baseline_folder(parent,t,model);old=F.read(origin/'metrics.json')
    tr=t['train_ids'];te=t['test_ids'];cols=t['features']
    x=df.loc[tr,cols].astype(float);xt=df.loc[te,cols].astype(float)
    y=df.loc[tr,t['target']].astype(float).to_numpy();yt=df.loc[te,t['target']].astype(float).to_numpy()
    den=float(np.std(y,ddof=0));reused=False;new_fit=False
    F.need(den==old['normalization_denominator'],'Normalization denominator changed')
    if complete(dest,fp,'baseline'):
        m=F.read(dest/'metrics.json');saved=pd.read_csv(dest/'predictions.csv.gz',float_precision='round_trip')
        obj=load_saved(dest,model,checkpoint,root,seed)
        ptest=np.asarray(obj.predict(xt),float).reshape(-1)
        check_prediction(ptest,saved[saved.Split.eq('test')].Predicted.to_numpy(),den,'Resume baseline')
        log(f'RESUME {t["site"]} | {t["target"]} | {model} | seed={seed}')
        return obj,m,ptest,False
    started=time.perf_counter();dest.mkdir(parents=True,exist_ok=True);seed_all(seed)
    assignment={'site':t['site'],'target':t['target'],'task_id':t['task_id'],'model_seed':seed,
      'train_ids':tr,'test_ids':te,'features':cols,'sampling_seed':None,'nominal_train_percent':100,
      'normalization_denominator':den,'normalization_ddof':0,'parent_fingerprint':p['run_fingerprint']}
    F.write(dest/'condition_inputs.json',assignment)
    if seed==42 and not qa:
        obj=load_saved(origin,model,checkpoint,root,seed)
        ptr=np.asarray(obj.predict(x),float).reshape(-1);ptest=np.asarray(obj.predict(xt),float).reshape(-1)
        saved=pd.read_csv(origin/'predictions.csv.gz',float_precision='round_trip')
        trcheck=check_prediction(ptr,saved[saved.Split.eq('train')].Predicted.to_numpy(),den,'Original seed42 training')
        techeck=check_prediction(ptest,saved[saved.Split.eq('test')].Predicted.to_numpy(),den,'Original seed42 test')
        F.write(dest/'original_seed42_reproduction.json',{'train':trcheck,'test':techeck,'source':str(origin),'model_sha256':F.sha(origin/('model.ubj' if model=='xgboost' else 'model.tabpfn_fit'))})
        reused=True
    else:
        if model=='xgboost':
            from xgboost import XGBRegressor
            obj=XGBRegressor(objective='reg:squarederror',tree_method='hist',device='cpu',n_jobs=2,
                random_state=seed,verbosity=0,**old['selected_params'])
            obj.fit(x,y,verbose=False)
        else:
            from tabpfn import TabPFNRegressor
            obj=TabPFNRegressor(**p['config']['tabpfn'],model_path=str(checkpoint),device='cuda',random_state=seed)
            obj.fit(x,y);F.need(int(obj.n_estimators_)==8,'Estimator budget changed')
        new_fit=True
        ptr=np.asarray(obj.predict(x),float).reshape(-1);ptest=np.asarray(obj.predict(xt),float).reshape(-1)
    filename='model.ubj' if model=='xgboost' else 'model.tabpfn_fit'
    if model=='xgboost':obj.save_model(dest/filename)
    else:obj.save_fit_state(dest/filename)
    m={'site':t['site'],'target':t['target'],'task_id':t['task_id'],'model':model,'model_seed':seed,
       'n_train':len(tr),'n_test':len(te),'features':cols,'normalization_denominator':den,
       'train':F.scores(y,ptr,den),'test':F.scores(yt,ptest,den),'reused_original_seed42':reused,
       'new_model_fits':int(new_fit),'hyperparameter_policy':'fixed original full-history tuned settings',
       'selected_params':old.get('selected_params'),'original_tuning_results_sha256':F.sha(origin/'tuning_results.csv') if model=='xgboost' else None,
       'elapsed_seconds':time.perf_counter()-started,'completed_at_utc':F.now(),'fingerprint':fp}
    F.csv(dest/'predictions.csv.gz',pd.concat([prediction_frame(t,tr,'train',y,ptr,df,seed,model,0),prediction_frame(t,te,'test',yt,ptest,df,seed,model,0)],ignore_index=True))
    F.write(dest/'metrics.json',m)
    names=['condition_inputs.json','metrics.json','predictions.csv.gz',filename]
    if reused:names+=['original_seed42_reproduction.json']
    F.seal(dest,fp,names)
    log(f'BASELINE DONE {t["site"]} | {t["target"]} | {model} | seed={seed} | test R2={m["test"]["R2"]} | seconds={m["elapsed_seconds"]:.1f} | reused={reused}')
    return obj,m,ptest,new_fit

def run_lane(a,ctx,root,fp,model):
    import numpy as np,pandas as pd,torch
    base,parent,p,manifest,df,tasks,seeds,checkpoint,identity=ctx
    import_vendor(base);log=F.Log(root);total=len(tasks)*len(seeds);done=0;newfits=0;new_masks=0
    progress=root/f'progress_{model}.json';started=time.perf_counter()
    def update(status):F.write(progress,{'status':status,'model':model,'baseline_groups_complete':done,'baseline_groups_expected':total,'new_model_fits_this_launch':newfits,'new_mask_records_this_launch':new_masks,'updated_at_utc':F.now(),'pid':os.getpid()})
    with F.Lock(root/'worker_locks'/f'{model}.lock'):
        update('running')
        try:
            for t in tasks:
                for seed in seeds:
                    b=path1(root,t,model,seed)
                    if complete(b,fp,'baseline') and all(complete(path3(root,t,model,seed,k),fp,'mask') for k in range(1,6)):
                        done+=1;update('running');continue
                    log(f'START {t["site"]} | {t["target"]} | {model} | model_seed={seed}')
                    obj,bm,p0,newfit=baseline(root,t,model,seed,base,parent,p,df,checkpoint,fp,a.local_qa,log)
                    newfits+=int(newfit)
                    x=df.loc[t['test_ids'],t['features']].astype(float);yt=df.loc[t['test_ids'],t['target']].to_numpy(float)
                    previous=x;last=p0
                    for k in range(1,6):
                        d=path3(root,t,model,seed,k);z,info=F.masked(x,manifest['ranking_by_source'][t['target']],k)
                        if complete(d,fp,'mask'):
                            last=pd.read_csv(d/'predictions.csv.gz',float_precision='round_trip').Predicted.to_numpy(float);previous=z;continue
                        tic=time.perf_counter();d.mkdir(parents=True,exist_ok=True)
                        prediction=last.copy() if np.array_equal(z.to_numpy(),previous.to_numpy(),equal_nan=True) else np.asarray(obj.predict(z),float).reshape(-1)
                        score=F.scores(yt,prediction,bm['normalization_denominator'])
                        ids={'site':t['site'],'target':t['target'],'task_id':t['task_id'],'model':model,'model_seed':seed,'top_k':k,
                          'train_ids':t['train_ids'],'test_ids':t['test_ids'],'features':t['features'],**info}
                        F.write(d/'condition_inputs.json',ids)
                        temp=d/'masked_inputs.tmp'
                        with temp.open('wb') as h:np.savez_compressed(h,values=z.to_numpy(float),features=np.asarray(t['features'],dtype='U'),test_ids=np.asarray(t['test_ids']))
                        temp.replace(d/'masked_inputs.npz')
                        delta={metric:score[metric]-bm['test'][metric] if score[metric] is not None and bm['test'][metric] is not None else None for metric in METRICS}
                        metrics={'site':t['site'],'target':t['target'],'task_id':t['task_id'],'model':model,'model_seed':seed,'top_k':k,
                          'n_train':bm['n_train'],'n_test':bm['n_test'],'normalization_denominator':bm['normalization_denominator'],
                          'train_reference':bm['train'],'test':score,'baseline_test':bm['test'],'delta_from_same_seed_baseline':delta,
                          'baseline_directory':str(b.relative_to(root)),'baseline_done_sha256':F.sha(b/'done.json'),
                          'new_model_fits':0,'elapsed_seconds':time.perf_counter()-tic,'completed_at_utc':F.now(),'fingerprint':fp}
                        F.csv(d/'predictions.csv.gz',prediction_frame(t,t['test_ids'],'test',yt,prediction,df,seed,model,k))
                        F.write(d/'metrics.json',metrics);F.seal(d,fp,['condition_inputs.json','metrics.json','predictions.csv.gz','masked_inputs.npz'])
                        new_masks+=1;previous=z;last=prediction
                    del obj;gc.collect();torch.cuda.empty_cache() if model=='tabpfn' else None
                    done+=1;update('running')
            update('lane_complete')
            F.write(root/f'runtime_{model}.json',{'elapsed_seconds':time.perf_counter()-started,'new_fits':newfits,'new_mask_records':new_masks,'groups':done})
        except BaseException:
            update('failed');log(traceback.format_exc());raise

def audit(root,ctx,fp):
    """Read-only independent scores with sklearn, no model import or fitting."""
    import numpy as np,pandas as pd
    from sklearn.metrics import r2_score,mean_absolute_error,mean_squared_error
    base,parent,p,manifest,df,tasks,seeds,checkpoint,identity=ctx
    report={'checked_at_utc':F.now(),'scope':identity['scope'],'all_complete':False,'full_protocol_complete':False,
      'expected_baselines':len(tasks)*len(seeds)*2,'expected_masks':len(tasks)*len(seeds)*2*5,
      'checked_baselines':0,'checked_masks':0,'missing':[],'errors':[]}
    def independent(y,pr,den):
        return dict(R2=float(r2_score(y,pr)) if len(y)>1 and np.var(y)>0 else None,
          RMSE=float(mean_squared_error(y,pr)**.5),MAE=float(mean_absolute_error(y,pr)),nMAE=float(mean_absolute_error(y,pr)/den))
    def close(a,b):
        for m in METRICS:
            F.need(a[m] is None and b[m] is None or a[m] is not None and b[m] is not None and np.isclose(a[m],b[m],rtol=1e-8,atol=1e-8),'Independent metric mismatch: '+m)
    for t in tasks:
        for seed in seeds:
            for model in MODELS:
                b=path1(root,t,model,seed)
                if not (b/'done.json').exists():report['missing'].append(str(b));continue
                try:
                    complete(b,fp,'baseline');bm=F.read(b/'metrics.json');ids=F.read(b/'condition_inputs.json')
                    F.need(ids['train_ids']==t['train_ids'] and ids['test_ids']==t['test_ids'] and ids['features']==t['features'],'Baseline IDs/features changed')
                    F.need(ids['model_seed']==bm['model_seed']==seed,'Wrong baseline model seed')
                    den=float(np.std(df.loc[t['train_ids'],t['target']].to_numpy(float),ddof=0))
                    F.need(den==bm['normalization_denominator'],'Baseline normalization changed')
                    pr=pd.read_csv(b/'predictions.csv.gz',float_precision='round_trip')
                    F.need(len(pr)==len(t['train_ids'])+len(t['test_ids']) and set(pr.Split)=={'train','test'},'Wrong baseline prediction partitions')
                    for split,sids in [('train',t['train_ids']),('test',t['test_ids'])]:
                        arr=pr[pr.Split.eq(split)]
                        F.need(arr['Data Row Index'].tolist()==sids and arr.Site.eq(t['site']).all() and arr.Source.eq(t['target']).all(),'Prediction row/label/site mismatch')
                        F.need(arr['Model Seed'].eq(seed).all() and arr.Model.eq(model).all() and arr['Top k'].eq(0).all(),'Baseline prediction seed/model mismatch')
                        F.need(np.array_equal(arr.Observed.to_numpy(),df.loc[sids,t['target']].to_numpy(float)),'Changed reference label')
                        F.need(pd.to_datetime(arr.Date,format='mixed').tolist()==pd.to_datetime(df.loc[sids,'Date'],format='mixed').tolist(),'Changed date')
                        F.need(np.allclose(arr.Residual,arr.Observed-arr.Predicted,rtol=1e-10,atol=1e-9),'Wrong residual')
                        close(independent(arr.Observed,arr.Predicted,den),bm[split])
                    if model=='xgboost':F.need(bm['selected_params']==F.read(F.baseline_folder(parent,t,model)/'metrics.json')['selected_params'],'Frozen tuned parameters changed')
                    if seed==42 and not identity['scope']=='local_QA':
                        F.need(bm['reused_original_seed42'],'Original seed42 was not reused')
                        check=F.read(b/'original_seed42_reproduction.json');F.need(check['train']['passed'] and check['test']['passed'],'Original seed42 failed reproduction')
                    p0=pr[pr.Split.eq('test')].Predicted.to_numpy(float)
                    report['checked_baselines']+=1
                    x=df.loc[t['test_ids'],t['features']].astype(float);last=p0;previous=x
                    for k in range(1,6):
                        d=path3(root,t,model,seed,k)
                        if not (d/'done.json').exists():report['missing'].append(str(d));continue
                        complete(d,fp,'mask');mi=F.read(d/'metrics.json');a=F.read(d/'condition_inputs.json')
                        z,info=F.masked(x,manifest['ranking_by_source'][t['target']],k)
                        F.need(a['train_ids']==t['train_ids'] and a['test_ids']==t['test_ids'] and a['features']==t['features'],'Mask condition sample/feature mismatch')
                        F.need(a['model_seed']==mi['model_seed']==seed and a['top_k']==mi['top_k']==k,'Seed/Top-k mismatch')
                        F.need(all(a[key]==v for key,v in info.items()),'Mask availability/cell counts mismatch')
                        with np.load(d/'masked_inputs.npz',allow_pickle=False) as zz:
                            F.need(zz['test_ids'].tolist()==t['test_ids'] and zz['features'].tolist()==t['features'] and np.array_equal(zz['values'],z.to_numpy(float),equal_nan=True),'Saved actual mask matrix differs')
                        pred=pd.read_csv(d/'predictions.csv.gz',float_precision='round_trip')
                        F.need(pred['Data Row Index'].tolist()==t['test_ids'] and pred.Split.eq('test').all(),'Masked prediction IDs differ')
                        F.need(pred.Site.eq(t['site']).all() and pred.Source.eq(t['target']).all() and pred['Model Seed'].eq(seed).all() and pred.Model.eq(model).all() and pred['Top k'].eq(k).all(),'Masked prediction site/source/seed/model mismatch')
                        F.need(np.array_equal(pred.Observed.to_numpy(),df.loc[t['test_ids'],t['target']].to_numpy(float)),'Masked reference labels changed')
                        F.need(pd.to_datetime(pred.Date,format='mixed').tolist()==pd.to_datetime(df.loc[t['test_ids'],'Date'],format='mixed').tolist(),'Masked dates changed')
                        F.need(mi['baseline_done_sha256']==F.sha(b/'done.json') and mi['baseline_directory']==str(b.relative_to(root)),'Wrong paired baseline reference')
                        F.need(mi['normalization_denominator']==den and mi['baseline_test']==bm['test'] and mi['train_reference']==bm['train'] and mi['new_model_fits']==0,'Baseline/normalization/training reference mismatch')
                        close(independent(pred.Observed,pred.Predicted,den),mi['test'])
                        expected={m:mi['test'][m]-bm['test'][m] if mi['test'][m] is not None and bm['test'][m] is not None else None for m in METRICS}
                        close(expected,mi['delta_from_same_seed_baseline'])
                        if np.array_equal(z.to_numpy(),previous.to_numpy(),equal_nan=True):F.need(np.array_equal(pred.Predicted.to_numpy(),last),'No-change stage changed predictions')
                        if not info['actually_perturbed']:F.need(np.array_equal(pred.Predicted.to_numpy(),p0),'No-op interpreted as actual perturbation')
                        previous=z;last=pred.Predicted.to_numpy(float);report['checked_masks']+=1
                except Exception as exc:report['errors'].append({'path':str(b),'error':str(exc)})
            # Chemical interventions must match across models at every seed/k.
            for k in range(1,6):
                pp=[path3(root,t,m,seed,k)/'condition_inputs.json' for m in MODELS]
                if all(q.exists() for q in pp):
                    aa,bb=map(F.read,pp)
                    keys=('train_ids','test_ids','features','requested_species','available_species','unavailable_species','new_nan_cells_cumulative')
                    if any(aa[j]!=bb[j] for j in keys):report['errors'].append({'task':t['task_id'],'seed':seed,'top_k':k,'error':'Models received different masking conditions'})
    report['all_complete']=not report['missing'] and not report['errors'] and report['checked_baselines']==report['expected_baselines'] and report['checked_masks']==report['expected_masks']
    report['full_protocol_complete']=report['all_complete'] and identity['scope']=='full' and report['checked_baselines']==1380 and report['checked_masks']==6900
    F.write(root/'independent_verification.json',report);return report

def summarize(root,ctx):
    import numpy as np,pandas as pd
    tasks=ctx[5];seeds=ctx[6];scope=ctx[-1]['scope'];rows=[]
    for t in tasks:
        for seed in seeds:
            for model in MODELS:
                bm=F.read(path1(root,t,model,seed)/'metrics.json')
                for k in range(6):
                    m=bm if k==0 else F.read(path3(root,t,model,seed,k)/'metrics.json')
                    row={j:bm[j] for j in ('site','target','task_id','model','model_seed','n_train','n_test','normalization_denominator')};row['top_k']=k
                    row['actually_perturbed']=False if k==0 else F.read(path3(root,t,model,seed,k)/'condition_inputs.json')['actually_perturbed']
                    for metric in METRICS:
                        row['test_'+metric]=m['test'][metric];row['baseline_'+metric]=bm['test'][metric]
                        row['delta_'+metric]=0. if k==0 else m['delta_from_same_seed_baseline'][metric]
                        row['train_'+metric]=bm['train'][metric]
                    rows.append(row)
    raw=pd.DataFrame(rows);columns=['test_'+m for m in METRICS]+['delta_'+m for m in METRICS]
    F.csv(root/'summary/raw_all_seeds_top0_to_top5.csv',raw)
    F.csv(root/'experiment_1_full_history_10seed/raw_metrics.csv',raw[raw.top_k.eq(0)])
    F.csv(root/'experiment_3_paper_top5_10seed/raw_metrics.csv',raw[raw.top_k.gt(0)])
    stability=raw.groupby(['site','target','model','top_k'])[columns].agg(['mean','median','std','min','max','count'])
    stability.columns=['_'.join(c) for c in stability.columns];F.csv(root/'summary/task_model_seed_stability.csv',stability.reset_index())
    sources=[];sites=[];overall=[];paired=[]
    for population in ('all_tasks','actually_perturbed_tasks'):
        selected=raw if population=='all_tasks' else raw[raw.top_k.gt(0)&raw.actually_perturbed]
        # Seeds are repeated model initializations, not independent sites.
        task=selected.groupby(['site','target','model','top_k'],as_index=False)[columns].mean()
        if task.empty:continue
        for key,g in task.groupby(['target','model','top_k']):
            r=dict(zip(['target','model','top_k'],key));r.update(population=population,n_sites=g.site.nunique())
            for c in columns:r[c+'_mean']=g[c].mean();r[c+'_median']=g[c].median()
            sources.append(r)
        macro=task.groupby(['site','model','top_k'],as_index=False)[columns].mean();macro['population']=population;sites.append(macro)
        for (model,k),g in macro.groupby(['model','top_k']):
            rr={'population':population,'model':model,'top_k':k,'n_sites':len(g)};g=g.sort_values('site');idx=np.random.default_rng(42).integers(0,len(g),size=(5000,len(g)))
            for c in columns:
                v=g[c].to_numpy(float);boot=v[idx].mean(axis=1)
                rr[c+'_site_equal_mean']=v.mean();rr[c+'_site_median']=np.median(v)
                rr[c+'_CI_low'],rr[c+'_CI_high']=np.quantile(boot,[.025,.975])
            overall.append(rr)
        a=macro[macro.model.eq('tabpfn')];b=macro[macro.model.eq('xgboost')]
        pairs=a.merge(b,on=['site','top_k','population'],suffixes=('_tabpfn','_xgboost'),validate='one_to_one')
        for k,g in pairs.groupby('top_k'):
            rr={'population':population,'top_k':k,'n_sites':len(g)};g=g.sort_values('site');idx=np.random.default_rng(42).integers(0,len(g),size=(5000,len(g)))
            for c in columns:
                v=(g[c+'_tabpfn']-g[c+'_xgboost']).to_numpy(float);rr[c+'_difference_mean']=v.mean()
                rr[c+'_difference_CI_low'],rr[c+'_difference_CI_high']=np.quantile(v[idx].mean(axis=1),[.025,.975])
            paired.append(rr)
    F.csv(root/'summary/source_summary.csv',pd.DataFrame(sources));F.csv(root/'summary/site_macro_summary.csv',pd.concat(sites,ignore_index=True))
    F.csv(root/'summary/overall_site_bootstrap.csv',pd.DataFrame(overall));F.csv(root/'summary/paired_model_and_degradation_comparison.csv',pd.DataFrame(paired))
    keys=['site','target','model_seed','top_k'];a=raw[raw.model.eq('tabpfn')];b=raw[raw.model.eq('xgboost')]
    F.csv(root/'summary/paired_task_seed_results.csv',a.merge(b,on=keys,suffixes=('_tabpfn','_xgboost'),validate='one_to_one'))
    coverage=[]
    for t in tasks:
        x=ctx[4].loc[t['test_ids'],t['features']].astype(float)
        for k in range(1,6):
            _,info=F.masked(x,ctx[3]['ranking_by_source'][t['target']],k)
            coverage.append({'site':t['site'],'target':t['target'],'task_id':t['task_id'],'top_k':k,**info})
    F.csv(root/'summary/actual_masking_coverage.csv',pd.DataFrame(coverage))
    F.write(root/'analysis_summary.json',{'scope':scope,'raw_conditions':len(raw),'seed_count':len(seeds),'site_count':len(set(t['site'] for t in tasks)),
       'primary':'Average model seeds within each site-source task, then sources within site, then equal-weight site mean; median also reported',
       'CI':'5000 paired site-level bootstrap draws; 10 seeds are not 10 independent monitoring sites',
       'model_seed_variation':'Task/model/condition SD,min,max,mean,median across model seeds, conditional on fixed selected hyperparameters',
       'no_op':'Unavailable paper species add no missing cells; show actual masking counts and actually perturbed sensitivity cohort',
       'same_seed_delta':'test masked minus test unmasked within task,model,seed; nMAE denominator fixed',
       'experiment2':'Existing label-budget results unchanged. Same exact test IDs. Primary old seed42 baseline is preserved; new 10-seed baselines are a separate stability extension.'})

def main(argv=None):
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--base',type=Path,default=HERE/'pm10_temporal_server')
    parser.add_argument('--output',type=Path,default=HERE/'results_experiments13_10seed')
    parser.add_argument('--check',action='store_true');parser.add_argument('--smoke',action='store_true')
    parser.add_argument('--local-qa',action='store_true',help='Different-environment smoke QA only; never scientific completion')
    parser.add_argument('--worker',choices=MODELS,help=argparse.SUPPRESS);parser.add_argument('--serial',action='store_true',help='Run model lanes sequentially')
    parser.add_argument('--verify-only',action='store_true')
    a=parser.parse_args(argv)
    ctx=precheck(a);identity=ctx[-1];fp=F.digest(identity)
    root=a.output.resolve()
    if a.smoke:root=root/('local_QA' if a.local_qa else 'smoke_test')
    if a.check:
        print(json.dumps({'validation':'passed','scope':identity['scope'],'sites':len(set(t['site'] for t in ctx[5])),'tasks':len(ctx[5]),'model_seeds':ctx[6],
          'expected_baselines':len(ctx[5])*len(ctx[6])*2,'expected_masks':len(ctx[5])*len(ctx[6])*10,
          'full_run_expected_reused_seed42_baselines':138,'full_run_expected_new_model_fits':1242,
          'same_parent_train_and_test_IDs':True,'hyperparameters':'original per-task tuned settings held fixed','environment':identity['environment']},indent=2));return 0
    root.mkdir(parents=True,exist_ok=True)
    protocol=root/'protocol.json'
    if protocol.exists():F.need(F.read(protocol)['fingerprint']==fp,'Existing output has another protocol. Use another output directory; no files were removed.')
    else:F.write(protocol,{'fingerprint':fp,'identity':identity,'created_at_utc':F.now()})
    if a.worker:
        run_lane(a,ctx,root,fp,a.worker);return 0
    with F.Lock(root/'runner.lock'):
        log=F.Log(root);start=time.perf_counter()
        F.write(root/'active_process.json',{'pid':os.getpid(),'executable':sys.executable,'started_at_utc':F.now(),'command':sys.argv,'scope':identity['scope']})
        def status(s,**kw):F.write(root/'progress.json',{'status':s,'scope':identity['scope'],'expected_baselines':len(ctx[5])*len(ctx[6])*2,'expected_masks':len(ctx[5])*len(ctx[6])*10,'updated_at_utc':F.now(),**kw})
        if a.verify_only:
            report=audit(root,ctx,fp);print(json.dumps(report,indent=2));return 0 if report['all_complete'] else 1
        children=[]
        def stop(signum,frame):
            for child in children:
                if child.poll() is None:child.terminate()
            raise KeyboardInterrupt('Stop requested; completed artifacts preserved')
        for sig in (signal.SIGINT,signal.SIGTERM):signal.signal(sig,stop)
        try:
            status('running');log('START two model lanes: XGBoost CPU2 threads; TabPFN one GPU lane. No concurrent GPU fits.')
            if a.serial:
                for model in MODELS:run_lane(a,ctx,root,fp,model)
            else:
                for model in MODELS:
                    command=[sys.executable,'-u',str(Path(__file__).resolve()),'--base',str(a.base.resolve()),'--output',str(a.output.resolve()),'--worker',model]
                    if a.smoke:command.append('--smoke')
                    if a.local_qa:command.append('--local-qa')
                    children.append(subprocess.Popen(command,cwd=HERE))
                F.write(root/'worker_processes.json',{'workers':[{'model':m,'pid':c.pid} for m,c in zip(MODELS,children)],'at_utc':F.now()})
                while any(c.poll() is None for c in children):
                    if any(c.poll() not in (None,0) for c in children):raise RuntimeError('A model lane failed; see log; completed results preserved')
                    time.sleep(2)
                F.need(all(c.returncode==0 for c in children),'Model lane failed')
            status('auditing');report=audit(root,ctx,fp);F.need(report['all_complete'],'Independent audit failed; inspect independent_verification.json')
            status('summarizing');summarize(root,ctx)
            elapsed=time.perf_counter()-start
            runtimes={m:F.read(root/f'runtime_{m}.json') for m in MODELS}
            new_fits=sum(v['new_fits'] for v in runtimes.values())
            new_masks=sum(v['new_mask_records'] for v in runtimes.values())
            expected_new_fits=len(ctx[5])*2*(len(ctx[6]) if a.local_qa else len(ctx[6])-1)
            fresh_smoke=a.smoke and new_fits==expected_new_fits and new_masks==len(ctx[5])*len(ctx[6])*10
            F.write(root/'runtime_summary.json',{'elapsed_seconds_this_launch':elapsed,'model_lanes':runtimes,'smoke_only':a.smoke,
              'rough_full_from_smoke_seconds':elapsed*(69*10)/(len(ctx[5])*len(ctx[6])) if fresh_smoke else None,
              'estimate_note':'Estimate only from a fresh smoke, not a resume. Two real tasks/seeds42,43; size/load/disk and seed42 reuse ratio affect extrapolation; no CV search.'})
            status('local_QA_complete' if a.local_qa else 'smoke_complete' if a.smoke else 'complete',checked_baselines=report['checked_baselines'],checked_masks=report['checked_masks'],full_protocol_complete=report['full_protocol_complete'])
            log('DONE '+json.dumps({'scope':identity['scope'],'elapsed_seconds':elapsed,'checked_baselines':report['checked_baselines'],'checked_masks':report['checked_masks']}));return 0
        except BaseException as exc:
            for c in children:
                if c.poll() is None:c.terminate()
            for c in children:
                try:c.wait(timeout=30)
                except subprocess.TimeoutExpired:c.kill();c.wait()
            status('interrupted' if isinstance(exc,KeyboardInterrupt) else 'failed',error=str(exc));log(traceback.format_exc());raise

if __name__=='__main__':
    if hasattr(sys.stdout,'reconfigure'):sys.stdout.reconfigure(encoding='utf-8')
    raise SystemExit(main())
