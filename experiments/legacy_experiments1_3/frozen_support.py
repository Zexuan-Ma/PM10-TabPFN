#!/usr/bin/env python3
"""Frozen-model, test-only NaN stress test using the published Fig.4 list."""
from __future__ import annotations
import argparse, gc, hashlib, importlib.metadata, json, math, os, platform
from pathlib import Path
import random, signal, sys, tempfile, time, traceback, zipfile
from datetime import datetime, timezone

HERE = Path(__file__).resolve().parent
MODELS = ('xgboost', 'tabpfn')
METRICS = ('R2', 'RMSE', 'MAE', 'nMAE')
for k in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','NUMEXPR_MAX_THREADS'):
    os.environ.setdefault(k, '2')
os.environ.setdefault('HF_HUB_OFFLINE','1')
os.environ.setdefault('TABPFN_DISABLE_TELEMETRY','1')
os.environ.setdefault('HF_HUB_DISABLE_TELEMETRY','1')

def now(): return datetime.now(timezone.utc).isoformat()
def read(p): return json.loads(Path(p).read_text(encoding='utf-8-sig'))
def sha(p):
    h=hashlib.sha256()
    with Path(p).open('rb') as f:
        for b in iter(lambda:f.read(1024*1024),b''): h.update(b)
    return h.hexdigest()
def digest(v): return hashlib.sha256(json.dumps(v,sort_keys=True).encode()).hexdigest()
def plain(v):
    if isinstance(v,dict): return {k:plain(x) for k,x in v.items()}
    if isinstance(v,(list,tuple)): return [plain(x) for x in v]
    if hasattr(v,'item'): return plain(v.item())
    if isinstance(v,float) and not math.isfinite(v): return None
    return v
def write(p,v):
    p=Path(p);p.parent.mkdir(parents=True,exist_ok=True);tmp=p.with_name(p.name+'.tmp')
    tmp.write_text(json.dumps(plain(v),ensure_ascii=False,indent=2,allow_nan=False),encoding='utf-8');tmp.replace(p)
def csv(p,d):
    p=Path(p);p.parent.mkdir(parents=True,exist_ok=True);tmp=p.with_name(p.name+'.tmp')
    d.to_csv(tmp,index=False,encoding='utf-8-sig',float_format='%.17g',compression='gzip' if p.name.endswith('.gz') else None);tmp.replace(p)
def need(ok,msg):
    if not ok: raise RuntimeError(msg)
class Lock:
    def __init__(self,p):self.p=p
    def __enter__(self):
        self.p.parent.mkdir(parents=True,exist_ok=True);self.f=self.p.open('a+b');self.f.seek(0,2)
        if not self.f.tell():self.f.write(b'0');self.f.flush()
        self.f.seek(0)
        try:
            if os.name=='nt':
                import msvcrt
                msvcrt.locking(self.f.fileno(),msvcrt.LK_NBLCK,1)
            else:
                import fcntl
                fcntl.flock(self.f.fileno(),fcntl.LOCK_EX|fcntl.LOCK_NB)
        except OSError as exc:
            self.f.close();raise RuntimeError('Another experiment-3 process owns this output. Do not launch a second copy.') from exc
        return self
    def __exit__(self,*args):
        if os.name=='nt':
            import msvcrt
            self.f.seek(0);msvcrt.locking(self.f.fileno(),msvcrt.LK_UNLCK,1)
        else:
            import fcntl
            fcntl.flock(self.f.fileno(),fcntl.LOCK_UN)
        self.f.close()
class Log:
    def __init__(self,root):
        self.path=root/'logs'/(datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S')+f'_{os.getpid()}.log')
        self.path.parent.mkdir(parents=True,exist_ok=True);self.f=self.path.open('a',encoding='utf-8',buffering=1)
    def __call__(self,s):
        line=f'{now()} {s}';print(line,flush=True);self.f.write(line+'\n')

def scores(y,p,denom):
    import numpy as np
    y=np.asarray(y,float);p=np.asarray(p,float);need(y.shape==p.shape and np.isfinite(y).all() and np.isfinite(p).all(),'Invalid prediction array')
    e=y-p;sst=float(((y-y.mean())**2).sum());mae=float(np.abs(e).mean())
    return dict(R2=1-float((e**2).sum())/sst if sst>0 and len(y)>1 else None,RMSE=float(np.sqrt((e**2).mean())),MAE=mae,nMAE=mae/denom if denom>0 else None,n=len(y))
def env():
    return {'python':platform.python_version(),'platform':platform.platform(),'packages':{k:importlib.metadata.version(k) for k in ('numpy','pandas','scikit-learn','xgboost','torch','scipy','tabpfn')}}
def folder(root,t,model,k):return root/'runs'/t['site']/t['slug']/model/f'top{k}'
def baseline_folder(root,t,model):return root/'experiment_1_baseline'/'runs'/t['site']/t['slug']/model
def seal(p,fingerprint,names):write(p/'done.json',{'status':'complete','fingerprint':fingerprint,'completed_at_utc':now(),'files':{n:sha(p/n) for n in names}})
def sealed(p,fingerprint):
    if not (p/'done.json').exists():return False
    d=read(p/'done.json');need(d['fingerprint']==fingerprint,f'Changed protocol: {p}')
    required={'metrics.json','predictions.csv.gz','condition_inputs.json','masked_inputs.npz'}
    need(d.get('status')=='complete' and required<=set(d['files']),f'Incomplete result seal: {p}')
    for n,h in d['files'].items():need(Path(n).name==n and (p/n).is_file() and sha(p/n)==h,f'Changed result artifact: {p/n}; no files were deleted')
    return True

def masked(x,ranking,k):
    cols=[f for f in ranking[:k] if f in x.columns];z=x.copy()
    cells=int(z[cols].notna().sum().sum()) if cols else 0
    z.loc[:,cols]=float('nan')
    prev=[f for f in ranking[:max(0,k-1)] if f in x.columns]
    previous=int(x[prev].notna().sum().sum()) if prev else 0
    return z,dict(requested_species=ranking[:k],available_species=cols,unavailable_species=[f for f in ranking[:k] if f not in x.columns],n_requested=k,n_available=len(cols),new_nan_cells_cumulative=cells,new_nan_cells_this_step=cells-previous,actually_perturbed=cells>0,no_additional_perturbation_this_step=(cells-previous)==0)

def relocated_state(source,checkpoint,cache):
    """Only relocate JSON checkpoint path; both fitted joblib payloads stay identical."""
    with zipfile.ZipFile(source) as z:
        params=json.loads(z.read('init_params.json'))
        if params['model_path']==str(checkpoint):return source,{'relocated':False}
        key=digest({'source':sha(source),'checkpoint_path':str(checkpoint)})
        target=cache/(key+'.tabpfn_fit');cache.mkdir(parents=True,exist_ok=True)
        if not target.exists():
            tmp=target.with_suffix('.tmp');params['model_path']=str(checkpoint)
            with zipfile.ZipFile(tmp,'w',zipfile.ZIP_DEFLATED) as out:
                for n in z.namelist():out.writestr(n,json.dumps(params).encode() if n=='init_params.json' else z.read(n))
            tmp.replace(target)
        with zipfile.ZipFile(target) as q:
            for n in ('fitted_attrs.joblib','executor_state.joblib'):need(q.read(n)==z.read(n),'Fit-state relocation altered fitted payload')
            need(json.loads(q.read('init_params.json'))==params,'Invalid relocated parameters')
    return target,{'relocated':True,'original_fit_state_sha256':sha(source),'relocated_fit_state_sha256':sha(target),'only_change':'init_params.json model_path; fitted payloads byte-identical'}

def restore(model,path,checkpoint,root):
    if model=='xgboost':
        from xgboost import XGBRegressor
        obj=XGBRegressor();obj.load_model(path/'model.ubj');obj.set_params(n_jobs=2,device='cpu')
        return obj,{'saved_model_sha256':sha(path/'model.ubj')}
    import torch
    from tabpfn import TabPFNRegressor
    random.seed(42)
    import numpy as np
    np.random.seed(42);torch.manual_seed(42);torch.cuda.manual_seed_all(42)
    torch.set_num_threads(2);torch.backends.cudnn.benchmark=False;torch.backends.cudnn.deterministic=True;torch.set_float32_matmul_precision('highest')
    state,meta=relocated_state(path/'model.tabpfn_fit',checkpoint,root/'restored_fit_cache')
    return TabPFNRegressor.load_from_fit_state(state,device='cuda'),meta

def check_baseline_prediction(obj,x,old,m):
    import numpy as np
    pred=np.asarray(obj.predict(x),float).reshape(-1);denom=float(m['normalization_denominator'])
    delta=float(np.abs(pred-old.Predicted.to_numpy(float)).max());scale=max(1.,denom)
    score=scores(old.Observed,pred,denom)
    decision={'max_absolute_prediction_difference':delta,'max_prediction_difference_over_historical_sd':delta/scale,'tolerance_absolute_plus_sd_scaled':1e-7+1e-6*scale,'metric_tolerance_rtol':1e-6,'metric_tolerance_atol':1e-7}
    need(delta<=1e-7+1e-6*scale,'Restored baseline predictions differ from experiment 1: '+json.dumps(decision)+'. Stop; restore original GPU/environment. Do not refit or relax tolerance silently.')
    for metric in METRICS:need(np.isclose(score[metric],m['test'][metric],rtol=1e-6,atol=1e-7),f'Restored baseline {metric} differs from experiment 1')
    decision['passed']=True;return pred,score,decision

def precheck(args):
    import pandas as pd
    base=args.base_dir.resolve();parent=args.baseline.resolve() if args.baseline else base/'results'
    manifest=read(HERE/'paper_top5_masking_manifest.json');p=read(parent/'protocol.json')
    need(p['run_fingerprint']==manifest['parent_run_fingerprint'],'Wrong parent results; expected the completed 2026-10-31 experiment')
    need(digest(p['identity'])==p['run_fingerprint'],'Parent protocol fingerprint invalid')
    datafile=base/'data'/'chemistry_and_pmf_labels.csv';checkpoint=base/'models'/'tabpfn-v3-regressor-v3_default.ckpt'
    need(datafile.is_file(),'Original input data missing: '+str(datafile));need(checkpoint.is_file(),'Original weights missing: '+str(checkpoint))
    need(sha(datafile)==p['identity']['manifest']['files']['data/chemistry_and_pmf_labels.csv'],'Input data hash differs')
    need(sha(checkpoint)==p['config']['checkpoint_sha256'],'Checkpoint hash differs')
    for rel in ('config.json','data/tasks_69.json'):
        need(sha(base/rel)==p['identity']['manifest']['files'][rel],'Original task/config input changed: '+rel)
    need(read(base/'data/tasks_69.json')==p['tasks'],'Parent tasks differ from the original locked whitelist')
    for rel,h in p['identity']['manifest']['files'].items():
        if rel.startswith('vendor/tabpfn/') and rel.endswith(('.py','.pt')):need((base/rel).is_file() and sha(base/rel)==h,'Original TabPFN source/embedding differs: '+rel)
    data=pd.read_csv(datafile).set_index('Data Row Index',drop=False);need(data.index.is_unique,'Duplicate sample IDs')
    tasks=p['tasks'];need(len(tasks)==69 and len({t['site'] for t in tasks})==12,'Wrong task universe')
    need(set(t['target'] for t in tasks)==set(manifest['ranking_by_source']),'Source labels do not map to paper')
    issues=[]
    for t in tasks:
        need(pd.to_datetime(data.loc[t['train_ids'],'Date'],format='mixed').max()<pd.to_datetime(data.loc[t['test_ids'],'Date'],format='mixed').min(),'Chronological boundary invalid')
        for model in MODELS:
            b=baseline_folder(parent,t,model);done=read(b/'done.json');need(done['run_fingerprint']==p['run_fingerprint'],'Baseline seal fingerprint differs')
            files=['metrics.json','condition_inputs.json','predictions.csv.gz','model.ubj' if model=='xgboost' else 'model.tabpfn_fit']
            for n in files:need((b/n).is_file() and sha(b/n)==done['files'][n],f'Baseline file missing/changed: {b/n}')
            m=read(b/'metrics.json');a=read(b/'condition_inputs.json')
            need(m['features']==a['features']==t['features'],'Model feature order differs')
            need(a['train_ids']==t['train_ids'] and a['test_ids']==t['test_ids'],'Baseline IDs differ')
    current=env();original=p['identity']['environment']
    for package,version in original['packages'].items():
        if current['packages'].get(package)!=version:issues.append(f"{package}: current {current['packages'].get(package)}; original {version}")
    need(current['python'].split('.')[:2]==original['python'].split('.')[:2],'Use original Python 3.11 environment')
    import torch
    need(torch.cuda.is_available(),'CUDA unavailable. Reuse the original GPU environment; CPU fallback is disabled.')
    current.update(gpu=torch.cuda.get_device_name(0),torch_cuda=torch.version.cuda)
    if current['gpu']!=original['gpu']:issues.append(f"GPU: {current['gpu']}; original {original['gpu']}")
    need(not issues,'Environment differs; use original .venv and RTX3090: '+'; '.join(issues))
    if args.smoke:
        selected={('GRE-fr_UB','Road traffic'),('BAI_UI','Industrial'),('BCN_UB','Secondary sulfate'),('FLO_SUB','Sea-salt')}
        tasks=[t for t in tasks if (t['site'],t['target']) in selected];need(len(tasks)==4,'Smoke task list invalid')
    identity={'parent_fingerprint':p['run_fingerprint'],'masking_manifest':manifest,'program_sha256':sha(Path(__file__)),'environment':current,'scope':'smoke' if args.smoke else 'full','task_ids':[t['task_id'] for t in tasks]}
    return base,parent,manifest,p,data,tasks,checkpoint,identity

def verify(root,parent,manifest,data,tasks,fingerprint):
    import numpy as np,pandas as pd
    report={'checked_at_utc':now(),'scope':'full' if len(tasks)==69 else 'smoke','all_complete':False,'full_protocol_complete':False,'expected_conditions':len(tasks)*12,'checked_conditions':0,'missing':[],'errors':[],'baseline_reproduction_checks':0}
    for t in tasks:
        for model in MODELS:
            b=baseline_folder(parent,t,model);bm=read(b/'metrics.json');zero=None;baseline_pred=None
            for k in range(6):
                p=folder(root,t,model,k)
                if not (p/'done.json').exists():report['missing'].append(str(p));continue
                try:
                    need(sealed(p,fingerprint),'Incomplete seal');m=read(p/'metrics.json');a=read(p/'condition_inputs.json')
                    for key,value in {'site':t['site'],'target':t['target'],'task_id':t['task_id'],'model':model,'top_k':k}.items():
                        need(a[key]==value and m[key]==value,'Condition identity differs: '+key)
                    need(a['train_ids']==t['train_ids'] and a['test_ids']==t['test_ids'] and a['features']==bm['features'],'Changed IDs/features')
                    x=data.loc[t['test_ids'],bm['features']].astype(float);z,info=masked(x,manifest['ranking_by_source'][t['target']],k)
                    for name,value in info.items():need(a[name]==value,'Masking metadata mismatch: '+name)
                    with np.load(p/'masked_inputs.npz',allow_pickle=False) as cached:
                        need(np.array_equal(cached['values'],z.to_numpy(),equal_nan=True),'Masked input matrix differs')
                        need(cached['features'].tolist()==bm['features'],'Masked input feature order differs')
                        need(cached['test_ids'].tolist()==t['test_ids'],'Masked input sample order differs')
                    pred=pd.read_csv(p/'predictions.csv.gz',float_precision='round_trip');need(pred['Data Row Index'].tolist()==t['test_ids'],'Prediction IDs differ')
                    need(pred.Split.eq('test').all() and pred.Site.eq(t['site']).all() and pred.Source.eq(t['target']).all(),'Prediction metadata differs')
                    need(np.array_equal(pred.Observed.to_numpy(),data.loc[t['test_ids'],t['target']].to_numpy()),'Reference labels changed')
                    np.testing.assert_allclose(pred.Residual,pred.Observed-pred.Predicted,rtol=1e-10,atol=1e-8)
                    need(pd.to_datetime(pred.Date,format='mixed').tolist()==pd.to_datetime(data.loc[t['test_ids'],'Date'],format='mixed').tolist(),'Prediction dates differ')
                    y=pred.Observed.to_numpy();yp=pred.Predicted.to_numpy();den=float(bm['normalization_denominator']);e=y-yp
                    need(np.isfinite(yp).all(),'Nonfinite prediction')
                    direct={'R2':float(1-(e*e).sum()/((y-y.mean())**2).sum()),'RMSE':float(np.sqrt(np.mean(e*e))),'MAE':float(np.mean(np.abs(e))),'nMAE':float(np.mean(np.abs(e))/den)}
                    for metric,value in direct.items():need(np.isclose(m['test'][metric],value,rtol=1e-10,atol=1e-8),'Recomputed metric differs: '+metric)
                    if k==0:
                        zero=m['test'];baseline_pred=yp
                        r=read(p.parent/'baseline_reproduction.json');need(r['passed'] and r['original_model_sha256']==sha(b/('model.ubj' if model=='xgboost' else 'model.tabpfn_fit')),'Baseline restoration check missing/changed')
                        old=pd.read_csv(b/'predictions.csv.gz',float_precision='round_trip');old=old[old.Split.eq('test')]
                        need(np.max(np.abs(yp-old.Predicted.to_numpy()))<=1e-7+1e-6*max(1.,den),'Top0 no longer reproduces original baseline')
                        report['baseline_reproduction_checks']+=1
                    need(zero is not None,'Top0 missing')
                    for metric,value in direct.items():need(np.isclose(m['delta_from_reproduced_baseline'][metric],value-zero[metric],rtol=1e-9,atol=1e-8),'Baseline difference mismatch')
                    if not info['actually_perturbed']:need(np.array_equal(yp,baseline_pred),'No-perturbation condition changed predictions')
                    need(m['train']==bm['train'],'Frozen-model training metrics changed')
                    need(m['original_baseline_test']==bm['test'] and m['new_model_fits']==0,'Frozen baseline metadata changed')
                    need(m['normalization_denominator']==den,'nMAE denominator changed')
                    report['checked_conditions']+=1
                except Exception as exc:report['errors'].append({'folder':str(p),'error':str(exc)})
            # Both models must have precisely the same chemical intervention.
        for k in range(6):
            aa=[folder(root,t,model,k)/'condition_inputs.json' for model in MODELS]
            if all(a.exists() for a in aa):
                a,b=map(read,aa)
                if any(a[key]!=b[key] for key in ('requested_species','available_species','unavailable_species','new_nan_cells_cumulative','test_ids','features')):report['errors'].append({'task':t['task_id'],'k':k,'error':'Models received different chemical conditions'})
    report['all_complete']=not report['errors'] and not report['missing'] and report['checked_conditions']==report['expected_conditions']
    report['full_protocol_complete']=report['all_complete'] and len(tasks)==69 and report['baseline_reproduction_checks']==138
    write(root/'independent_verification.json',report);return report

def summarize(root,tasks):
    import numpy as np,pandas as pd
    rows=[]
    for t in tasks:
        for model in MODELS:
            for k in range(6):
                p=folder(root,t,model,k)
                if not (p/'done.json').exists():continue
                m=read(p/'metrics.json');a=read(p/'condition_inputs.json')
                row={key:m[key] for key in ('site','target','task_id','model','top_k','n_train','n_test','normalization_denominator')}
                row.update({key:a[key] for key in ('n_available','new_nan_cells_cumulative','new_nan_cells_this_step','actually_perturbed')})
                row['requested_species']=' | '.join(a['requested_species']);row['unavailable_species']=' | '.join(a['unavailable_species'])
                for metric in METRICS:
                    row['test_'+metric]=m['test'][metric];row['baseline_'+metric]=m['reproduced_baseline_test'][metric];row['delta_'+metric]=m['delta_from_reproduced_baseline'][metric];row['train_'+metric]=m['train'][metric]
                rows.append(row)
    raw=pd.DataFrame(rows);csv(root/'summary'/'raw_metrics.csv',raw)
    keys=['site','target','top_k'];a=raw[raw.model.eq('tabpfn')];b=raw[raw.model.eq('xgboost')]
    pairs=a.merge(b,on=keys,suffixes=('_tabpfn','_xgboost'),validate='one_to_one')
    for metric in METRICS:
        pairs['test_difference_'+metric]=pairs['test_'+metric+'_tabpfn']-pairs['test_'+metric+'_xgboost']
        pairs['degradation_difference_'+metric]=pairs['delta_'+metric+'_tabpfn']-pairs['delta_'+metric+'_xgboost']
    csv(root/'summary'/'paired_task_results.csv',pairs)
    source_rows=[];site_rows=[];overall_rows=[];pair_rows=[]
    for population in ('all_tasks','actually_perturbed_tasks'):
        selected=raw if population=='all_tasks' else raw[raw.actually_perturbed]
        for (target,model,k),g in selected.groupby(['target','model','top_k']):
            rr={'population':population,'target':target,'model':model,'top_k':k,'n_sites':g.site.nunique(),'n_tasks':len(g),'n_actually_perturbed':int(g.actually_perturbed.sum())}
            for prefix in ('test_','delta_'):
                for metric in METRICS:rr[prefix+metric+'_mean']=g[prefix+metric].mean();rr[prefix+metric+'_median']=g[prefix+metric].median()
            source_rows.append(rr)
        for (site,model,k),g in selected.groupby(['site','model','top_k']):
            rr={'population':population,'site':site,'model':model,'top_k':k,'n_tasks':len(g)}
            for prefix in ('test_','delta_'):
                for metric in METRICS:rr[prefix+metric]=g[prefix+metric].mean()
            site_rows.append(rr)
        macro=pd.DataFrame([r for r in site_rows if r['population']==population])
        if macro.empty:continue
        for (model,k),g in macro.groupby(['model','top_k']):
            idx=np.random.default_rng(42).integers(0,len(g),size=(5000,len(g)))
            for prefix in ('test_','delta_'):
                for metric in METRICS:
                    values=g[prefix+metric].to_numpy();lo,hi=np.quantile(values[idx].mean(axis=1),[.025,.975])
                    overall_rows.append({'population':population,'model':model,'top_k':k,'metric':prefix+metric,'site_equal_mean':values.mean(),'site_macro_median':np.median(values),'mean_ci025':lo,'mean_ci975':hi,'n_sites':len(g),'bootstrap_repetitions':5000,'bootstrap_unit':'site'})
        mp=macro[macro.model.eq('tabpfn')].merge(macro[macro.model.eq('xgboost')],on=['population','site','top_k'],suffixes=('_tabpfn','_xgboost'))
        for k,g in mp.groupby('top_k'):
            idx=np.random.default_rng(42).integers(0,len(g),size=(5000,len(g)))
            for prefix in ('test_','delta_'):
                for metric in METRICS:
                    v=(g[prefix+metric+'_tabpfn']-g[prefix+metric+'_xgboost']).to_numpy();lo,hi=np.quantile(v[idx].mean(axis=1),[.025,.975])
                    pair_rows.append({'population':population,'top_k':k,'metric':prefix+metric,'mean_difference_tabpfn_minus_xgboost':v.mean(),'ci025':lo,'ci975':hi,'n_sites_paired':len(g),'bootstrap_unit':'site','bootstrap_repetitions':5000})
    csv(root/'summary'/'source_summary.csv',pd.DataFrame(source_rows));csv(root/'summary'/'site_macro_summary.csv',pd.DataFrame(site_rows));csv(root/'summary'/'overall_summary.csv',pd.DataFrame(overall_rows));csv(root/'summary'/'paired_overall_summary.csv',pd.DataFrame(pair_rows))
    csv(root/'summary'/'masking_coverage.csv',raw[raw.model.eq('tabpfn')][['site','target','top_k','n_available','new_nan_cells_cumulative','new_nan_cells_this_step','actually_perturbed','requested_species','unavailable_species']])
    write(root/'analysis_summary.json',{'generated_at_utc':now(),'records_available':len(raw),'expected_in_scope':len(tasks)*12,'primary_population':'all_tasks; unchanged/no-mask tasks retained with coverage disclosed','sensitivity_population':'actually_perturbed_tasks; source/site composition can differ by k','mean':'mean available sources within site, then equal mean over sites','medians':'site_macro_median overall; task median within each source','paired_degradation':'delta_R2_TabPFN - delta_R2_XGBoost >0 means smaller R2 loss; delta_error_TabPFN - delta_error_XGBoost <0 means smaller error increase','ranking':'fixed published Fig.4; no current SHAP computation','scope':'retrospective full-period PMF labels; same later chemistry except masked cells','no_new_model_training':True,'not_independent_external_ranking_validation':True})

def main(argv=None):
    ap=argparse.ArgumentParser(description=__doc__);ap.add_argument('--base-dir',type=Path,default=HERE.parent/'pm10_temporal_server');ap.add_argument('--baseline',type=Path);ap.add_argument('--output',type=Path);ap.add_argument('--check',action='store_true');ap.add_argument('--smoke',action='store_true');ap.add_argument('--verify-only',action='store_true');args=ap.parse_args(argv)
    need((args.base_dir/'vendor/tabpfn/src').is_dir(),'Original program directory not found. Supply --base-dir /hy-tmp/pm10_temporal_server')
    sys.path.insert(0,str(args.base_dir.resolve()/'vendor/tabpfn/src'))
    base,parent,manifest,protocol,data,tasks,checkpoint,identity=precheck(args)
    result=args.output.resolve() if args.output else base/'results_experiment_3_paper_top5'
    if args.smoke:result=result/'smoke_test'
    fingerprint=digest(identity);expected=len(tasks)*12
    if args.check:
        print(json.dumps({'validation':'passed','site_count':len({t['site'] for t in tasks}),'task_count':len(tasks),'model_restoration_files':len(tasks)*2,'expected_top0_reproductions':len(tasks)*2,'expected_top1_to5_conditions':len(tasks)*10,'expected_total_records':expected,'no_refitting':True,'baseline':str(parent),'output':str(result),'next':'bash start.sh --smoke'},indent=2));return 0
    with Lock(result/'runner.lock'):
        log=Log(result);start=time.perf_counter()
        if (result/'protocol.json').exists():need(read(result/'protocol.json')['fingerprint']==fingerprint,'Output identity changed; keep original environment/input or select a new output directory')
        write(result/'protocol.json',{'fingerprint':fingerprint,'identity':identity,'created_or_resumed_at_utc':now(),'baseline_root':str(parent),'base_program':str(base),'expected_conditions':expected,'tasks':tasks,'tolerance':{'prediction_absolute':1e-7,'prediction_historical_sd_scaled':1e-6,'metric_rtol':1e-6,'metric_atol':1e-7}})
        write(result/'environment.json',identity['environment']);write(result/'active_process.json',{'pid':os.getpid(),'started_at_utc':now(),'log':str(log.path),'command':sys.argv})
        def interrupted(signum,frame):raise KeyboardInterrupt('Termination requested')
        if hasattr(signal,'SIGTERM'):signal.signal(signal.SIGTERM,interrupted)
        def progress(status,**extra):write(result/'progress.json',{'status':status,'updated_at_utc':now(),'expected_records':expected,'scope':identity['scope'],**extra})
        try:
            if args.verify_only:
                report=verify(result,parent,manifest,data,tasks,fingerprint);print(json.dumps(report,indent=2));return 0 if report['all_complete'] else 1
            import numpy as np,pandas as pd
            completed=0;new=0;skipped=0
            for t in tasks:
                for model in MODELS:
                    dirs=[folder(result,t,model,k) for k in range(6)]
                    if all(sealed(d,fingerprint) for d in dirs):completed+=6;skipped+=6;continue
                    b=baseline_folder(parent,t,model);m=read(b/'metrics.json');a=read(b/'condition_inputs.json');x=data.loc[t['test_ids'],m['features']].astype(float)
                    old=pd.read_csv(b/'predictions.csv.gz',float_precision='round_trip');old=old[old.Split.eq('test')].reset_index(drop=True)
                    need(old['Data Row Index'].tolist()==t['test_ids'],'Saved baseline test IDs differ')
                    need(np.array_equal(old.Observed.to_numpy(),data.loc[t['test_ids'],t['target']].to_numpy()),'Baseline observed labels differ')
                    log(f"RESTORE {t['site']} | {t['target']} | {model}");progress('running',records_completed=completed,current={'site':t['site'],'source':t['target'],'model':model,'step':'restore_and_reproduce'})
                    obj,restore_meta=restore(model,b,checkpoint,result)
                    try:p0,s0,decision=check_baseline_prediction(obj,x,old,m)
                    except Exception as exc:
                        write(dirs[0].parent/'baseline_reproduction_failed.json',{'at_utc':now(),'error':str(exc),'task_id':t['task_id'],'model':model});raise
                    if sealed(dirs[0],fingerprint):
                        cached0=pd.read_csv(dirs[0]/'predictions.csv.gz',float_precision='round_trip')
                        need(np.max(np.abs(cached0.Predicted.to_numpy()-p0))<=1e-7+1e-6*max(1.,m['normalization_denominator']),'Cached Top0 differs from restored baseline')
                        p0=cached0.Predicted.to_numpy();s0=read(dirs[0]/'metrics.json')['test'];decision['cached_top0_reused']=True
                    write(dirs[0].parent/'baseline_reproduction.json',{**decision,'original_model_sha256':sha(b/('model.ubj' if model=='xgboost' else 'model.tabpfn_fit')),'original_baseline_test':m['test'],'reproduced_baseline_test':s0,'restore_metadata':restore_meta,'checked_at_utc':now()})
                    ranking=manifest['ranking_by_source'][t['target']]
                    previous_cells=0;previous_pred=p0
                    for k,p in enumerate(dirs):
                        z,info=masked(x,ranking,k)
                        if sealed(p,fingerprint):
                            cached=pd.read_csv(p/'predictions.csv.gz',float_precision='round_trip');previous_pred=cached.Predicted.to_numpy();previous_cells=info['new_nan_cells_cumulative'];completed+=1;skipped+=1;continue
                        yp=p0.copy() if not info['actually_perturbed'] else (previous_pred.copy() if info['new_nan_cells_cumulative']==previous_cells else np.asarray(obj.predict(z),float).reshape(-1))
                        result_score=scores(old.Observed,yp,m['normalization_denominator'])
                        p.mkdir(parents=True,exist_ok=True)
                        assignment={'site':t['site'],'target':t['target'],'task_id':t['task_id'],'model':model,'top_k':k,'features':m['features'],'train_ids':a['train_ids'],'test_ids':a['test_ids'],'parent_fingerprint':protocol['run_fingerprint'],'fixed_paper_rank':ranking,**info}
                        write(p/'condition_inputs.json',assignment)
                        temp=p/'masked_inputs.npz.tmp'
                        with temp.open('wb') as handle:np.savez_compressed(handle,values=z.to_numpy(float),features=np.asarray(m['features'],dtype='U'),test_ids=np.asarray(t['test_ids']))
                        temp.replace(p/'masked_inputs.npz')
                        pp=old.copy();pp['Predicted']=yp;pp['Residual']=pp.Observed-yp;csv(p/'predictions.csv.gz',pp)
                        metrics={'site':t['site'],'target':t['target'],'task_id':t['task_id'],'model':model,'top_k':k,'n_train':m['n_train'],'n_test':m['n_test'],'normalization_denominator':m['normalization_denominator'],'normalization_ddof':0,'train':m['train'],'train_metric_note':'Original unchanged historical training metrics; no masked training or refit','test':result_score,'original_baseline_test':m['test'],'reproduced_baseline_test':s0,'delta_from_reproduced_baseline':{key:result_score[key]-s0[key] for key in METRICS},'parent_fingerprint':protocol['run_fingerprint'],'new_model_fits':0,'completed_at_utc':now()}
                        write(p/'metrics.json',metrics);seal(p,fingerprint,['metrics.json','predictions.csv.gz','condition_inputs.json','masked_inputs.npz'])
                        previous_cells=info['new_nan_cells_cumulative'];previous_pred=yp;completed+=1;new+=1
                        log(f"DONE {t['site']} | {t['target']} | {model} | Top{k} | actual_species={info['n_available']} new_cells={info['new_nan_cells_cumulative']} | R2={result_score['R2']:.6g}")
                        progress('running',records_completed=completed,new_records_this_launch=new,resumed_records=skipped)
                    del obj;gc.collect()
                    if model=='tabpfn':
                        import torch
                        torch.cuda.empty_cache()
            progress('auditing',records_completed=completed)
            audit=verify(result,parent,manifest,data,tasks,fingerprint)
            need(audit['all_complete'],'Independent verification failed; see independent_verification.json')
            summarize(result,tasks)
            elapsed=time.perf_counter()-start
            write(result/'runtime_summary.json',{'elapsed_seconds_this_launch':elapsed,'new_condition_records':new,'reused_records':skipped,'no_new_model_fits':True,'smoke_only':args.smoke,'rough_full_elapsed_from_smoke_seconds':elapsed*69/len(tasks) if args.smoke and new==expected else None,'estimate_note':'Four-task smoke extrapolation only; file checks, model loading, and task sizes vary.'})
            status='smoke_complete' if args.smoke else 'complete'
            progress(status,records_completed=completed,new_records_this_launch=new,independent_audit_passed=True,full_protocol_complete=audit['full_protocol_complete'],elapsed_seconds=elapsed)
            log(f'FINISHED {status}; records={completed}/{expected}; new_model_fits=0; output={result}');return 0
        except BaseException as exc:
            progress('interrupted' if isinstance(exc,KeyboardInterrupt) else 'failed',error=str(exc));log(traceback.format_exc());raise

if __name__=='__main__':raise SystemExit(main())
