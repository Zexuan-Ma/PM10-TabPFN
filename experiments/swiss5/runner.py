#!/usr/bin/env python3
from __future__ import annotations
import argparse,copy,importlib.metadata,os,platform,signal,sqlite3,subprocess,sys,time,traceback
from pathlib import Path
for k in ['OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','NUMEXPR_MAX_THREADS']:os.environ.setdefault(k,'2')
os.environ.setdefault('HF_HUB_OFFLINE','1');os.environ.setdefault('TABPFN_DISABLE_TELEMETRY','1');os.environ.setdefault('HF_HUB_DISABLE_TELEMETRY','1')
import numpy as np,pandas as pd
import common as C
from models import Bundle,NEURAL,FINITE
from tuning import tune

def environment():
    import torch
    names=['numpy','pandas','scipy','scikit-learn','torch','xgboost','lightgbm','joblib','tabpfn']
    return {'python':platform.python_version(),'platform':platform.platform(),'packages':{x:importlib.metadata.version(x) for x in names},
      'gpu':torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,'cuda':torch.version.cuda,'cuda_available':torch.cuda.is_available()}

def prepare(args):
    root=args.output.resolve();cfg=C.read(C.HERE/'config.json');source=C.read(C.HERE/'input_manifest.json')
    for rel,h in source['files'].items():C.need(C.sha(C.HERE/rel)==h,'Changed packaged input: '+rel)
    sys.path.insert(0,str(C.HERE/'vendor/tabpfn/src'))
    data=pd.read_csv(C.HERE/'data/chemistry_and_pmf_labels.csv').set_index('Data Row Index',drop=False)
    characteristics=pd.read_csv(C.HERE/'data/site_characteristics.csv')
    C.need(characteristics.Country.eq('Switzerland').all() and set(data.Site)==set(characteristics.Site),'Non-Swiss site or data/metadata mismatch')
    tasks=C.read(C.HERE/cfg['task_file']);assign=C.read(C.HERE/'data/sampling_assignments.json')
    lookup={(a['task_id'],a['nominal_train_percent'],a['sampling_seed']):a['train_ids'] for a in assign}
    C.need(len(tasks)==cfg['cohort']['n_tasks'] and len({t['site'] for t in tasks})==cfg['cohort']['n_sites'],'Wrong task universe')
    for t in tasks:
        tr=t['train_ids'];te=t['test_ids'];C.need(set(tr).isdisjoint(te),'Train/test overlap')
        C.need(pd.to_datetime(data.loc[tr,'Date'],format='mixed').max()<pd.to_datetime(data.loc[te,'Date'],format='mixed').min(),'Temporal leakage')
        C.need(np.isfinite(data.loc[tr+te,t['target']]).all(),'Missing source label; must not zero fill')
        for pct in cfg['fractions'][:-1]:
            for seed in cfg['seeds']:
                chosen=lookup[(t['task_id'],pct,seed)];C.need(set(chosen)<=set(tr) and len(chosen)==int(np.ceil(len(tr)*pct/100)),'Changed original sample assignments')
    env=environment();C.need(env['cuda_available'],'CUDA unavailable; no CPU fallback for GPU models')
    if not args.local_qa:
        C.need(env['gpu']=='NVIDIA GeForce RTX 4090','This package is locked to the requested RTX4090; do not silently mix RTX3090 reference results')
        for package,version in cfg['locked_versions'].items():C.need(env['packages'][package]==version,'Package version mismatch: '+package+'; run setup_env.sh')
        C.need(env['python'].split('.')[:2]==['3','11'],'Python3.11 required')
    if args.quick_smoke:
        root=root/('local_QA' if args.local_qa else 'quick_smoke')
        allowed={tuple(v) for v in cfg['quick_tasks']};tasks=[t for t in tasks if (t['site'],t['target']) in allowed]
        cfg=copy.deepcopy(cfg);cfg['seeds']=[42,43];cfg['fractions']=[10,100];cfg['candidate_limit']=2;cfg['neural_max_epochs']=4;cfg['neural_patience']=2
    else:C.need(not args.local_qa,'--local-qa is only allowed with --quick-smoke')
    models=args.models.split(',') if args.models else list(C.MODELS);C.need(set(models)<=set(C.MODELS) and len(models)==len(set(models)),'Unknown/duplicate models')
    # Full scientific identity is unchanged between pilot, phases and resume.
    identity={'protocol':cfg['protocol'],'config':cfg,'inputs':source,
      'environment':env,'tasks':tasks,'models':models,'scope':'local_QA' if args.local_qa else 'quick_smoke' if args.quick_smoke else 'scientific_full',
      'previous_results':'not imported; Swiss cohort two models re-evaluated under RTX4090 protocol'}
    fp=C.digest(identity);root.mkdir(parents=True,exist_ok=True)
    if (root/'protocol.json').exists():C.need(C.read(root/'protocol.json')['fingerprint']==fp,'Changed run identity. Use a new output directory; existing results preserved.')
    else:C.write(root/'protocol.json',{'fingerprint':fp,'identity':identity,'created_at_utc':C.now()})
    return root,cfg,data,tasks,lookup,fp,env,models

def dbconnect(root):
    db=sqlite3.connect(root/'jobs.sqlite',timeout=120);db.row_factory=sqlite3.Row;db.execute('PRAGMA busy_timeout=120000');return db
def job_id(stage,t,model,pct=100,sample=None):return C.digest([stage,t['task_id'],model,pct,sample])[:28]
def initialize_jobs(root,cfg,tasks,models,quick):
    with dbconnect(root) as db:
        db.execute('PRAGMA journal_mode=WAL')
        db.execute('CREATE TABLE IF NOT EXISTS jobs (id TEXT PRIMARY KEY,stage TEXT,task TEXT,site TEXT,model TEXT,device TEXT,pct INTEGER,sample_seed INTEGER,priority INTEGER,status TEXT,worker_pid INTEGER,started_utc TEXT,done_utc TEXT,elapsed REAL,error TEXT)')
        for t in tasks:
            for model in models:
                device='gpu' if model in C.GPU_MODELS else 'cpu'
                for stage,priority in [('baseline',0),('control',1)]:
                    db.execute('INSERT OR IGNORE INTO jobs VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)',(job_id(stage,t,model),stage,t['task_id'],t['site'],model,device,100,None,priority,'pending',None,None,None,None,None))
                for pct in cfg['fractions'][:-1]:
                    for seed in ([42] if quick else cfg['seeds']):
                        db.execute('INSERT OR IGNORE INTO jobs VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)',(job_id('budget',t,model,pct,seed),'budget',t['task_id'],t['site'],model,device,pct,seed,2,'pending',None,None,None,None,None))

def filter_sql(args):
    conditions=[];params=[]
    if args.phase=='baseline':conditions.append('stage="baseline"')
    elif args.phase in ('budget','control'):conditions.append('stage IN ("baseline",?)');params.append(args.phase)
    if args.pilot:
        conditions+=['site IN (?,?)','(stage="baseline" OR (stage="budget" AND pct=10 AND sample_seed=42))'];params+=C.read(C.HERE/'config.json')['pilot_sites']
    return (' AND '+' AND '.join(conditions) if conditions else ''),params
def claim(root,args,device):
    extra,params=filter_sql(args)
    db=dbconnect(root)
    try:
        db.execute('BEGIN IMMEDIATE')
        row=db.execute('SELECT * FROM jobs AS current WHERE status="pending" AND model IN ("tabpfn","xgboost") AND device=?'+extra+' AND (stage="baseline" OR EXISTS (SELECT 1 FROM jobs AS parent WHERE parent.stage="baseline" AND parent.task=current.task AND parent.model=current.model AND parent.status="done")) ORDER BY priority,site,task,model,pct,sample_seed LIMIT 1',[device]+params).fetchone()
        if row:db.execute('UPDATE jobs SET status="running",worker_pid=?,started_utc=?,error=NULL WHERE id=?',(os.getpid(),C.now(),row['id']))
        db.commit();return dict(row) if row else None
    finally:db.close()

def input_arrays(data,t,ids):
    features=[f for f in t['features'] if data.loc[ids,f].notna().any()];C.need(features,'No observed historical features')
    return data.loc[ids,features].astype(float),data.loc[ids,t['target']].to_numpy(float),data.loc[t['test_ids'],features].astype(float),data.loc[t['test_ids'],t['target']].to_numpy(float),features
def checkpoint():return C.HERE/'models/tabpfn-v3-regressor-v3_default.ckpt'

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
    kind=job['model'];stage=job['stage'];mode='common' if stage=='control' else 'primary';pct=job['pct'];sample=job['sample_seed']
    ids=t['train_ids'] if stage!='budget' else lookup[(t['task_id'],pct,sample)]
    if stage=='control' and kind in FINITE:
        # Primary finite models already use exactly this representation; no duplicate fits.
        for seed in ([42] if quick else cfg['seeds']):
            source=C.record_path(root,'primary','baseline',t,kind,seed);out=C.record_path(root,'common','baseline',t,kind,seed)
            if C.completed(out,fp):continue
            C.need(C.completed(source,fp),'Shared-input source baseline not complete')
            original=C.read(source/'metrics.json');out.mkdir(parents=True,exist_ok=True)
            assignment=C.read(source/'condition_inputs.json');assignment['mode']='common';C.write(out/'condition_inputs.json',assignment)
            frame=pd.read_csv(source/'predictions.csv.gz',float_precision='round_trip');frame['Mode']='common';C.csv(out/'predictions.csv.gz',frame)
            reference={'directory':str(source.relative_to(root)),'done_sha256':C.sha(source/'done.json'),'reason':'Identical finite preprocessing, data, hyperparameters and model seed; shared result, not a new fit'}
            C.write(out/'model_reference.json',reference)
            meta={**original,'mode':'common','new_model_fits':0,'same_preprocessing_reference':True,'elapsed_seconds':0.,'completed_at_utc':C.now()};C.write(out/'metrics.json',meta)
            C.seal(out,fp,['condition_inputs.json','predictions.csv.gz','metrics.json','model_reference.json'])
        return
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

def worker(args,ctx):
    root,cfg,data,tasks,lookup,fp,env,models=ctx;taskmap={t['task_id']:t for t in tasks};log=C.Log(root)
    device='gpu' if args.worker.startswith('gpu') else 'cpu';count=0
    with C.Lock(root/'worker_locks'/f'{args.worker}.lock'):
        while True:
            job=claim(root,args,device)
            if not job:break
            tic=time.perf_counter();log('START '+str({k:job[k] for k in ['id','stage','site','model','pct','sample_seed']}))
            try:
                execute_job(root,cfg,data,taskmap[job['task']],lookup,job,fp,log,args.quick_smoke)
                with dbconnect(root) as db:db.execute('UPDATE jobs SET status="done",done_utc=?,elapsed=?,error=NULL WHERE id=?',(C.now(),time.perf_counter()-tic,job['id']))
                count+=1
            except BaseException as exc:
                with dbconnect(root) as db:db.execute('UPDATE jobs SET status="failed",elapsed=?,error=? WHERE id=?',(time.perf_counter()-tic,str(exc),job['id']))
                log(traceback.format_exc());raise
    log('WORKER FINISHED '+str({'worker':args.worker,'jobs_completed_this_launch':count}))

def plan_counts(cfg,tasks,models,quick=False):
    n=len(tasks)*len(models);s=len(cfg['seeds']);b=len(cfg['fractions'])-1
    return {'baseline':n*s,'mask':n*s*5,'budget_partial':n*b*(1 if quick else s),'budget_full_references':n,'common':n*(1 if quick else s)}

def main(argv=None):
    p=argparse.ArgumentParser(description='TabPFN and XGBoost PM10 models, shared chronological samples, all3 experiments, RTX4090')
    p.add_argument('--output',type=Path,default=C.HERE/'results_swiss_two_models_v2');p.add_argument('--phase',choices=['all','baseline','budget','control'],default='all')
    p.add_argument('--models');p.add_argument('--cpu-workers',type=int,default=int(os.environ.get('CPU_WORKERS',str(__import__('hardware').recommended_cpu_workers()))));p.add_argument('--gpu-workers',type=int,default=int(os.environ.get('GPU_WORKERS','1')))
    p.add_argument('--quick-smoke',action='store_true');p.add_argument('--local-qa',action='store_true');p.add_argument('--pilot',action='store_true');p.add_argument('--check',action='store_true');p.add_argument('--verify-only',action='store_true')
    p.add_argument('--worker',help=argparse.SUPPRESS)
    args=p.parse_args(argv);C.need(args.cpu_workers>=1 and args.gpu_workers>=1,'Worker counts must be positive')
    ctx=prepare(args);root,cfg,data,tasks,lookup,fp,env,models=ctx
    if args.check:
        print(__import__('json').dumps({'validation':'passed','identity':fp,'scope':C.read(root/'protocol.json')['identity']['scope'],'models':models,'counts':plan_counts(cfg,tasks,models,args.quick_smoke),'environment':env},indent=2));return 0
    if args.worker:worker(args,ctx);return 0
    initialize_jobs(root,cfg,tasks,models,args.quick_smoke)
    with dbconnect(root) as db:
        unexpected=db.execute('SELECT DISTINCT model FROM jobs WHERE model NOT IN ("tabpfn","xgboost")').fetchall()
    C.need(not unexpected,"Unexpected other-model jobs found; use a new output directory. No other models were started.")
    from audit import audit
    from summarize import summarize
    with C.Lock(root/'controller.lock'):
        # Refuse recovery while orphan workers are still running.
        for workerlock in (root/'worker_locks').glob('*.lock') if (root/'worker_locks').exists() else []:
            with C.Lock(workerlock):pass
        with dbconnect(root) as db:db.execute('UPDATE jobs SET status="pending",worker_pid=NULL,error=NULL WHERE status IN ("running","failed")')
        if args.verify_only:
            result=audit(root,cfg,data,tasks,lookup,fp,models,args.quick_smoke);print(__import__('json').dumps(result,indent=2));return 0 if result['full_protocol_complete'] or args.quick_smoke and result['all_records_complete'] else 1
        children=[];log=C.Log(root);started=time.perf_counter()
        C.write(root/'active_process.json',{'pid':os.getpid(),'executable':sys.executable,'started_at_utc':C.now(),'command':sys.argv,'cpu_workers':args.cpu_workers,'gpu_workers':args.gpu_workers,'hardware':__import__('hardware').resources()})
        def state(status,**extra):C.write(root/'progress.json',{'status':status,'updated_at_utc':C.now(),'phase':args.phase,'pilot':args.pilot,'quick_smoke':args.quick_smoke,'counts_expected_full':plan_counts(cfg,tasks,models,args.quick_smoke),**extra})
        def stop(signum,frame):raise KeyboardInterrupt('Stop requested; completed records and tuning candidate checkpoints retained')
        signal.signal(signal.SIGINT,stop);signal.signal(signal.SIGTERM,stop)
        try:
            state('running')
            for name in [f'cpu{i}' for i in range(args.cpu_workers)]+[f'gpu{i}' for i in range(args.gpu_workers)]:
                command=[sys.executable,'-u',str(Path(__file__).resolve()),'--output',str(args.output.resolve()),'--phase',args.phase,'--worker',name]
                for flag,yes in [('--quick-smoke',args.quick_smoke),('--local-qa',args.local_qa),('--pilot',args.pilot)]:
                    if yes:command.append(flag)
                if args.models:command+=['--models',args.models]
                child=subprocess.Popen(command,cwd=C.HERE);children.append((name,child))
            C.write(root/'workers.json',{'at_utc':C.now(),'workers':[{'name':n,'pid':c.pid} for n,c in children]})
            while any(c.poll() is None for _,c in children):
                if any(c.poll() not in (None,0) for _,c in children):raise RuntimeError('A worker failed; inspect logs and jobs.sqlite; no statistical budget was reduced')
                time.sleep(2)
            C.need(all(c.returncode==0 for _,c in children),'Worker failed')
            state('auditing');result=audit(root,cfg,data,tasks,lookup,fp,models,args.quick_smoke)
            state('summarizing');summarize(root,cfg,tasks,models,args.quick_smoke)
            complete=result['full_protocol_complete'] or args.quick_smoke and result['all_records_complete']
            if not args.pilot and args.phase=='all':C.need(complete,'Independent audit found incomplete/invalid results')
            state('quick_smoke_complete' if args.quick_smoke and complete else 'complete' if result['full_protocol_complete'] else 'pilot_complete' if args.pilot else 'phase_complete',audit=result)
            C.write(root/'runtime_summary.json',{'elapsed_seconds_this_launch':time.perf_counter()-started,'full_protocol_complete':result['full_protocol_complete'],'pilot':args.pilot,'quick_smoke':args.quick_smoke})
            log('DONE '+str({'elapsed_seconds':time.perf_counter()-started,'full_protocol_complete':result['full_protocol_complete']}));return 0
        except BaseException as exc:
            for _,child in children:
                if child.poll() is None:child.terminate()
            for _,child in children:
                try:child.wait(timeout=30)
                except subprocess.TimeoutExpired:child.kill();child.wait()
            state('interrupted' if isinstance(exc,KeyboardInterrupt) else 'failed',error=str(exc));log(traceback.format_exc());raise

if __name__=='__main__':
    if hasattr(sys.stdout,'reconfigure'):sys.stdout.reconfigure(encoding='utf-8')
    raise SystemExit(main())
