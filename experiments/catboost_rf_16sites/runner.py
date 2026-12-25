#!/usr/bin/env python3
from __future__ import annotations
import argparse,copy,importlib.metadata,json,os,platform,signal,sqlite3,subprocess,sys,time,traceback
from pathlib import Path
for var in ['OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','NUMEXPR_MAX_THREADS']:
    os.environ.setdefault(var,'2')
import numpy as np,pandas as pd
import common as C
from execution import execute_job
from hardware import resources,recommended_cpu_workers

def environment():
    packages=['numpy','pandas','scipy','scikit-learn','catboost','joblib']
    return {'python':platform.python_version(),'platform':platform.platform(),
        'packages':{name:importlib.metadata.version(name) for name in packages},
        'execution_device':'CPU','GPU_required':False}

def counts(cfg,tasks,models,quick=False):
    n=len(tasks)*len(models);s=len(cfg['seeds']);b=len(cfg['fractions'])-1
    tuning=n*(1+b*(1 if quick else s))
    return {'site_source_tasks':len(tasks),'models':models,'tuning_searches':tuning,
        'CV_fits':tuning*cfg['candidate_limit']*3,'baseline_model_fits':n*s,
        'partial_label_model_fits':n*b*(1 if quick else s),'frozen_mask_evaluations':n*s*5,
        'full_label_references_without_new_fit':n}

def prepare(args):
    cfg=C.read(C.HERE/'config.json');manifest=C.read(C.HERE/'package_manifest.json')
    for rel,digest in manifest['files'].items():C.need(C.sha(C.HERE/rel)==digest,'Changed packaged file: '+rel)
    data=pd.read_csv(C.HERE/'data/chemistry_and_pmf_labels.csv',float_precision='round_trip').set_index('Data Row Index',drop=False)
    tasks=C.read(C.HERE/'data/tasks.json');assign=C.read(C.HERE/'data/sampling_assignments.json')
    C.need(len(tasks)==86 and data.Site.nunique()==16 and len(data)==2102,'Wrong scientific cohort')
    lookup={(a['task_id'],a['nominal_train_percent'],a['sampling_seed']):a['train_ids'] for a in assign}
    C.need(len(lookup)==86*41,'Wrong sampling assignment count')
    for t in tasks:
        tr,te=t['train_ids'],t['test_ids']
        C.need(set(tr).isdisjoint(te),'Train/test overlap')
        C.need(pd.to_datetime(data.loc[tr,'Date'],format='mixed').max()<pd.to_datetime(data.loc[te,'Date'],format='mixed').min(),'Chronological split changed')
        C.need(np.isfinite(data.loc[tr+te,t['target']].to_numpy(float)).all(),'Unavailable reference label; do not fill')
        for pct in [10,30,50,70]:
            for seed in range(42,52):
                ids=lookup[(t['task_id'],pct,seed)]
                C.need(set(ids)<=set(tr) and len(ids)==int(np.ceil(len(tr)*pct/100)),'Changed historical subset')
    env=environment()
    for name,version in cfg['locked_versions'].items():C.need(env['packages'][name]==version,f'{name} must be {version}; run bash install_offline.sh')
    C.need(not args.local_qa or args.quick_smoke,'Local QA is only permitted for the reduced smoke test')
    if not args.local_qa:C.need(sys.version_info[:2]==tuple(cfg['required_python']),'This offline package requires Python 3.12; run bash install_offline.sh')
    models=args.models.split(',') if args.models else list(C.MODELS)
    C.need(set(models)<=set(C.MODELS) and len(set(models))==len(models) and models,'Unknown or duplicate model')
    root=args.output.resolve()
    if args.quick_smoke:
        root=root/('local_QA' if args.local_qa else 'quick_smoke')
        allowed={tuple(x) for x in cfg['quick_tasks']};tasks=[t for t in tasks if (t['site'],t['target']) in allowed]
        cfg=copy.deepcopy(cfg);cfg['seeds']=[42,43];cfg['fractions']=[10,100];cfg['candidate_limit']=2
    identity={'protocol':cfg['protocol'],'config':cfg,'package_files':manifest['files'],'environment':env,
        'tasks':tasks,'models':models,'scope':'local_QA' if args.local_qa else 'quick_smoke' if args.quick_smoke else 'scientific_full'}
    fp=C.digest(identity);root.mkdir(parents=True,exist_ok=True)
    if (root/'protocol.json').exists():C.need(C.read(root/'protocol.json')['fingerprint']==fp,'Run identity changed; choose a new output directory. Existing results were preserved.')
    else:C.write(root/'protocol.json',{'fingerprint':fp,'identity':identity,'created_at_utc':C.now()})
    return root,cfg,data,tasks,lookup,fp,env,models

def dbconnect(root):
    db=sqlite3.connect(root/'jobs.sqlite',timeout=120);db.row_factory=sqlite3.Row
    db.execute('PRAGMA busy_timeout=120000');return db

def job_id(stage,t,model,pct=100,sample=None):return C.digest([stage,t['task_id'],model,pct,sample])[:28]

def initialize_jobs(root,cfg,tasks,models,quick):
    with dbconnect(root) as db:
        db.execute('PRAGMA journal_mode=WAL')
        db.execute('CREATE TABLE IF NOT EXISTS jobs (id TEXT PRIMARY KEY,stage TEXT,task TEXT,site TEXT,model TEXT,pct INTEGER,sample_seed INTEGER,priority INTEGER,status TEXT,worker_pid INTEGER,started_utc TEXT,done_utc TEXT,elapsed REAL,error TEXT)')
        for t in tasks:
            for model in models:
                db.execute('INSERT OR IGNORE INTO jobs VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?)',(job_id('baseline',t,model),'baseline',t['task_id'],t['site'],model,100,None,0,'pending',None,None,None,None,None))
                for pct in cfg['fractions'][:-1]:
                    for seed in ([42] if quick else cfg['seeds']):
                        db.execute('INSERT OR IGNORE INTO jobs VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?)',(job_id('budget',t,model,pct,seed),'budget',t['task_id'],t['site'],model,pct,seed,1,'pending',None,None,None,None,None))

def claim(root,args):
    if (root/'stop_requested.json').exists():return None
    extra='';params=[]
    if args.phase=='baseline':extra+=' AND stage="baseline"'
    if args.pilot:
        pairs=C.read(C.HERE/'config.json')['quick_tasks'];extra+=' AND ('+' OR '.join(['(site=? AND task=?)']*len(pairs))+')'
        all_tasks=C.read(C.HERE/'data/tasks.json')
        for site,source in pairs:
            tid=next(t['task_id'] for t in all_tasks if t['site']==site and t['target']==source)
            params.extend([site,tid])
        extra+=' AND (stage="baseline" OR (pct=10 AND sample_seed=42))'
    db=dbconnect(root)
    try:
        db.execute('BEGIN IMMEDIATE')
        row=db.execute('SELECT * FROM jobs AS current WHERE status="pending"'+extra+' AND (stage="baseline" OR EXISTS (SELECT 1 FROM jobs AS parent WHERE parent.stage="baseline" AND parent.task=current.task AND parent.model=current.model AND parent.status="done")) ORDER BY priority,site,task,model,pct,sample_seed LIMIT 1',params).fetchone()
        if row:db.execute('UPDATE jobs SET status="running",worker_pid=?,started_utc=?,error=NULL WHERE id=?',(os.getpid(),C.now(),row['id']))
        db.commit();return dict(row) if row else None
    finally:db.close()

def worker(args,ctx):
    root,cfg,data,tasks,lookup,fp,env,models=ctx;taskmap={t['task_id']:t for t in tasks};log=C.Log(root)
    with C.Lock(root/'worker_locks'/f'{args.worker}.lock'):
        while True:
            job=claim(root,args)
            if not job:
                if (root/'stop_requested.json').exists():break
                # Keep idle workers available while another baseline may unlock budgets.
                with dbconnect(root) as db:
                    running_baselines=db.execute('SELECT COUNT(*) FROM jobs WHERE stage="baseline" AND status="running"').fetchone()[0]
                if running_baselines:time.sleep(2);continue
                break
            tic=time.perf_counter();log('START '+str({k:job[k] for k in ['stage','site','model','pct','sample_seed']}))
            try:
                execute_job(root,cfg,data,taskmap[job['task']],lookup,job,fp,log,args.quick_smoke)
                with dbconnect(root) as db:db.execute('UPDATE jobs SET status="done",done_utc=?,elapsed=?,error=NULL WHERE id=?',(C.now(),time.perf_counter()-tic,job['id']))
            except BaseException as exc:
                with dbconnect(root) as db:db.execute('UPDATE jobs SET status="failed",elapsed=?,error=? WHERE id=?',(time.perf_counter()-tic,str(exc),job['id']))
                C.write(root/'stop_requested.json',{'at_utc':C.now(),'reason':'worker failure; other workers finish their current jobs','error':str(exc)})
                log(traceback.format_exc());raise
    log('WORKER FINISHED')

def main(argv=None):
    p=argparse.ArgumentParser(description='Add CPU CatBoost and random forest to the fixed 16-site/86-task PM10 protocol')
    p.add_argument('--output',type=Path,default=C.HERE/'results_catboost_rf')
    p.add_argument('--phase',choices=['all','baseline','budget'],default='all',help='baseline includes frozen chemical masks; budget also completes any required baselines')
    p.add_argument('--models',help='catboost,rf (default: both)')
    p.add_argument('--workers',type=int,default=int(os.environ.get('CPU_WORKERS',recommended_cpu_workers())))
    for flag in ['quick-smoke','local-qa','pilot','check','verify-only','retry-failed']:p.add_argument('--'+flag,action='store_true')
    p.add_argument('--worker',help=argparse.SUPPRESS)
    args=p.parse_args(argv);C.need(args.workers>=1,'Worker count must be positive')
    ctx=prepare(args);root,cfg,data,tasks,lookup,fp,env,models=ctx
    if args.check:
        print(json.dumps({'validation':'passed','scope':C.read(root/'protocol.json')['identity']['scope'],'counts':counts(cfg,tasks,models,args.quick_smoke),'hardware':resources(),'environment':env},indent=2));return 0
    if args.worker:worker(args,ctx);return 0
    from audit import audit
    from summarize import summarize
    initialize_jobs(root,cfg,tasks,models,args.quick_smoke)
    with C.Lock(root/'controller.lock'):
        for lock in (root/'worker_locks').glob('*.lock') if (root/'worker_locks').exists() else []:
            with C.Lock(lock):pass
        if args.verify_only:
            result=audit(root,cfg,data,tasks,lookup,fp,models,args.quick_smoke)
            print(json.dumps(result,indent=2));return 0 if result['all_records_complete'] else 1
        with dbconnect(root) as db:
            failed=db.execute('SELECT COUNT(*) FROM jobs WHERE status="failed"').fetchone()[0]
            C.need(not failed or args.retry_failed,'Failed jobs require explicit --retry-failed after the cause is resolved; no automatic retry')
            db.execute('UPDATE jobs SET status="pending",worker_pid=NULL WHERE status="running"')
            if args.retry_failed:db.execute('UPDATE jobs SET status="pending",worker_pid=NULL,error=NULL WHERE status="failed"')
        if (root/'stop_requested.json').exists():(root/'stop_requested.json').unlink()
        children=[];log=C.Log(root);started=time.perf_counter()
        C.write(root/'active_process.json',{'pid':os.getpid(),'command':sys.argv,'started_at_utc':C.now(),'workers':args.workers,'threads_per_worker':cfg['threads_per_worker'],'hardware':resources()})
        def state(status,**extra):C.write(root/'progress.json',{'status':status,'updated_at_utc':C.now(),'phase':args.phase,'pilot':args.pilot,'quick_smoke':args.quick_smoke,'counts_expected':counts(cfg,tasks,models,args.quick_smoke),**extra})
        def stop(signum,frame):raise KeyboardInterrupt('Stop requested; completed fits and CV-fold checkpoints retained')
        signal.signal(signal.SIGINT,stop);signal.signal(signal.SIGTERM,stop)
        try:
            state('running')
            for i in range(args.workers):
                cmd=[sys.executable,'-u',str(Path(__file__).resolve()),'--output',str(args.output.resolve()),'--phase',args.phase,'--worker',f'cpu{i}']
                for flag in ['quick_smoke','local_qa','pilot']:
                    if getattr(args,flag):cmd.append('--'+flag.replace('_','-'))
                if args.models:cmd+=['--models',args.models]
                children.append(subprocess.Popen(cmd,cwd=C.HERE))
            C.write(root/'workers.json',{'workers':[{'pid':c.pid} for c in children],'at_utc':C.now()})
            while any(c.poll() is None for c in children):
                with dbconnect(root) as db:progress={r['status']:r['n'] for r in db.execute('SELECT status,COUNT(*) AS n FROM jobs GROUP BY status')}
                state('running',jobs=progress)
                time.sleep(2)
            C.need(all(c.returncode==0 for c in children),'Worker failed; inspect logs. Other workers completed their current jobs; completed artifacts were retained.')
            state('auditing');result=audit(root,cfg,data,tasks,lookup,fp,models,args.quick_smoke)
            C.need(not result['errors'],'Independent audit reported invalid records')
            state('summarizing');summarize(root,cfg,tasks,models,args.quick_smoke)
            if not args.pilot and args.phase in ['all','budget']:C.need(result['all_records_complete'],'Expected experiment records are incomplete')
            status='quick_smoke_complete' if args.quick_smoke else 'complete' if result['all_records_complete'] else 'pilot_complete' if args.pilot else 'phase_complete'
            state(status,audit=result)
            C.write(root/'runtime_summary.json',{'elapsed_seconds_this_launch':time.perf_counter()-started,'status':status,'full_protocol_complete':result['full_protocol_complete']})
            log('DONE '+status);return 0
        except KeyboardInterrupt as exc:
            # User-requested stop applies to the controller's own child processes only.
            for c in children:
                if c.poll() is None:c.terminate()
            for c in children:c.wait()
            state('interrupted',error=str(exc));raise
        except BaseException as exc:
            state('failed',error=str(exc));log(traceback.format_exc());raise

if __name__=='__main__':
    if hasattr(sys.stdout,'reconfigure'):sys.stdout.reconfigure(encoding='utf-8')
    raise SystemExit(main())
