#!/usr/bin/env python3
"""Frozen four-model supplement. This program never fits or tunes models."""
from __future__ import annotations
import argparse, concurrent.futures, importlib.metadata, json, math, os, signal, sqlite3
import subprocess, sys, time, traceback
from pathlib import Path
for key in ['OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','NUMEXPR_MAX_THREADS']:
    os.environ.setdefault(key,'2')
os.environ.setdefault('HF_HUB_OFFLINE','1')
os.environ.setdefault('HF_HUB_DISABLE_TELEMETRY','1')
os.environ.setdefault('TABPFN_DISABLE_TELEMETRY','1')
import numpy as np
import pandas as pd
import protocol as P
import local_controls as C

def data_path():return P.HERE/'data/chemistry_and_pmf_labels.csv'

def load_data():
    d=pd.read_csv(data_path(),float_precision='round_trip').set_index('Data Row Index',drop=False)
    P.need(d.index.is_unique,'Duplicate sample identifiers')
    return d

def dbconnect(root):
    con=sqlite3.connect(Path(root)/'jobs.sqlite',timeout=120)
    con.row_factory=sqlite3.Row;con.execute('PRAGMA busy_timeout=120000')
    return con

def resource_limits():
    visible=os.cpu_count() or 1
    affinity=len(os.sched_getaffinity(0)) if hasattr(os,'sched_getaffinity') else visible
    def value(path):
        try:return Path(path).read_text().strip()
        except OSError:return ''
    quotas=[];memory=[];roots=[Path('/sys/fs/cgroup')]
    for line in value('/proc/self/cgroup').splitlines():
        fields=line.split(':',2)
        if len(fields)==3:
            branch=fields[2].lstrip('/');roots.append(Path('/sys/fs/cgroup')/branch)
            roots.extend(Path('/sys/fs/cgroup')/c/branch for c in fields[1].split(',') if c)
    for root in roots:
        for p in [root]+[p for p in root.parents if str(p).startswith('/sys/fs/cgroup')]:
            f=value(p/'cpu.max').split()
            if len(f)==2 and f[0]!='max':quotas.append(int(f[0])/int(f[1]))
            for q in [p,p/'cpu']:
                a=value(q/'cpu.cfs_quota_us');b=value(q/'cpu.cfs_period_us')
                if a and b and int(a)>0:quotas.append(int(a)/int(b))
            for rel in ['memory.max','memory.limit_in_bytes','memory/memory.limit_in_bytes']:
                v=value(p/rel)
                if v.isdigit() and int(v)<2**60:memory.append(int(v))
    for line in value('/proc/meminfo').splitlines():
        if line.startswith('MemAvailable:'):memory.append(int(line.split()[1])*1024)
    cpu=min([visible,affinity]+quotas)
    ram=min(memory) if memory else None
    return {'visible_cpus':visible,'affinity_cpus':affinity,'cpu_quotas':quotas,'effective_cpus':cpu,'memory_limit_or_available_GiB':ram/1024**3 if ram else None}

def verify_distribution():
    manifest=P.read(P.HERE/'package_manifest.json')
    for name,h in manifest['files'].items():
        path=P.inside(name)
        P.need(path.is_file() and P.sha(path)==h,'Packaged program or metadata changed: '+name)
    return manifest

def asset_eligible(asset,args):
    models=args.models.split(',')
    return asset['model'] in models

def smoke_selection(assets):
    # All sources, plus every original archive layout, without resampling new rows.
    pairs=set()
    for s in sorted({a['source'] for a in assets}):
        pairs.add(next((a['site'],a['source']) for a in sorted(assets,key=lambda r:(r['site'],r['source'])) if a['source']==s))
    for pair in [('COIM_TR','Road traffic'),('BAS_UB','Biomass burning'),('BAI_UI','Industrial'),('FLO_SUB','Sea-salt')]:
        if any((a['site'],a['source'])==pair for a in assets):pairs.add(pair)
    return [a for a in assets if (a['site'],a['source']) in pairs and (a['model_seed']==42 if a['phase']=='baseline' else a['sampling_seed']==42)]

def load_inputs(args,verify=True):
    cfg=P.read(P.HERE/'config.json');assets=P.read(P.HERE/'asset_index.json')
    P.need(isinstance(assets,list) and len(assets)==6880,'Wrong asset universe; expected 6,880 original models')
    P.need(len({a['id'] for a in assets})==len(assets),'Duplicate asset IDs')
    P.need(set(args.models.split(','))<=set(P.MODELS),'Unknown model in --models')
    P.need(len(set(args.models.split(',')))==len(args.models.split(',')),'Repeated model in --models')
    if args.smoke:assets=smoke_selection(assets)
    assets=[a for a in assets if asset_eligible(a,args)]
    P.need(assets,'No selected model assets')
    env=P.environment(args.models.split(','),check=True)
    manifest=verify_distribution() if verify else P.read(P.HERE/'package_manifest.json')
    return cfg,assets,env,manifest

def check_assets(assets,cfg):
    errors=[]
    def check(a):
        try:
            folder=P.inside(a['relative_model_dir'])
            for name,h in a['file_hashes'].items():
                path=P.inside(folder/name,folder)
                P.need(path.is_file() and P.sha(path)==h,'Asset file missing or changed: '+str(path))
            old=pd.read_csv(P.inside(a['expected_predictions_file']),float_precision='round_trip')
            P.need(old.sample_id.tolist()==a['test_ids'],'Archived test sample order mismatch '+a['id'])
            return None
        except Exception as exc:return {'asset_id':a['id'],'error':str(exc)}
    with concurrent.futures.ThreadPoolExecutor(max_workers=4) as pool:
        for i,r in enumerate(pool.map(check,assets),1):
            if r:errors.append(r)
            if i%500==0:print(f'Checked original model assets {i}/{len(assets)}',flush=True)
    if any(a['model']=='tabpfn' for a in assets):
        path=P.HERE/'weights/tabpfn-v3-regressor-v3_default.ckpt'
        P.need(path.is_file() and P.sha(path)==cfg['checkpoint_sha256'],'Missing or wrong TabPFN-3 checkpoint')
    P.need(not errors,'Model asset checks failed: '+json.dumps(errors[:10]))
    return {'assets_checked':len(assets),'missing_or_changed':0}

def prepare_root(args,assets,env,manifest):
    root=args.output.resolve()
    if args.smoke:root=root/'quick_smoke'
    # Partial model runs share the full protocol; required assets remain all four models.
    allassets=P.read(P.HERE/'asset_index.json')
    if args.smoke:allassets=smoke_selection(allassets)
    identity={'protocol':P.read(P.HERE/'config.json'),'package_files':manifest['files'],'asset_manifest_sha256':P.sha(P.HERE/'asset_manifest.json'),
              'scope':'smoke' if args.smoke else 'full','expected_asset_ids':[a['id'] for a in allassets],
              'execution_environment':{k:env.get(k) for k in ['python','platform','packages','CUDA','GPU','tabpfn_source_manifest_sha256']},
              'python_executable':str(Path(sys.executable).resolve())}
    fingerprint=P.digest(identity)
    root.mkdir(parents=True,exist_ok=True)
    if (root/'protocol.json').exists():P.need(P.read(root/'protocol.json')['fingerprint']==fingerprint,'Output directory belongs to a different protocol; choose a new --output directory')
    else:P.write(root/'protocol.json',{'fingerprint':fingerprint,'identity':identity,'expected_asset_ids':identity['expected_asset_ids'],'scope':identity['scope'],'created_at_utc':P.now()})
    with dbconnect(root) as con:
        con.execute('PRAGMA journal_mode=WAL')
        con.execute('CREATE TABLE IF NOT EXISTS jobs(id TEXT PRIMARY KEY,model TEXT,phase TEXT,status TEXT,worker_pid INTEGER,started REAL,finished REAL,duration REAL,error TEXT)')
        con.executemany('INSERT OR IGNORE INTO jobs VALUES (?,?,?,"pending",NULL,NULL,NULL,NULL,NULL)',[(a['id'],a['model'],a['phase']) for a in allassets])
    return root,fingerprint

def initialise_resume(root,assets,fingerprint,retry=False):
    # A killed controller can leave children alive on Linux. Never reset their
    # running jobs while they may still be writing the same output records.
    previous=root/'workers.json'
    if os.name=='posix' and previous.exists():
        active=[]
        for pid in P.read(previous).get('pids',[]):
            try:cmd=Path(f'/proc/{int(pid)}/cmdline').read_bytes().split(b'\0')
            except OSError:continue
            if b'--worker' in cmd and str(root).encode() in cmd:active.append(pid)
        P.need(not active,'Workers from an earlier controller are still running: '+str(active)+'. Check their progress before starting another controller; their jobs were not reset.')
    elif os.name=='nt' and previous.exists():
        active=[pid for pid in P.read(previous).get('pids',[]) if P.windows_process_alive(pid)]
        P.need(not active,'Earlier worker PIDs are still active: '+str(active)+'. Existing jobs were retained; another controller was not started.')
    eligible={a['id'] for a in assets}
    with dbconnect(root) as con:
        failed=[r['id'] for r in con.execute('SELECT id FROM jobs WHERE status="failed"') if r['id'] in eligible]
        P.need(not failed or retry,'A previous job failed. Fix the reported cause, then explicitly pass --retry-failed; completed jobs are retained.')
        for a in assets:
            folder=root/'runs'/a['id']
            if P.completed(folder,fingerprint):con.execute('UPDATE jobs SET status="done",worker_pid=NULL WHERE id=?',(a['id'],))
            else:
                state=con.execute('SELECT status FROM jobs WHERE id=?',(a['id'],)).fetchone()['status']
                P.need(state!='done','Database says done but sealed output is missing: '+a['id'])
                if state=='running' or (state=='failed' and retry):con.execute('UPDATE jobs SET status="pending",worker_pid=NULL,error=NULL WHERE id=?',(a['id'],))

def conditions(asset,cfg,ranking):
    return {'none':[],**cfg['modules'],'published_top2':ranking[asset['source']][:2]}

def run_asset(asset,root,fingerprint,data,cfg,ranking,threads):
    from restore import Restored
    folder=root/'runs'/asset['id']
    if P.completed(folder,fingerprint):return
    t=P.read(P.HERE/'data/tasks.json')
    task=next(t for t in t if t['task_id']==asset['task_id'])
    P.need(asset['test_ids']==task['test_ids'],'Changed later-period test set')
    y=data.loc[asset['test_ids'],asset['source']].to_numpy(float)
    history=data.loc[task['train_ids'],asset['source']].to_numpy(float)
    sd=float(np.std(history,ddof=0))
    P.need(np.isclose(sd,asset['normalization_denominator'],rtol=1e-12),'Historical nMAE denominator changed')
    P.need(np.isfinite(y).all() and np.isfinite(history).all(),'Nonfinite reference labels; no filling is allowed')
    x=data.loc[asset['test_ids'],asset['features']].astype(float)
    old=pd.read_csv(P.inside(asset['expected_predictions_file']),float_precision='round_trip')
    P.need(old.sample_id.tolist()==asset['test_ids'] and np.array_equal(old.y_true.to_numpy(float),y),'Archived references or order changed')
    folder.mkdir(parents=True,exist_ok=True)
    obj=Restored(asset,root,threads=threads)
    try:
        unmasked,baseline=C.check_control(obj,x,asset,old.y_pred.to_numpy(float),y,sd,cfg)
        P.write(folder/'baseline_audit.json',baseline)
        top2_audit=None
        metrics=[];predictions=[]
        for condition,species in conditions(asset,cfg,ranking).items():
            z,info=P.mask(x,species)
            pred=obj.predict(z) if info['actually_perturbed'] else unmasked.copy()
            score=P.scores(y,pred,sd)
            if condition=='published_top2' and asset['phase']=='baseline' and asset.get('archived_top2_metrics'):
                top2_audit=C.check_top2(score,asset,cfg)
            row={k:asset[k] for k in ['site','source','task_id','model','phase','model_seed','sampling_seed','training_percent']}
            row.update(asset_id=asset['id'],condition=condition,n_test=len(y),n_history_train_full=len(task['train_ids']),n_train_used=len(asset['train_ids']),
                       normalization_denominator=sd,absolute_metric_unit='unverified_stored_scale',minimum_prediction=float(pred.min()),negative_prediction_fraction=float((pred<0).mean()),**info)
            for m in P.METRICS:
                row['test_'+m]=score[m]
                row['delta_vs_own_unmasked_'+m]=score[m]-baseline['metrics'][m] if score[m] is not None else None
            metrics.append(row)
            predictions.append(pd.DataFrame({'asset_id':asset['id'],'site':asset['site'],'source':asset['source'],'model':asset['model'],'phase':asset['phase'],
                'model_seed':asset['model_seed'],'sampling_seed':asset['sampling_seed'],'training_percent':asset['training_percent'],'condition':condition,
                'sample_id':asset['test_ids'],'date':data.loc[asset['test_ids'],'Date'].to_numpy(),'y_true':y,'y_pred':pred,'residual':y-pred}))
        P.csv(folder/'metrics.csv',pd.DataFrame(metrics));P.csv(folder/'predictions.csv.gz',pd.concat(predictions,ignore_index=True))
        P.write(folder/'archive_top2_audit.json',top2_audit)
        files=['metrics.csv','predictions.csv.gz','baseline_audit.json','archive_top2_audit.json']
        P.write(folder/'done.json',{'status':'complete','fingerprint':fingerprint,'asset_id':asset['id'],'at_utc':P.now(),
            'no_new_fitting':True,'files':{n:P.sha(folder/n) for n in files}})
    finally:obj.close()

def claim(root,models):
    con=dbconnect(root)
    try:
        con.execute('BEGIN IMMEDIATE')
        marks=','.join('?' for _ in models)
        row=con.execute(f'SELECT * FROM jobs WHERE status="pending" AND model IN ({marks}) ORDER BY phase,model,id LIMIT 1',models).fetchone()
        if row:con.execute('UPDATE jobs SET status="running",worker_pid=?,started=?,error=NULL WHERE id=?',(os.getpid(),time.time(),row['id']))
        con.commit();return dict(row) if row else None
    finally:con.close()

def worker(args):
    root=args.output.resolve();cfg=P.read(P.HERE/'config.json');fp=P.read(root/'protocol.json')['fingerprint']
    env=P.environment(args.models.split(','),check=True)
    P.write(root/'workers'/f'{os.getpid()}.json',{'pid':os.getpid(),'started_at_utc':P.now(),'models':args.models,'environment':env})
    expected=set(P.read(root/'protocol.json')['expected_asset_ids'])
    assets={a['id']:a for a in P.read(P.HERE/'asset_index.json') if a['id'] in expected}
    data=load_data();ranking=P.read(P.HERE/'data/ranking.json')
    while not (root/'stop_requested.json').exists():
        job=claim(root,args.models.split(','))
        if job is None:break
        started=time.monotonic()
        try:
            run_asset(assets[job['id']],root,fp,data,cfg,ranking,args.threads)
            with dbconnect(root) as con:con.execute('UPDATE jobs SET status="done",finished=?,duration=?,worker_pid=NULL WHERE id=?',(time.time(),time.monotonic()-started,job['id']))
        except BaseException as exc:
            error=traceback.format_exc()
            with dbconnect(root) as con:con.execute('UPDATE jobs SET status="failed",finished=?,duration=?,error=?,worker_pid=NULL WHERE id=?',(time.time(),time.monotonic()-started,error,job['id']))
            P.write(root/'stop_requested.json',{'at_utc':P.now(),'reason':'job failed; no automatic retry','asset_id':job['id'],'error':str(exc)})
            print(error,flush=True);return 1
    return 0

def progress(root):
    with dbconnect(root) as con:
        rows=[dict(r) for r in con.execute('SELECT model,phase,status,COUNT(*) AS n FROM jobs GROUP BY model,phase,status')]
        jobs=[dict(r) for r in con.execute('SELECT id,model,worker_pid,started FROM jobs WHERE status="running"')]
    counts={s:sum(r['n'] for r in rows if r['status']==s) for s in ['done','running','pending','failed']}
    return {'updated_at_utc':P.now(),'counts':counts,'by_model_phase_status':rows,'running_jobs':jobs}

def launch(args,cfg,assets,env,manifest):
    root,fp=prepare_root(args,assets,env,manifest)
    with P.Lock(root/'controller.lock'):
        initialise_resume(root,assets,fp,args.retry_failed)
        stop=root/'stop_requested.json'
        if stop.exists():stop.unlink()
        hw=resource_limits();has_gpu='tabpfn' in args.models.split(',');cpu_models=[m for m in args.models.split(',') if m!='tabpfn']
        allowed=max(1,int((hw['effective_cpus']-(1 if has_gpu else 0))//args.threads))
        mem_workers=max(1,int(max(2,(hw['memory_limit_or_available_GiB'] or 12)-3)//2))
        cpu_workers=args.cpu_workers if args.cpu_workers is not None else min(8,allowed,mem_workers)
        if not cpu_models:cpu_workers=0
        P.need(cpu_workers>=1 or not cpu_models,'At least one CPU worker is required for tree models')
        P.need(cpu_workers*args.threads+(1 if has_gpu else 0)<=max(2,hw['effective_cpus']) or args.allow_oversubscription,'Requested workers exceed the container CPU allocation. Lower --cpu-workers or explicitly use --allow-oversubscription.')
        P.write(root/'launch_environment.json',{'environment':env,'resources':hw,'cpu_workers':cpu_workers if cpu_models else 0,'gpu_workers':1 if has_gpu else 0,'threads_per_cpu_worker':args.threads,'pid':os.getpid()})
        children=[];handles=[]
        def child(models,threads,name):
            log=root/'logs'/f'{name}.log';log.parent.mkdir(exist_ok=True)
            f=log.open('a',encoding='utf-8');handles.append(f)
            cmd=[sys.executable,str(P.HERE/'runner.py'),'--worker','--output',str(root),'--models',','.join(models),'--threads',str(threads)]
            proc=subprocess.Popen(cmd,cwd=P.HERE,stdout=f,stderr=subprocess.STDOUT)
            children.append(proc)
        if cpu_models:
            for i in range(cpu_workers):child(cpu_models,args.threads,f'cpu_{i+1}')
        if has_gpu:child(['tabpfn'],1,'gpu_1')
        P.write(root/'workers.json',{'pids':[c.pid for c in children],'started_at_utc':P.now()})
        interrupted=False;lastprint=0
        try:
            while any(c.poll() is None for c in children):
                state=progress(root);state.update(status='running',scope='smoke' if args.smoke else 'full',cpu_workers=cpu_workers if cpu_models else 0,gpu_workers=1 if has_gpu else 0)
                P.write(root/'progress.json',state)
                if time.monotonic()-lastprint>=15:
                    print(json.dumps(state['counts']),flush=True);lastprint=time.monotonic()
                for job in state['running_jobs']:
                    if time.time()-job['started']>args.job_timeout:
                        proc=next((c for c in children if c.pid==job['worker_pid']),None)
                        if proc and proc.poll() is None:
                            proc.terminate()
                            with dbconnect(root) as con:con.execute('UPDATE jobs SET status="failed",error=? WHERE id=?',('Per-model timeout reached; explicit --retry-failed required',job['id']))
                            P.write(root/'stop_requested.json',{'reason':'Per-model timeout','asset_id':job['id'],'at_utc':P.now()})
                time.sleep(2)
        except KeyboardInterrupt:
            interrupted=True;P.write(root/'stop_requested.json',{'at_utc':P.now(),'reason':'User interrupted; completed outputs retained'})
            for c in children:
                if c.poll() is None:c.terminate()
        finally:
            for c in children:
                try:c.wait(timeout=20)
                except subprocess.TimeoutExpired:c.kill();c.wait()
            for f in handles:f.close()
        state=progress(root)
        selected=set(a['id'] for a in assets)
        with dbconnect(root) as con:
            incomplete=[dict(r) for r in con.execute('SELECT id,status,error FROM jobs WHERE status!="done"') if r['id'] in selected]
        all_done=state['counts']['done']==len(P.read(root/'protocol.json')['expected_asset_ids'])
        status='interrupted' if interrupted else 'failed' if incomplete else 'complete' if all_done and not args.smoke else 'smoke_complete' if args.smoke else 'selected_models_complete'
        state.update(status=status,scope='smoke' if args.smoke else 'full');P.write(root/'progress.json',state)
        if not incomplete and not interrupted:
            from summarize import summarize
            summary=summarize(root,expected_assets=P.read(root/'protocol.json')['expected_asset_ids'])
            if summary['status']=='invalid' or (status=='complete' and not summary.get('scientific_full_complete')):
                state['status']='summary_invalid';P.write(root/'progress.json',state)
                raise RuntimeError('Summary validation failed; inspect summary/summary_status.json. Model outputs were retained.')
            print('Saved summary files in '+str(root/'summary'),flush=True)
        if incomplete:
            print(json.dumps({'status':status,'incomplete_examples':incomplete[:3],'see_logs':str(root/'logs')},ensure_ascii=False,indent=2),flush=True)
            return 130 if interrupted else 1
        print(json.dumps({'status':status,'output':str(root),'model_fits':0,'scope':'smoke' if args.smoke else 'full'},indent=2),flush=True)
        return 0

def main():
    p=argparse.ArgumentParser(description='Reuse frozen PM10 models for test-only module masking and joint label30 constraints. No training.')
    p.add_argument('--output',type=Path,default=P.HERE/'results_supplement')
    p.add_argument('--models',default=','.join(P.MODELS),help='Comma-separated tabpfn,xgboost,catboost,rf')
    p.add_argument('--check',action='store_true',help='Validate software, GPU, model hashes and test IDs without model inference')
    p.add_argument('--smoke',action='store_true',help='All source categories and archive layouts, first archived repeat only; separate quick_smoke output')
    p.add_argument('--cpu-workers',type=int,default=None)
    p.add_argument('--threads',type=int,default=2)
    p.add_argument('--allow-oversubscription',action='store_true')
    p.add_argument('--retry-failed',action='store_true')
    p.add_argument('--job-timeout',type=int,default=1800)
    p.add_argument('--worker',action='store_true',help=argparse.SUPPRESS)
    args=p.parse_args()
    P.need(args.threads>=1 and args.job_timeout>=30,'Invalid threads or job timeout')
    if args.worker:return worker(args)
    def interrupted(signum,frame):raise KeyboardInterrupt
    signal.signal(signal.SIGTERM,interrupted)
    cfg,assets,env,manifest=load_inputs(args)
    if args.check:
        checked=check_assets(assets,cfg)
        report={'validation':'passed','scope':'smoke' if args.smoke else 'full','models':args.models.split(','),'expected_assets':len(assets),'conditions_per_asset':8,'expected_metric_records':len(assets)*8,'new_model_fits':0,'environment':env,'resources':resource_limits(),**checked}
        P.write(P.HERE/'CHECK_REPORT.json',report);print(json.dumps(report,ensure_ascii=False,indent=2));return 0
    return launch(args,cfg,assets,env,manifest)

if __name__=='__main__':
    try:raise SystemExit(main())
    except Exception as e:
        print('ERROR: '+str(e),file=sys.stderr,flush=True);raise
