#!/usr/bin/env python3
"""One-shot ETA from job checkpoints. No model imports, fits, or periodic polling."""
import argparse,json,os,sqlite3,statistics,sys
from pathlib import Path
from datetime import datetime,timezone,timedelta

HERE=Path(__file__).resolve().parent
def read(p):
    try:return json.loads(Path(p).read_text(encoding='utf-8-sig'))
    except (OSError,ValueError):return {}
def stamp(t):
    try:return datetime.fromisoformat(t.replace('Z','+00:00'))
    except (ValueError,TypeError,AttributeError):return None
def duration(v):
    if v is None:return '尚无足够耗时记录'
    v=int(max(0,v));days,v=divmod(v,86400);h,v=divmod(v,3600);m,s=divmod(v,60)
    return (f'{days}天' if days else '')+f'{h}小时{m:02d}分'
def pid_alive(active):
    if not active:return None
    p=Path('/proc')/str(active.get('pid'))
    if not Path('/proc').exists():return None
    if not p.exists():return False
    try:
        command=(p/'cmdline').read_bytes().replace(b'\0',b' ').decode(errors='replace')
        if 'runner.py' not in command:return False
        fields=(p/'stat').read_text().split(') ',1)[1].split()
        if fields[0]=='Z':return False
        boot=int(next(x.split()[1] for x in Path('/proc/stat').read_text().splitlines() if x.startswith('btime ')))
        creation=datetime.fromtimestamp(boot+int(fields[19])/os.sysconf('SC_CLK_TCK'),timezone.utc);recorded=stamp(active.get('started_at_utc'))
        return recorded is not None and -2<=(recorded-creation).total_seconds()<=300
    except (OSError,ValueError,StopIteration,IndexError):return None
def main():
    parser=argparse.ArgumentParser();parser.add_argument('--output',type=Path,default=HERE/'results_remaining3_two_models');parser.add_argument('--quick-smoke',action='store_true');parser.add_argument('--json',action='store_true')
    a=parser.parse_args();root=a.output.resolve()/('quick_smoke' if a.quick_smoke else '')
    if not (root/'jobs.sqlite').exists():print('此目录尚无作业记录；请先启动对应试跑或正式实验。');return
    protocol=read(root/'protocol.json');cfg=protocol['identity']['config'];tasks=protocol['identity']['tasks'];taskmap={t['task_id']:t for t in tasks}
    state=read(root/'progress.json');active=read(root/'active_process.json');status=state.get('status','unknown');alive=pid_alive(active);at=datetime.now(timezone.utc)
    db=sqlite3.connect('file:'+str(root/'jobs.sqlite').replace('\\','/')+'?mode=ro',uri=True);db.row_factory=sqlite3.Row;jobs=[dict(r) for r in db.execute('SELECT * FROM jobs')];db.close()
    done=[r for r in jobs if r['status']=='done'];pending=[r for r in jobs if r['status']!='done'];lanes={};unknown=[]
    def estimate(j):
        samples=[r['elapsed'] for r in done if r['model']==j['model'] and r['stage']==j['stage'] and r['elapsed'] is not None]
        assumed=False
        if not samples and j['stage']=='control':
            if j['model'] in ['svr','ridge','knn','mlp','ft_transformer']:return .5,0.,2.,True
            samples=[r['elapsed'] for r in done if r['model']==j['model'] and r['stage']=='baseline' and r['elapsed'] is not None];assumed=True
        if not samples:return None,None,None,assumed
        samples=sorted(samples[-30:]);med=statistics.median(samples);lo=samples[int((len(samples)-1)*.2)];hi=samples[int((len(samples)-1)*.8)]
        # Early samples may be only10% budgets; label this as preliminary, do not invent scale laws.
        return med,lo,hi,assumed
    for device in ['cpu','gpu']:
        selected=[j for j in pending if j['device']==device];total=low=high=0.;missing=0;assumed=0
        for j in selected:
            cost,lo,hi,guess=estimate(j)
            if cost is None:missing+=1;continue
            if j['status']=='running':
                start=stamp(j['started_utc']);spent=(at-start).total_seconds() if start else 0
                cost=max(0.,cost-spent);lo=max(0.,lo-spent);hi=max(0.,hi-spent)
            total+=cost;low+=lo;high+=hi;assumed+=int(guess)
        workers=max(1,active.get('cpu_workers' if device=='cpu' else 'gpu_workers',1))
        lanes[device]={'remaining_jobs':len(selected),'jobs_without_comparable_timings':missing,'fallback_control_estimates':assumed,
          'remaining_seconds':None if missing else total/workers,'rough_low_seconds':None if missing else low/workers,'rough_high_seconds':None if missing else high/workers,'workers':workers}
    remaining=max(v['remaining_seconds'] for v in lanes.values()) if all(v['remaining_seconds'] is not None for v in lanes.values()) else None
    verified=read(root/'independent_verification.json');complete=status=='complete' and verified.get('full_protocol_complete')
    phasefinished=status in ['pilot_complete','phase_complete','quick_smoke_complete']
    finish=(at+timedelta(seconds=remaining)).astimezone(timezone(timedelta(hours=8))).isoformat() if remaining is not None and alive is True and not phasefinished else None
    if complete:remaining=0.;finish=None
    elapsed=((stamp(state.get('updated_at_utc')) if status in ['complete','pilot_complete','phase_complete','quick_smoke_complete','failed','interrupted'] else at)-stamp(active['started_at_utc'])).total_seconds() if active.get('started_at_utc') else None
    grouped={}
    for s in ['baseline','budget','control']:
        grouped[s]={'done':sum(j['stage']==s and j['status']=='done' for j in jobs),'expected':sum(j['stage']==s for j in jobs)}
    report={'status':status,'controller_alive_verified':alive,'current_launch_elapsed_seconds':elapsed,'job_counts':grouped,'lanes':lanes,'remaining_seconds_full_program':remaining,'estimated_finish_beijing':finish,
       'note':'ETA uses actual jobs by model/stage, cpu/gpu lane concurrency; early pilot mainly10% budgets so task sizes can change time. Bounds are timing ranges, not confidence intervals. Final audit/summary take extra time. No fixed one-week training duration.',
       'pilot_note':'Pilot results use full budgets and can be reused by the formal run; remaining estimate is for ALL scheduled jobs, not only the current pilot.'}
    if a.json:print(json.dumps(report,ensure_ascii=False,indent=2));return
    print('TabPFN与XGBoost服务器进度与时间估算（按需单次读取）');print('状态：'+status)
    for s,v in grouped.items():print(f'{s}完整作业：{v["done"]}/{v["expected"]}')
    print('本次已运行：'+duration(elapsed))
    for d,v in lanes.items():print(f'{d}通道全量预计剩余：'+duration(v['remaining_seconds'])+f'；缺可比耗时的作业：{v["jobs_without_comparable_timings"]}')
    print('全量预计剩余：'+duration(remaining))
    if finish:print('预计结束（北京时间，另加审计汇总时间）：'+finish)
    if phasefinished and not complete:print('当前试跑/阶段已结束，不代表全量完成。执行原正式启动命令会继续未完成作业。')
    elif alive is False and not complete:print('控制进程已退出；剩余量仅作恢复后的参考，不推算实际结束时间。')
    if complete:print('全量计算和独立核验已完成。')
    else:print('初步外推会随更多站点和标注比例的实测耗时更新，不以一周为训练目标。')
if __name__=='__main__':
    if hasattr(sys.stdout,'reconfigure'):sys.stdout.reconfigure(encoding='utf-8')
    main()
