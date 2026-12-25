#!/usr/bin/env python3
"""Report actual completed jobs, worker state and a phase-specific time estimate."""
import argparse,json,sqlite3,time
from pathlib import Path
from collections import defaultdict
from datetime import datetime,timezone

def report(root):
    root=Path(root).resolve()
    if not (root/'jobs.sqlite').exists():
        print('尚未开始运行：'+str(root));return
    con=sqlite3.connect(f'file:{(root/"jobs.sqlite").as_posix()}?mode=ro',uri=True,timeout=30);con.row_factory=sqlite3.Row
    rows=[dict(r) for r in con.execute('SELECT model,phase,status,duration,worker_pid,started FROM jobs')];con.close()
    groups=defaultdict(list)
    for r in rows:groups[(r['model'],r['phase'])].append(r)
    done=sum(r['status']=='done' for r in rows);running=sum(r['status']=='running' for r in rows);failed=sum(r['status']=='failed' for r in rows)
    print(f'结果目录：{root}\n已完成：{done}/{len(rows)} 套模型（{100*done/len(rows):.1f}%）\n运行中：{running}，失败：{failed}')
    for (model,phase),g in sorted(groups.items()):
        durations=[r['duration'] for r in g if r['status']=='done' and r['duration'] is not None]
        mean=sum(durations)/len(durations) if durations else None
        n=sum(r['status']=='done' for r in g);active=sum(r['status']=='running' for r in g)
        remaining=len(g)-n
        text=f'{phase}/{model}：完成 {n}/{len(g)}，运行 {active}'
        if mean is not None:text+=f'，每套模型平均 {mean:.1f} 秒'
        print(text)
    lanes={}
    for model in sorted({r['model'] for r in rows}):
        g=[r for r in rows if r['model']==model]
        ds=[r['duration'] for r in g if r['status']=='done' and r['duration'] is not None]
        workers=len({r['worker_pid'] for r in g if r['status']=='running'})
        if ds and workers:lanes[model]=(len(g)-sum(r['status']=='done' for r in g))*sum(ds)/len(ds)/workers/3600
    if lanes:print('按当前模型速度估计的剩余小时（CPU模型共享进程，不能相加作为精确总时长）：'+json.dumps(lanes,ensure_ascii=False))
    else:print('尚无足够完成记录，暂不估计剩余时间。')
    p=root/'progress.json'
    if p.exists():
        progress=json.loads(p.read_text(encoding='utf-8-sig'));print('运行状态：'+progress.get('status','unknown')+'；最近更新：'+progress.get('updated_at_utc','unknown'))

if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--output',type=Path,default=Path(__file__).resolve().parent/'results_supplement');parser.add_argument('--smoke',action='store_true')
    args=parser.parse_args();report(args.output/'quick_smoke' if args.smoke else args.output)
