from __future__ import annotations
import json
from pathlib import Path
import numpy as np
import pandas as pd

WS=Path(__file__).resolve().parents[1]
PACK=WS/'outputs/20261120/PM10_review_materials'
OUT=WS/'outputs/20261120/PM10_stage1_results'
INPUT=PACK/'03_tables_and_inputs'
MODELS=['tabpfn','xgboost','catboost','rf']
METRICS=['nMAE','R2','MAE','RMSE']
COLS=['test_'+x for x in METRICS]+['delta_'+x for x in METRICS]
DISPLAY={'Crustal':'Crustal dust','Industrial':'Industrial emissions','Secondary nitrate':'Nitrate-rich particles','Secondary sulfate':'Sulfate-rich particles','Sea-salt':'Sea salt'}
def read(path):return json.loads(Path(path).read_text(encoding='utf-8-sig'))
def load(path,**kw):return pd.read_csv(path,float_precision='round_trip',low_memory=False,**kw)
def save(frame,rel):
    path=OUT/rel;path.parent.mkdir(parents=True,exist_ok=True)
    frame.to_csv(path,index=False,encoding='utf-8-sig',float_format='%.17g')
def write(value,rel):
    path=OUT/rel;path.parent.mkdir(parents=True,exist_ok=True)
    path.write_text(json.dumps(value,ensure_ascii=False,indent=2,default=str),encoding='utf-8')
TASKS=read(INPUT/'tasks.json')
TASKMAP={(t['site'],t['target']):t for t in TASKS}
DATA=load(INPUT/'chemistry_and_pmf_labels.csv').set_index('Data Row Index',drop=False)
DATA['parsed_date']=pd.to_datetime(DATA.Date,format='mixed')
RAW=load(INPUT/'all_models_metrics_by_repeat.csv')
ORIGINAL=load(INPUT/'task_repeat_means.csv')
BASE=ORIGINAL[ORIGINAL.phase.eq('baseline')].copy()
MAIN=ORIGINAL.copy()
ref=BASE.set_index(['site','source','model'])
for idx,row in MAIN[MAIN.phase.eq('budget')].iterrows():
    b=ref.loc[(row.site,row.source,row.model)]
    for metric in METRICS:
        if row.training_percent==100:MAIN.at[idx,'test_'+metric]=b['test_'+metric]
        MAIN.at[idx,'delta_'+metric]=MAIN.at[idx,'test_'+metric]-b['test_'+metric]
MAIN['reference_scheme']='experiment1_ten_model_seed_mean'
ASSIGN=read(INPUT/'sampling_assignments.json')
LOOKUP={(a['task_id'],a['nominal_train_percent'],a['sampling_seed']):a['train_ids'] for a in ASSIGN}
BOOTSTRAP_SEED = 42
BOOTSTRAP_REPEATS = 5000
draws={}
def ci(v):
    v=np.asarray(v,float);n=len(v)
    if n==0:return np.nan,np.nan
    if n not in draws:draws[n]=np.random.Generator(np.random.PCG64(BOOTSTRAP_SEED)).integers(0,n,(BOOTSTRAP_REPEATS,n))
    return np.nanpercentile(np.nanmean(v[draws[n]],axis=1),[2.5,97.5])
def describe(v):
    v=np.asarray(v,float);valid=v[np.isfinite(v)]
    if not len(valid):return {x:np.nan for x in ['mean','median','q25','q75','IQR','CI_low','CI_high']}
    q1,med,q3=np.percentile(valid,[25,50,75]);low,high=ci(v)
    return {'mean':float(valid.mean()),'median':float(med),'q25':float(q1),'q75':float(q3),'IQR':float(q3-q1),'CI_low':float(low),'CI_high':float(high)}
def scopes(frame,groups,metrics=COLS):
    # Overall means use source means within site, then give sites equal weight.
    allsites=frame.groupby(groups+['site'],as_index=False)[metrics].mean()
    result=[]
    for scope,grouper in [('overall',allsites),('source',frame)]:
        keys=groups+(['source'] if scope=='source' else [])
        for key,g in grouper.groupby(keys,dropna=False):
            key=key if isinstance(key,tuple) else (key,)
            row=dict(zip(keys,key));row.update(scope=scope,n_sites=g.site.nunique(),source=row.get('source','ALL'))
            g=g.sort_values('site')
            row['summary_unit']='site' if scope=='source' else 'site_mean_of_available_sources'
            row['raw_scale_unit']='unverified_stored_scale'
            for col in metrics:
                row.update({col+'_'+k:v for k,v in describe(g[col]).items()})
            result.append(row)
    return pd.DataFrame(result)
def paired(left,right,metrics=('test_nMAE',),label='left_minus_right'):
    join=['site','source']
    z=left[join+list(metrics)].merge(right[join+list(metrics)],on=join,suffixes=('_left','_right'),validate='one_to_one')
    rows=[]
    for scope,g in [('overall',z)]+[(s,g) for s,g in z.groupby('source')]:
        differences=pd.DataFrame({c:g[c+'_left']-g[c+'_right'] for c in metrics},index=g.index)
        differences['site']=g.site
        if scope=='overall':differences=differences.groupby('site').mean().sort_index()
        else:differences=differences.sort_values('site')
        for c in metrics:
            rows.append({'scope':'overall' if scope=='overall' else 'source','source':'ALL' if scope=='overall' else scope,
                         'contrast':label,'metric':c,'n_sites':len(differences),**describe(differences[c])})
    return pd.DataFrame(rows)
def source_display(frame):
    frame=frame.copy()
    if 'source' in frame:frame['source_display']=frame.source.map(lambda s:DISPLAY.get(s,s))
    return frame
