"""Aggregate repetitions first, then use monitoring sites as bootstrap units."""
from itertools import combinations
import numpy as np,pandas as pd
import common as C
from audit import expected_records

KEYS=['mode','phase','model','training_percent','top_k']
COLS=['test_'+m for m in C.METRICS]+['delta_'+m for m in C.METRICS]

def collect(root,cfg,tasks,models,quick):
    rows=[]
    for p,t,model,seed,mode,phase,pct,sample,k in expected_records(root,cfg,tasks,models,quick):
        if not (p/'done.json').exists():continue
        m=C.read(p/'metrics.json');a=C.read(p/'condition_inputs.json')
        r={'site':t['site'],'source':t['target'],'task_id':t['task_id'],'model':model,'mode':mode,
            'phase':phase,'model_seed':seed,'sampling_seed':sample,'training_percent':pct,'top_k':k,
            'n_train':m['n_train'],'n_test':m['n_test'],'n_features':len(a['features']),
            'actually_perturbed':a.get('actually_perturbed',False),'new_nan_cells':a.get('new_nan_cells',0),
            'normalization_denominator':m['normalization_denominator'],'new_model_fits':m['new_model_fits'],
            'shared_reference':False,'record_directory':str(p.relative_to(root))}
        for metric in C.METRICS:
            r['test_'+metric]=m['test'][metric]
            r['train_'+metric]=(m['train_reference'] if phase=='mask' else m['train'])[metric]
            r['delta_'+metric]=m.get('delta',{}).get(metric,0.)
            r['baseline_'+metric]=m.get('baseline_test',m['test'])[metric]
        rows.append(r)
    raw=pd.DataFrame(rows)
    if raw.empty:return raw
    full=raw[raw.phase.eq('baseline')&raw.model_seed.eq(42)].copy()
    full['phase']='budget';full['training_percent']=100;full['sampling_seed']=np.nan
    full['new_model_fits']=0;full['shared_reference']=True
    return pd.concat([raw,full],ignore_index=True)

def bootstrap_tables(task,folder,cfg):
    site=task.groupby(KEYS+['site'],as_index=False)[COLS].mean()
    C.csv(folder/'site_macro.csv',site)
    overall=[];source=[]
    # Sorted, identical site draws are reused across models and conditions.
    for key,g in site.groupby(KEYS):
        g=g.sort_values('site');rng=np.random.default_rng(cfg['analysis_seed'])
        ix=rng.integers(0,len(g),size=(cfg['bootstrap_repeats'],len(g)))
        row={**dict(zip(KEYS,key)),'n_sites':len(g)}
        for c in COLS:
            v=g[c].to_numpy(float);samples=np.nanmean(v[ix],axis=1)
            row[c+'_mean']=float(np.nanmean(v));row[c+'_median']=float(np.nanmedian(v))
            row[c+'_CI_low'],row[c+'_CI_high']=np.nanpercentile(samples,[2.5,97.5])
        overall.append(row)
    for key,g in task.groupby(KEYS+['source']):
        g=g.sort_values('site');rng=np.random.default_rng(cfg['analysis_seed'])
        ix=rng.integers(0,len(g),size=(cfg['bootstrap_repeats'],len(g)))
        row={**dict(zip(KEYS+['source'],key)),'n_sites':len(g)}
        for c in COLS:
            v=g[c].to_numpy(float);samples=np.nanmean(v[ix],axis=1)
            row[c+'_mean']=float(np.nanmean(v));row[c+'_median']=float(np.nanmedian(v))
            row[c+'_CI_low'],row[c+'_CI_high']=np.nanpercentile(samples,[2.5,97.5])
        source.append(row)
    C.csv(folder/'overall_site_bootstrap.csv',pd.DataFrame(overall))
    C.csv(folder/'source_site_bootstrap.csv',pd.DataFrame(source))
    pairs=[];join=['mode','phase','training_percent','top_k','site']
    order=[m for m in ['tabpfn','xgboost','catboost','rf'] if m in set(site.model)]
    for left,right in combinations(order,2):
        z=site[site.model.eq(left)].merge(site[site.model.eq(right)],on=join,suffixes=('_left','_right'))
        for key,g in z.groupby(join[:-1]):
            g=g.sort_values('site');rng=np.random.default_rng(cfg['analysis_seed'])
            ix=rng.integers(0,len(g),size=(cfg['bootstrap_repeats'],len(g)))
            row={**dict(zip(join[:-1],key)),'model_left':left,'model_right':right,'n_sites':len(g)}
            for c in COLS:
                v=(g[c+'_left']-g[c+'_right']).to_numpy(float)
                row[c+'_difference_mean']=np.nanmean(v)
                row[c+'_difference_CI_low'],row[c+'_difference_CI_high']=np.nanpercentile(np.nanmean(v[ix],axis=1),[2.5,97.5])
            pairs.append(row)
    C.csv(folder/'paired_model_differences.csv',pd.DataFrame(pairs))

def summarize(root,cfg,tasks,models,quick=False):
    raw=collect(root,cfg,tasks,models,quick)
    if raw.empty:return
    C.csv(root/'summary/raw_all_records.csv',raw)
    task=raw.groupby(KEYS+['site','source'],as_index=False)[COLS].mean()
    C.csv(root/'summary/task_repeat_means.csv',task)
    bootstrap_tables(task,root/'summary',cfg)
    for phase,branch in [('baseline','experiment_1_baseline'),('budget','experiment_2_label_budget'),('mask','experiment_3_chemical_mask')]:
        C.csv(root/branch/'raw_metrics.csv',raw[raw.phase.eq(phase)])
    selections=[]
    for p in (root/'tuning').glob('**/selected.json'):
        selected=C.read(p);identity=C.read(p.parent/'identity.json')
        selections.append({'directory':str(p.parent.relative_to(root)),'model':identity['model'],
            'n_training':len(identity['ids']),**selected,'params':__import__('json').dumps(selected['params'],sort_keys=True)})
    C.csv(root/'summary/tuning_selections.csv',pd.DataFrame(selections))
    report={'new_models':models,'available_logical_records':len(raw),'scope':'quick_smoke' if quick else 'scientific_full_or_partial',
        'overall_mean':'average repetitions within task; average available sources within site; equally weight sites',
        'source_mean':'average repetitions within task; equally weight available monitoring sites',
        'bootstrap':'5,000 paired cluster resamples of monitoring sites; same sorted site draws across models/conditions',
        'masking':'fixed historical models; raw test-only whole-column NaN masks; no reduced-panel retraining',
        'units':'unverified stored PMF-reference scale; no clipping, zero-fill or unit conversion',
        'old_models':'archived results only; not trained again in this package'}
    expected=(len(tasks)*len(models)*(len(cfg['seeds'])*6+4*len(cfg['seeds'])+1))
    if not quick and len(tasks)==86 and len(raw)==expected:
        reference=pd.read_csv(C.HERE/'reference_results/tabpfn_xgboost_primary.csv.gz',float_precision='round_trip')
        C.need(set(reference.model)=={'tabpfn','xgboost'},'Wrong archived reference models')
        old=reference.groupby(KEYS+['site','source'],as_index=False)[COLS].mean()
        combined=pd.concat([old,task],ignore_index=True)
        C.need(not combined.duplicated(KEYS+['site','source']).any(),'Duplicate model/task condition in comparison')
        C.csv(root/'comparison_four_models/task_repeat_means.csv',combined)
        bootstrap_tables(combined,root/'comparison_four_models',cfg)
        report['four_model_comparison']='complete; archived reference metrics joined by original site/source/condition; package/data hashes retained'
    else:report['four_model_comparison']='not generated from incomplete or smoke-test new-model results'
    C.write(root/'analysis_summary.json',report)
