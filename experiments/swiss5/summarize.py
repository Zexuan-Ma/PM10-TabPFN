"""Tables only, no plots. Seeds are averaged before the site bootstrap."""
import numpy as np,pandas as pd
import common as C
from audit import expected_records

def summarize(root,cfg,tasks,models,quick=False):
    rows=[]
    for p,t,model,seed,mode,phase,pct,sample,k in expected_records(root,cfg,tasks,models,quick):
        if not (p/'done.json').exists():continue
        m=C.read(p/'metrics.json');a=C.read(p/'condition_inputs.json')
        r={'site':t['site'],'source':t['target'],'task_id':t['task_id'],'model':model,'mode':mode,'phase':phase,'model_seed':seed,'sampling_seed':sample,'training_percent':pct,'top_k':k,
          'n_train':m['n_train'],'n_test':m['n_test'],'n_features':len(a['features']),'actually_perturbed':a.get('actually_perturbed',False),'new_nan_cells':a.get('new_nan_cells',0),
          'normalization_denominator':m['normalization_denominator'],'new_model_fits':m['new_model_fits'],'shared_reference':(p/'model_reference.json').exists(),'record_directory':str(p.relative_to(root))}
        for metric in C.METRICS:
            r['test_'+metric]=m['test'][metric];r['train_'+metric]=(m['train_reference'] if phase=='mask' else m['train'])[metric]
            r['delta_'+metric]=m.get('delta',{}).get(metric,0.);r['baseline_'+metric]=m.get('baseline_test',m['test'])[metric]
        rows.append(r)
    raw=pd.DataFrame(rows)
    if raw.empty:C.write(root/'analysis_summary.json',{'available_records':0,'full_results':False});return
    # 100% budget is an explicit reference to full-history model seed42, not ten new fits.
    full=raw[(raw.phase=='baseline')&(raw['mode']=='primary')&(raw.model_seed==42)].copy();full['phase']='budget';full['training_percent']=100;full['sampling_seed']=np.nan;full['new_model_fits']=0;full['shared_reference']=True
    raw=pd.concat([raw,full],ignore_index=True);C.csv(root/'summary/raw_all_records.csv',raw)
    columns=['test_'+m for m in C.METRICS]+['delta_'+m for m in C.METRICS]
    keys=['mode','phase','model','training_percent','top_k']
    task=raw.groupby(keys+['site','source'],as_index=False)[columns].mean()
    site=task.groupby(keys+['site'],as_index=False)[columns].mean()
    C.csv(root/'summary/task_repeat_means.csv',task);C.csv(root/'summary/site_macro.csv',site)
    source=task.groupby(keys+['source'])[columns].agg(['mean','median','count']);source.columns=['_'.join(c) for c in source.columns];C.csv(root/'summary/source_summary.csv',source.reset_index())
    stability=raw[raw.phase!='budget'].groupby(keys+['site','source'])[columns].agg(['mean','median','std','min','max']);stability.columns=['_'.join(c) for c in stability.columns];C.csv(root/'summary/model_seed_stability.csv',stability.reset_index())
    overall=[]
    for key,g in site.groupby(keys):
        r=dict(zip(keys,key));r['n_sites']=len(g);g=g.sort_values('site');ix=np.random.default_rng(cfg['analysis_seed']).integers(0,len(g),size=(cfg['bootstrap_repeats'],len(g)))
        for c in columns:
            v=g[c].to_numpy(float);r[c+'_mean']=float(np.mean(v));r[c+'_median']=float(np.median(v))
            r[c+'_CI_low'],r[c+'_CI_high']=np.quantile(np.mean(v[ix],axis=1),[.025,.975])
        overall.append(r)
    C.csv(root/'summary/overall_site_bootstrap.csv',pd.DataFrame(overall))
    pairs=[]
    for model in models:
        if model=='tabpfn':continue
        a=site[site.model=='tabpfn'];b=site[site.model==model]
        z=a.merge(b,on=['mode','phase','training_percent','top_k','site'],suffixes=('_tabpfn','_other'))
        for key,g in z.groupby(['mode','phase','training_percent','top_k']):
            r=dict(zip(['mode','phase','training_percent','top_k'],key));r.update(comparator=model,n_sites=len(g))
            g=g.sort_values('site');ix=np.random.default_rng(cfg['analysis_seed']).integers(0,len(g),size=(cfg['bootstrap_repeats'],len(g)))
            for c in columns:
                v=(g[c+'_tabpfn']-g[c+'_other']).to_numpy(float);r[c+'_difference_mean']=np.mean(v);r[c+'_difference_CI_low'],r[c+'_difference_CI_high']=np.quantile(v[ix].mean(axis=1),[.025,.975])
            pairs.append(r)
    C.csv(root/'summary/paired_TabPFN_vs_models.csv',pd.DataFrame(pairs))
    # Same finite representation sensitivity: compare primary vs common within each site.
    compare=site[site.phase=='baseline'];a=compare[compare['mode']=='primary'];b=compare[compare['mode']=='common']
    common=a.merge(b,on=['phase','model','training_percent','top_k','site'],suffixes=('_primary','_common'))
    C.csv(root/'summary/common_preprocessing_sensitivity.csv',common)
    for phase in ['baseline','budget','mask']:
        C.csv(root/{'baseline':'experiment_1_baseline','budget':'experiment_2_label_budget','mask':'experiment_3_chemical_mask'}[phase]/'raw_metrics.csv',raw[(raw.phase==phase)&(raw['mode']=='primary')])
    C.csv(root/'sensitivity_common_input/raw_metrics.csv',raw[raw['mode']=='common'])
    C.write(root/'analysis_summary.json',{'available_logical_records':len(raw),'all_models':models,'primary_estimand':'average repeats per task, average available sources within site, equal average of sites; median also reported',
      'bootstrap':'paired site-level bootstrap, never treat tasks/seeds as independent sites','budget_full_reference':'model seed42, shared with experiment1','common_input':'training-only standardization, NaN->0 afterwards, all-species missing indicators; finite-model results shared with primary because their inputs/models are identical',
      'deterministic_models':'Both selected models use all ten model seeds; no deterministic model references','chemistry':'paper fixed list, raw test-only NaN masks, same physical species for all models; each compared to its own seed baseline',
      'interpretation':'retrospective full-period PMF reference labels; no historical-only PMF refit; no permanent reduced-panel retraining; preprocessing is part of model pipeline'})
