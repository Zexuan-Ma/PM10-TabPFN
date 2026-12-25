from common_analysis import *

pred=load(PACK/'02_predictions/experiment1_and3_test_predictions.csv')
den={(t['site'],t['target']):float(DATA.loc[t['train_ids'],t['target']].std(ddof=0)) for t in TASKS}
pred['normalization_denominator']=[den[(a,b)] for a,b in zip(pred.site,pred.source)]
pred['abs_error']=(pred.y_true-pred.y_pred).abs()
pred['normalized_abs_error']=pred.abs_error/pred.normalization_denominator
pred['negative_prediction']=pred.y_pred.lt(0)
pred['negative_reference']=pred.y_true.lt(0)
diagnostics=[]
for scope,frame in [('overall',pred),('source',pred)]:
    keys=['model','k']+(['source'] if scope=='source' else [])
    for key,g in frame.groupby(keys):
        row=dict(zip(keys,key));row.update(scope=scope,source=row.get('source','ALL'),n_prediction_records=len(g),
            n_unique_site_source_test_IDs=len(g.drop_duplicates(['site','source','sample_id'])),
            min_y_pred=g.y_pred.min(),max_y_pred=g.y_pred.max(),min_y_true=g.y_true.min(),max_y_true=g.y_true.max(),
            negative_prediction_percent=100*g.negative_prediction.mean(),negative_reference_percent=100*g.negative_reference.mean(),
            unit='unverified_stored_scale',pooled_quantile_unit='saved_prediction_record_including_seed_repetitions')
        rates=g.groupby(['site','source']).negative_prediction.mean().groupby('site').mean()
        row['site_equal_negative_prediction_percent']=100*rates.mean()
        for value,col in [('absolute_error','abs_error'),('normalized_error','normalized_abs_error')]:
            for q in [50,90,99]:row[f'{value}_P{q}']=float(np.percentile(g[col],q))
            row[value+'_max']=float(g[col].max())
        diagnostics.append(row)
save(source_display(pd.DataFrame(diagnostics)),'04_chemical_diagnostics/prediction_ranges_negative_values_error_tails.csv')

# Effective missingness is defined by finite test inputs actually replaced by NaN.
coverage=[]
rank=read(PACK/'05_protocols/catboost_rf_protocol.json')['identity']['config']['ranking']
for t in TASKS:
    history=DATA.loc[t['train_ids']];test=DATA.loc[t['test_ids']]
    features=[f for f in t['features'] if history[f].notna().any()]
    for k in range(1,6):
        requested=rank[t['target']][:k];present=[f for f in requested if f in features]
        finite=[f for f in present if test[f].notna().any()];new=rank[t['target']][k-1]
        cells=int(test[present].notna().to_numpy().sum()) if present else 0
        step_cells=int(test[new].notna().sum()) if new in features else 0
        coverage.append({'site':t['site'],'source':t['target'],'top_k':k,'new_species':new,
            'new_species_in_model_input':new in features,'new_species_has_observed_test_values':step_cells>0,
            'new_nan_cells_this_step':step_cells,'new_nan_cells_cumulative':cells,
            'cumulative_affected':cells>0,'step_affected':step_cells>0,
            'n_present_columns_requested':len(present),'n_effective_species_lost':len(finite),
            'effective_species_lost':'|'.join(finite),'n_test':len(test)})
coverage=pd.DataFrame(coverage)
observed=RAW[RAW.phase.eq('mask')].groupby(['site','source','top_k']).new_nan_cells.first()
for row in coverage.itertuples():assert observed.loc[(row.site,row.source,row.top_k)]==row.new_nan_cells_cumulative
save(source_display(coverage),'04_chemical_diagnostics/actual_masking_by_site_source_step.csv')
coverage_summary=coverage.groupby(['source','top_k'],as_index=False).agg(n_total=('site','size'),new_species=('new_species','first'),
    n_species_present_in_model_input=('new_species_in_model_input','sum'),
    n_affected_step=('step_affected','sum'),n_affected_cumulative=('cumulative_affected','sum'),
    effective_species_count_min=('n_effective_species_lost','min'),effective_species_count_max=('n_effective_species_lost','max'),
    effective_species_count_mean=('n_effective_species_lost','mean'))
save(source_display(coverage_summary),'04_chemical_diagnostics/actual_masking_coverage_by_source.csv')
summaries=[];contrasts=[]
for (src,k),c in coverage.groupby(['source','top_k']):
    full=MAIN[MAIN.phase.eq('mask')&MAIN.source.eq(src)&MAIN.top_k.eq(k)]
    for selector in ['all_sites','cumulative_affected','step_affected']:
        sites=c.site.tolist() if selector=='all_sites' else c.loc[c[selector],'site'].tolist()
        frame=full[full.site.isin(sites)]
        for model in MODELS:
            g=frame[frame.model.eq(model)].sort_values('site')
            row={'source':src,'top_k':k,'model':model,'subset':selector,'n_total':len(c),'n_in_subset':len(g),
                'n_affected_cumulative':int(c.cumulative_affected.sum()),'n_affected_step':int(c.step_affected.sum()),
                'CI_status':'no_affected_sites' if not len(g) else 'degenerate_single_site' if len(g)==1 else 'pointwise_site_bootstrap'}
            for metric in ['test_nMAE','delta_nMAE']:row.update({metric+'_'+key:value for key,value in describe(g[metric]).items()})
            summaries.append(row)
        for other in MODELS[1:]:
            a=frame[frame.model.eq('tabpfn')].set_index('site').sort_index()
            b=frame[frame.model.eq(other)].set_index('site').sort_index()
            for metric in ['test_nMAE','delta_nMAE']:
                contrasts.append({'source':src,'top_k':k,'subset':selector,'comparison_model':other,'metric':metric,
                    'contrast':'TabPFN-3 minus comparison model','n_total':len(c),'n_sites':len(a),
                    **describe(a[metric]-b[metric])})
summaries=pd.DataFrame(summaries)
save(source_display(summaries),'04_chemical_diagnostics/source_masking_all_and_effective_subset_summaries.csv')
save(source_display(pd.DataFrame(contrasts)),'04_chemical_diagnostics/source_effective_subset_paired_differences.csv')
for selector in ['all_sites','cumulative_affected','step_affected']:
    frame=source_display(summaries[summaries.subset.eq(selector)])
    frame['n_affected_over_total']=frame.n_affected_cumulative.astype(str)+'/'+frame.n_total.astype(str)
    save(frame,f'04_chemical_diagnostics/Fig3_delta_matrix_{selector}.csv')

# Typical cases are selected by a disclosed error ranking, not manually picked.
mask=MAIN[MAIN.phase.eq('mask')]
dust=mask[mask.model.eq('xgboost')&mask.source.eq('Crustal')&mask.top_k.eq(1)].sort_values('delta_nMAE',ascending=False)
save(source_display(dust),'04_chemical_diagnostics/XGBoost_Al_mask_dust_task_ranking.csv')
site5=mask[mask.model.eq('xgboost')&mask.top_k.eq(5)].groupby('site',as_index=False)[['test_nMAE','delta_nMAE']].mean().sort_values('delta_nMAE',ascending=False)
save(site5,'04_chemical_diagnostics/XGBoost_k5_site_ranking.csv')
cases=[('dust_Al_k1',r.site,'Crustal',1) for r in dust.head(2).itertuples()]
for row in site5.head(2).itertuples():
    g=mask[mask.model.eq('xgboost')&mask.top_k.eq(5)&mask.site.eq(row.site)].sort_values('delta_nMAE',ascending=False)
    cases.append(('overall_k5_worst_site',row.site,g.source.iloc[0],5))
case_rows=[]
for reason,site,src,k in cases:
    g=pred[pred.site.eq(site)&pred.source.eq(src)&pred.k.eq(k)]
    for model,v in g.groupby('model'):
        metric=mask[mask.site.eq(site)&mask.source.eq(src)&mask.top_k.eq(k)&mask.model.eq(model)].iloc[0]
        case_rows.append({'selection_rule':reason,'site':site,'source':src,'k':k,'model':model,
            'n_unique_test_samples':v.sample_id.nunique(),'n_seed_predictions':len(v),
            'true_min':v.y_true.min(),'true_max':v.y_true.max(),'prediction_min':v.y_pred.min(),'prediction_max':v.y_pred.max(),
            'negative_prediction_percent':100*v.negative_prediction.mean(),'nMAE':metric.test_nMAE,'delta_nMAE':metric.delta_nMAE,
            'abs_error_P50':v.abs_error.quantile(.5),'abs_error_P99':v.abs_error.quantile(.99),
            'max_normalized_abs_error':v.normalized_abs_error.max(),'unit':'unverified_stored_scale'})
save(source_display(pd.DataFrame(case_rows)),'04_chemical_diagnostics/typical_failure_cases_true_vs_predicted_ranges.csv')

sensitivities=[];excluded=[]
for case,src,k in [('dust_Al_k1','Crustal',1),('overall_k5',None,5)]:
    subset=pred[pred.k.isin([0,k]) & (pred.source.eq(src) if src else True)].copy()
    original_xgb=subset[subset.model.eq('xgboost')&subset.k.eq(k)]
    unique=original_xgb.groupby(['site','source','sample_id'],as_index=False).normalized_abs_error.mean()
    cut=float(unique.normalized_abs_error.quantile(.99))
    bad=unique[unique.normalized_abs_error.gt(cut)]
    badkeys=set(map(tuple,bad[['site','source','sample_id']].to_numpy()))
    for row in bad.itertuples():excluded.append({'scenario':case,'rule':'XGBoost unique-test-ID mean normalized error > P99',
        'site':row.site,'source':row.source,'sample_id':row.sample_id,'normalized_error':row.normalized_abs_error,'P99_cutoff':cut})
    original_task=mask[mask.model.eq('xgboost')&mask.top_k.eq(k)&(mask.source.eq(src) if src else True)]
    worst_sites=original_task.groupby('site').delta_nMAE.mean().sort_values(ascending=False).index.tolist()
    rules=[('no_exclusion',set(),set()),('exclude_P99_XGB_error_same_samples_all_models',badkeys,set()),
           ('omit_worst1_XGB_site_all_models',set(),set(worst_sites[:1])),
           ('omit_worst2_XGB_sites_all_models',set(),set(worst_sites[:2]))]
    keys=pd.Series(list(map(tuple,subset[['site','source','sample_id']].to_numpy())),index=subset.index)
    for rule,bad_ids,bad_sites in rules:
        kept=subset[~keys.isin(bad_ids)&~subset.site.isin(bad_sites)]
        a=kept.groupby(['site','source','model','seed','k'],as_index=False).normalized_abs_error.mean()
        a=a[a.k.eq(k)].merge(a[a.k.eq(0)],on=['site','source','model','seed'],suffixes=('_masked','_baseline'),validate='one_to_one')
        a['delta']=a.normalized_abs_error_masked-a.normalized_abs_error_baseline
        tm=a.groupby(['site','source','model'],as_index=False)[['normalized_abs_error_masked','delta']].mean()
        for model,g in tm.groupby('model'):
            sm=g.groupby('site')[['normalized_abs_error_masked','delta']].mean()
            sensitivities.append({'scenario':case,'rule':rule,'model':model,'P99_cutoff':cut if bad_ids else np.nan,
                'n_excluded_unique_test_IDs':len(bad_ids),'excluded_sites':'|'.join(sorted(bad_sites)),
                'n_retained_tasks':len(g),'n_retained_sites':len(sm),'task_median_delta_nMAE':g.delta.median(),
                'site_median_delta_nMAE':sm.delta.median(),'site_mean_delta_nMAE':sm.delta.mean(),
                'task_median_nMAE':g.normalized_abs_error_masked.median(),'site_mean_nMAE':sm.normalized_abs_error_masked.mean(),
                'interpretation':'post-hoc diagnostic sensitivity only; common exclusions and matched baseline samples; no primary data removed'})
save(pd.DataFrame(sensitivities),'04_chemical_diagnostics/outlier_sensitivity_paired_samples_and_sites.csv')
save(source_display(pd.DataFrame(excluded)),'04_chemical_diagnostics/P99_diagnostic_excluded_test_IDs.csv')
print('Block 4 completed.',flush=True)
print('Pooled negative percentages',pd.DataFrame(diagnostics).query("scope=='overall'")[['model','k','negative_prediction_percent','min_y_pred','normalized_error_P99']].round(5).to_dict('records'),flush=True)
