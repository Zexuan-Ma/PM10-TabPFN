from common_analysis import *

# 1. Harmonized endpoints, with original values retained in a separate audit table.
save(source_display(MAIN),'01_core_tables/harmonized_task_metrics.csv')
save(source_display(ORIGINAL),'01_core_tables/original_task_metrics_unchanged.csv')
comparisons=[]
for model in MODELS:
    old=ORIGINAL[ORIGINAL.phase.eq('budget')&ORIGINAL.training_percent.eq(100)&ORIGINAL.model.eq(model)]
    new=BASE[BASE.model.eq(model)]
    p=paired(old,new,tuple('test_'+m for m in METRICS),'seed42_minus_ten_seed_mean');p['model']=model;comparisons.append(p)
save(pd.concat(comparisons,ignore_index=True),'01_core_tables/100pct_seed42_minus_tenseed_paired_differences.csv')
endpoint=ORIGINAL[ORIGINAL.phase.eq('budget')&ORIGINAL.training_percent.eq(100)].merge(
    BASE,on=['site','source','model'],suffixes=('_seed42','_mean10'))
save(source_display(endpoint),'01_core_tables/100pct_seed42_vs_tenseed_task_values.csv')
save(scopes(BASE,['model']),'01_core_tables/E1_four_model_mean_median_IQR_CI.csv')
e1pairs=[]
for other in MODELS[1:]:
    z=paired(BASE[BASE.model.eq('tabpfn')],BASE[BASE.model.eq(other)],tuple('test_'+m for m in METRICS),'tabpfn_minus_'+other)
    z['comparison_model']=other;e1pairs.append(z)
save(pd.concat(e1pairs,ignore_index=True),'01_core_tables/E1_paired_differences_all_metrics.csv')
budget=MAIN[MAIN.phase.eq('budget')]
save(scopes(budget,['model','training_percent']),'01_core_tables/E2_four_model_summary.csv')
cross=[]
for other in MODELS[1:]:
    z=paired(budget[budget.model.eq('tabpfn')&budget.training_percent.eq(30)],
             BASE[BASE.model.eq(other)],tuple('test_'+m for m in METRICS),'tabpfn_30pct_minus_'+other+'_full_tenseed')
    z['comparison_model']=other;cross.append(z)
save(pd.concat(cross,ignore_index=True),'01_core_tables/E2_TabPFN30_vs_full_competitors.csv')
mask=pd.concat([BASE.assign(phase='mask',top_k=0),MAIN[MAIN.phase.eq('mask')]],ignore_index=True)
save(scopes(mask,['model','top_k']),'01_core_tables/E3_four_model_summary.csv')
cp=[]
for other in MODELS[1:]:
    z=paired(mask[mask.model.eq('tabpfn')&mask.top_k.eq(5)],mask[mask.model.eq(other)&mask.top_k.eq(5)],
             ('test_nMAE','delta_nMAE'),'tabpfn_minus_'+other)
    z['comparison_model']=other;cp.append(z)
save(pd.concat(cp,ignore_index=True),'01_core_tables/E3_k5_paired_nMAE_and_delta.csv')
print('Block 1 completed.',flush=True)

# 2. Site metadata and contribution-level train/test distribution shifts.
registry=load(WS/'inputs/all_21_site_characteristics.csv').set_index('Site')
assert set(DATA.Site.unique())==set(registry[registry.Country.ne('France')].index)
site_rows=[];diagnoses=[]
for site, group in DATA.groupby('Site'):
    ts=[t for t in TASKS if t['site']==site];t=ts[0]
    assert all(x['train_ids']==t['train_ids'] and x['test_ids']==t['test_ids'] for x in ts)
    train_dates=DATA.loc[t['train_ids'],'parsed_date'];test_dates=DATA.loc[t['test_ids'],'parsed_date']
    row={'site':site,'country':registry.loc[site,'Country'],'city':registry.loc[site,'City'],
         'n_total':len(group),'n_train':len(t['train_ids']),'n_test':len(t['test_ids']),
         'train_start':str(train_dates.min().date()),'train_end':str(train_dates.max().date()),
         'test_start':str(test_dates.min().date()),'test_end':str(test_dates.max().date()),
         'train_start_month':train_dates.min().strftime('%Y-%m'),'train_end_month':train_dates.max().strftime('%Y-%m'),
         'test_start_month':test_dates.min().strftime('%Y-%m'),'test_end_month':test_dates.max().strftime('%Y-%m'),
         'n_sources':len(ts),'MAE_unit':'unverified_stored_scale'}
    for model,g in BASE[BASE.site.eq(site)].groupby('model'):
        for m in ['nMAE','R2','MAE']:row[model+'_'+m]=float(g['test_'+m].mean())
    site_rows.append(row)
for t in TASKS:
    hist=DATA.loc[t['train_ids']];test=DATA.loc[t['test_ids']]
    features=[f for f in t['features'] if hist[f].notna().any()]
    yt=hist[t['target']].to_numpy(float);yv=test[t['target']].to_numpy(float)
    mu,sd=float(yt.mean()),float(yt.std(ddof=0));vm,vs=float(yv.mean()),float(yv.std(ddof=0))
    row={'site':t['site'],'source':t['target'],'n_train':len(hist),'n_test':len(test),'n_model_features':len(features),
         'input_missing_fraction_train':float(hist[features].isna().to_numpy().mean()),
         'input_missing_fraction_test':float(test[features].isna().to_numpy().mean()),
         'input_missing_fraction_all':float(pd.concat([hist,test])[features].isna().to_numpy().mean()),
         'train_target_mean':mu,'train_target_SD_ddof0':sd,'test_target_mean':vm,'test_target_SD_ddof0':vs,
         'test_minus_train_mean':vm-mu,'mean_shift_over_train_SD':(vm-mu)/sd,
         'mean_change_percent':100*(vm-mu)/mu if mu!=0 else np.nan,'SD_ratio_test_over_train':vs/sd,
         'SD_change_percent':100*(vs-sd)/sd,'target_unit':'unverified_stored_scale',
         'interpretation':'contribution-level distribution shift; not proof of source-profile drift'}
    for model,g in BASE[BASE.site.eq(t['site'])&BASE.source.eq(t['target'])].groupby('model'):
        for m in METRICS:row[model+'_'+m]=float(g['test_'+m].iloc[0])
    diagnoses.append(row)
save(pd.DataFrame(site_rows),'02_site_variation/E1_sixteen_site_details.csv')
diag=source_display(pd.DataFrame(diagnoses)).sort_values('tabpfn_nMAE',ascending=False)
diag.insert(0,'TabPFN_error_rank',np.arange(1,len(diag)+1))
save(diag,'02_site_variation/all_86_task_distribution_diagnostics.csv')
save(diag.head(10),'02_site_variation/worst10_TabPFN_tasks.csv')
decomp=BASE.copy();decomp['n_sources_at_site']=decomp.groupby(['site','model']).source.transform('size')
decomp['contribution_to_site_mean_nMAE']=decomp.test_nMAE/decomp.n_sources_at_site
save(source_display(decomp),'02_site_variation/site_mean_error_decomposition.csv')
small=pd.concat([BASE,budget,mask],ignore_index=True)
small=small[small.source.isin(['Industrial','Sea-salt'])]
save(source_display(small),'02_site_variation/Industrial_SeaSalt_by_site_all_conditions.csv')
loso=[]
for key,g in small.groupby(['phase','model','training_percent','top_k','source']):
    for omitted in sorted(g.site.unique()):
        remaining=g[g.site.ne(omitted)]
        loso.append({**dict(zip(['phase','model','training_percent','top_k','source'],key)),
            'omitted_site':omitted,'n_original_sites':len(g),'n_retained_sites':len(remaining),
            'nMAE_mean':remaining.test_nMAE.mean(),'nMAE_median':remaining.test_nMAE.median(),
            'delta_nMAE_mean':remaining.delta_nMAE.mean(),'delta_nMAE_median':remaining.delta_nMAE.median(),
            'definition':'leave-one-site-out aggregation only; no model retraining'})
loso=pd.DataFrame(loso);save(source_display(loso),'02_site_variation/LOSO_aggregation_each_omitted_site.csv')
losos=loso.groupby(['phase','model','training_percent','top_k','source'],as_index=False).agg(
    n_sites=('n_original_sites','first'),LOSO_nMAE_mean_min=('nMAE_mean','min'),LOSO_nMAE_mean_max=('nMAE_mean','max'),
    LOSO_delta_nMAE_mean_min=('delta_nMAE_mean','min'),LOSO_delta_nMAE_mean_max=('delta_nMAE_mean','max'))
save(source_display(losos),'02_site_variation/LOSO_aggregation_min_max.csv')
print('Block 2 completed.',flush=True)

# 3. The cutoffs were supplied by the user, not inferred from model benchmarks.
criteria={'strict_015':lambda g:g.test_nMAE.le(.15),'main_020':lambda g:g.test_nMAE.le(.20),
          'lenient_025':lambda g:g.test_nMAE.le(.25),
          'joint_020_R2075':lambda g:g.test_nMAE.le(.20)&g.test_R2.ge(.75)}
pass_rows=[];threshold_summary=[]
for (model,pct,src),g in budget.groupby(['model','training_percent','source']):
    row={'model':model,'training_percent':pct,'source':src,'n_sites':len(g),
         'mean_nMAE':g.test_nMAE.mean(),'median_nMAE':g.test_nMAE.median(),
         'q25_nMAE':g.test_nMAE.quantile(.25),'q75_nMAE':g.test_nMAE.quantile(.75),
         'IQR_nMAE':g.test_nMAE.quantile(.75)-g.test_nMAE.quantile(.25),
         'mean_MAE_raw':g.test_MAE.mean(),'median_MAE_raw':g.test_MAE.median(),
         'MAE_unit':'unverified_stored_scale','threshold_origin':'user-specified exploratory evaluation criteria'}
    for criterion,func in criteria.items():
        flags=func(g);row[criterion+'_n_pass']=int(flags.sum());row[criterion+'_fraction_pass']=float(flags.mean())
        for site,ok in zip(g.site,flags):pass_rows.append({'model':model,'training_percent':pct,'source':src,'site':site,'criterion':criterion,'pass':bool(ok)})
    threshold_summary.append(row)
threshold_summary=pd.DataFrame(threshold_summary);pass_rows=pd.DataFrame(pass_rows)
save(source_display(threshold_summary),'03_label_thresholds/source_threshold_attainment.csv')
save(source_display(pass_rows),'03_label_thresholds/task_threshold_pass_flags.csv')
lowest=[]
for (model,src),g in threshold_summary.groupby(['model','source']):
    for cutoff in [.15,.20,.25]:
        qualified=g[g.mean_nMAE.le(cutoff)].sort_values('training_percent')
        pct=int(qualified.training_percent.iloc[0]) if len(qualified) else None
        sizes=[int(np.ceil(len(t['train_ids'])*pct/100)) for t in TASKS if t['target']==src] if pct else []
        lowest.append({'model':model,'source':src,'source_mean_nMAE_cutoff':cutoff,
            'lowest_tested_fraction_where_source_mean_passes':pct,
            'n_training_min_at_fraction':min(sizes) if sizes else np.nan,'n_training_max_at_fraction':max(sizes) if sizes else np.nan,
            'all_sites_pass_at_that_fraction':bool((qualified.iloc[0]['main_020_n_pass']==qualified.iloc[0]['n_sites'])) if pct and cutoff==.20 else None,
            'status':'reached' if pct else 'not_reached_in_tested_fractions'})
save(source_display(pd.DataFrame(lowest)),'03_label_thresholds/source_lowest_tested_fractions.csv')
task_low=[]
for (model,src,site,criterion),g in pass_rows.groupby(['model','source','site','criterion']):
    qs=g[g['pass']].sort_values('training_percent');pct=int(qs.training_percent.iloc[0]) if len(qs) else None
    n=len(TASKMAP[(site,src)]['train_ids'])
    task_low.append({'model':model,'source':src,'site':site,'criterion':criterion,'lowest_tested_fraction':pct,
                     'n_training_at_fraction':int(np.ceil(n*pct/100)) if pct else np.nan,
                     'status':'reached' if pct else 'not_reached_in_tested_fractions'})
save(source_display(pd.DataFrame(task_low)),'03_label_thresholds/task_lowest_tested_fractions.csv')
fail30=budget[budget.model.eq('tabpfn')&budget.training_percent.eq(30)&budget.test_nMAE.gt(.20)]
save(source_display(fail30),'03_label_thresholds/TabPFN30_failed_site_source_tasks.csv')
save(source_display(threshold_summary[threshold_summary.model.eq('tabpfn')&threshold_summary.training_percent.eq(30)&threshold_summary.mean_nMAE.gt(.2)]),
     '03_label_thresholds/TabPFN30_sources_above_main_mean_threshold.csv')
overall_threshold=[]
for (model,pct),g in budget.groupby(['model','training_percent']):
    site=g.groupby('site')[['test_nMAE','test_R2']].mean().reset_index()
    overall_threshold.append({'model':model,'training_percent':pct,'site_equal_mean_nMAE':site.test_nMAE.mean(),
        'n_sites':len(site),'n_sites_site_mean_nMAE_le020':int(site.test_nMAE.le(.2).sum()),
        'n_tasks':len(g),'n_tasks_nMAE_le020':int(g.test_nMAE.le(.2).sum()),
        'n_tasks_joint_pass':int((g.test_nMAE.le(.2)&g.test_R2.ge(.75)).sum())})
save(pd.DataFrame(overall_threshold),'03_label_thresholds/overall_threshold_counts.csv')

def seasons(months):return sorted({('DJF' if m in [12,1,2] else 'MAM' if m in [3,4,5] else 'JJA' if m in [6,7,8] else 'SON') for m in months})
season_rows=[]
for t in TASKS:
    hist=DATA.loc[t['train_ids'],'parsed_date'];test=DATA.loc[t['test_ids'],'parsed_date']
    hm=sorted(hist.dt.month.unique());hs=seasons(hm);tm=sorted(test.dt.month.unique());ts=seasons(tm)
    for pct in [10,30,50]:
        for seed in range(42,52):
            ids=LOOKUP[(t['task_id'],pct,seed)];dates=DATA.loc[ids,'parsed_date'];months=sorted(dates.dt.month.unique());ss=seasons(months)
            season_rows.append({'site':t['site'],'source':t['target'],'training_percent':pct,'sampling_seed':seed,
                'n_retained':len(ids),'n_months_of_year':len(months),'months_of_year':'|'.join(map(str,months)),
                'n_calendar_year_months':dates.dt.to_period('M').nunique(),'n_seasons':len(ss),'seasons':'|'.join(ss),
                'full_history_months_of_year':len(hm),'full_history_seasons':len(hs),
                'fraction_available_history_months_covered':len(months)/len(hm),
                'test_months_of_year':'|'.join(map(str,tm)),'test_seasons':'|'.join(ts),'test_n_seasons':len(ts),
                'n_test_seasons_also_in_selected_history':len(set(ts)&set(ss))})
season_detail=pd.DataFrame(season_rows)
save(source_display(season_detail),'03_label_thresholds/season_coverage_by_task_sampling_seed.csv')
# Site rows are deduplicated only after verifying that all sources use identical sampling IDs.
for site in sorted(DATA.Site.unique()):
    ts=[t for t in TASKS if t['site']==site]
    for pct in [10,30,50]:
        for seed in range(42,52):assert len({tuple(LOOKUP[(t['task_id'],pct,seed)]) for t in ts})==1
site_season=season_detail.drop_duplicates(['site','training_percent','sampling_seed']).drop(columns='source')
save(site_season,'03_label_thresholds/season_coverage_by_site_sampling_seed.csv')
season_summary=site_season.groupby(['site','training_percent'],as_index=False).agg(
    n_sampling_repeats=('sampling_seed','size'),n_retained=('n_retained','first'),
    month_of_year_count_mean=('n_months_of_year','mean'),month_of_year_count_min=('n_months_of_year','min'),month_of_year_count_max=('n_months_of_year','max'),
    season_count_mean=('n_seasons','mean'),season_count_min=('n_seasons','min'),season_count_max=('n_seasons','max'),
    fraction_available_history_months_covered_mean=('fraction_available_history_months_covered','mean'),
    test_seasons=('test_seasons','first'),test_months=('test_months_of_year','first'),test_n_seasons=('test_n_seasons','first'),
    test_seasons_also_in_selected_history_mean=('n_test_seasons_also_in_selected_history','mean'))
season_summary['month_denominator']=12;season_summary['season_denominator']=4
save(season_summary,'03_label_thresholds/season_coverage_site_summary.csv')
print('Block 3 completed.',flush=True)
print('TabPFN main threshold source fractions',pd.DataFrame(lowest).query("model=='tabpfn' and source_mean_nMAE_cutoff==0.2").to_dict('records'),flush=True)
