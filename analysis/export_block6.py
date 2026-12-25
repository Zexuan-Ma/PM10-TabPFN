from common_analysis import *
from model_locations import location,MODULES
import hashlib
from sklearn.model_selection import TimeSeriesSplit

full_protocol=read(PACK/'05_protocols/catboost_rf_protocol.json')
cfg=full_protocol['identity']['config']
legacy=read(PACK/'05_protocols/legacy_budget_original_protocol.json')
swiss=read(PACK/'05_protocols/swiss_original_protocol.json')
remaining=read(PACK/'05_protocols/remaining3_protocol.json')
versions=[]
for name,p in [('legacy_label_budget',legacy),('legacy_seed_stability',read(PACK/'05_protocols/legacy_10seed_original_protocol.json')),
                ('swiss5',swiss),('remaining3',remaining),('catboost_rf_16sites',full_protocol)]:
    env=p['identity']['environment']
    for package,version in env['packages'].items():versions.append({'batch':name,'package':package,'version':version,
        'python':env.get('python'),'GPU':env.get('gpu','CPU'),'CUDA':env.get('torch_cuda',env.get('cuda'))})
save(pd.DataFrame(versions),'06_methods_metadata/software_versions_by_training_batch.csv')
checkpoint=WS/'inputs/weights/tabpfn-v3-regressor-v3_default.ckpt'
digest=hashlib.sha256(checkpoint.read_bytes()).hexdigest()
assert digest==legacy['config']['checkpoint_sha256']
save(pd.DataFrame([{'filename':checkpoint.name,'SHA256':digest,'bytes':checkpoint.stat().st_size,
                   'pretrained_model_version':'TabPFN-3','recorded_python_package_version':'tabpfn 8.1.0'}]),'06_methods_metadata/TabPFN_checkpoint_fingerprint.csv')

candidates={'xgboost':read(INPUT/'xgboost_candidates_32.json'),**{m:cfg['candidates'][m] for m in ['catboost','rf']}}
candidate_rows=[];space=[]
for model,values in candidates.items():
    for i,p in enumerate(values):candidate_rows.append({'model':model,'candidate_index_0_based':i,'parameters_json':json.dumps(p,sort_keys=True),**p})
    for name in sorted({key for p in values for key in p}):
        v=sorted({json.dumps(p.get(name,'DEFAULT')) for p in values})
        space.append({'model':model,'parameter':name,'values_occurring_in_fixed_candidates':'|'.join(v),
                      'candidate_count':32,'search_design':'fixed list, not a Cartesian grid'})
save(pd.DataFrame(candidate_rows),'06_methods_metadata/all_tree_model_32_candidate_configurations.csv')
save(pd.DataFrame(space),'06_methods_metadata/tree_model_search_space_values.csv')
best=[];availability=[]
baseline42=RAW[RAW.phase.eq('baseline')&RAW.model_seed.eq(42)]
for row in baseline42.to_dict('records'):
    root,layout=location(row);model=row['model']
    # New fitted binaries were intentionally excluded from the download; their
    # selected configuration and metadata were retained and can still be read.
    meta=read(root/'metrics.json')
    model_config=read(root/'model_config.json') if (root/'model_config.json').exists() else {}
    if model=='tabpfn':params=model_config.get('params',legacy['config']['tabpfn']);search_count=0
    else:
        params=meta.get('selected_params') or meta.get('selection',{}).get('params') or model_config.get('params')
        assert params and params in candidates[model],(model,row['site'],row['source'])
        search_count=32
    best.append({'site':row['site'],'source':row['source'],'model':model,'n_training_full':int(row['n_train']),
        'n_test':int(row['n_test']),'candidate_count':search_count,'cv_folds':3 if search_count else 0,
        'selected_params_json':json.dumps(params,sort_keys=True),'fit_seeds':'42–51; fixed selected full-history settings',
        'source_metrics_file':str(root/'metrics.json'),**params})
for row in RAW[(RAW.phase.eq('baseline'))|(RAW.phase.eq('budget')&RAW.training_percent.eq(30))].to_dict('records'):
    root,layout=location(row);name='model.tabpfn_fit' if row['model']=='tabpfn' else 'model.ubj' if layout=='legacy' else 'model.joblib'
    availability.append({'site':row['site'],'source':row['source'],'model':row['model'],'phase':row['phase'],
        'model_seed':row['model_seed'],'sampling_seed':row['sampling_seed'],'training_percent':row['training_percent'],
        'model_path':str(root/name),'model_file_available_locally':(root/name).is_file()})
best=pd.DataFrame(best);assert len(best)==344
save(source_display(best),'06_methods_metadata/full_history_best_hyperparameters_344_model_tasks.csv')
save(source_display(pd.DataFrame(availability)),'05_new_inference/saved_model_availability.csv')

folds=[]
for a in ASSIGN:
    t=next(t for t in TASKS if t['task_id']==a['task_id'])
    ids=a['train_ids'];dates=DATA.loc[ids,'parsed_date'].dt.normalize().to_numpy();unique=np.sort(np.unique(dates))
    assert len(unique)>=4
    for fold,(train,valid) in enumerate(TimeSeriesSplit(n_splits=3).split(unique),1):
        ti=np.flatnonzero(np.isin(dates,unique[train]));vi=np.flatnonzero(np.isin(dates,unique[valid]))
        assert dates[ti].max()<dates[vi].min()
        folds.append({'site':t['site'],'source':t['target'],'task_id':t['task_id'],'training_percent':a['nominal_train_percent'],
            'sampling_seed':a['sampling_seed'],'fold':fold,'n_selected_history':len(ids),
            'n_train_fold':len(ti),'n_validation_fold':len(vi),'n_distinct_dates_history':len(unique),
            'train_start':str(pd.Timestamp(dates[ti].min()).date()),'train_end':str(pd.Timestamp(dates[ti].max()).date()),
            'validation_start':str(pd.Timestamp(dates[vi].min()).date()),'validation_end':str(pd.Timestamp(dates[vi].max()).date()),
            'same_day_train_validation_overlap':False})
folds=pd.DataFrame(folds);assert len(folds)==10578
save(source_display(folds),'06_methods_metadata/temporal_CV_fold_sizes_all_10578_folds.csv')
small=folds[folds.training_percent.eq(10)].groupby(['site','source'],as_index=False).agg(
    n_history_selected_min=('n_selected_history','min'),n_history_selected_max=('n_selected_history','max'),
    minimum_fold_training_rows=('n_train_fold','min'),minimum_fold_validation_rows=('n_validation_fold','min'),
    minimum_distinct_selected_dates=('n_distinct_dates_history','min'))
save(source_display(small),'06_methods_metadata/10pct_task_and_CV_minimum_sample_sizes.csv')

# Empirical seed variability at fixed ensemble size 8. This is not an
# ensemble-size ablation and must not be used to infer its causal effect.
pred=load(PACK/'02_predictions/experiment1_and3_test_predictions.csv');pred=pred[pred.k.eq(0)]
samplevar=pred.groupby(['model','site','source','sample_id'],as_index=False).agg(n_seeds=('seed','nunique'),
    prediction_SD_ddof1=('y_pred','std'),prediction_min=('y_pred','min'),prediction_max=('y_pred','max'))
assert samplevar.n_seeds.eq(10).all()
samplevar['historical_target_SD']=[float(DATA.loc[TASKMAP[(s,r)]['train_ids'],r].std(ddof=0)) for s,r in zip(samplevar.site,samplevar.source)]
samplevar['prediction_SD_over_history_target_SD']=samplevar.prediction_SD_ddof1/samplevar.historical_target_SD
save(source_display(samplevar),'06_methods_metadata/baseline_prediction_variability_across_10_model_seeds.csv')
v=samplevar.groupby(['model','site','source'],as_index=False).agg(
    mean_prediction_SD=('prediction_SD_ddof1','mean'),median_prediction_SD=('prediction_SD_ddof1','median'),
    mean_normalized_prediction_SD=('prediction_SD_over_history_target_SD','mean'),
    max_normalized_prediction_SD=('prediction_SD_over_history_target_SD','max'),
    fraction_test_IDs_identical_across_seeds=('prediction_SD_ddof1',lambda x:x.eq(0).mean()))
scorevar=RAW[RAW.phase.eq('baseline')].groupby(['model','site','source'],as_index=False).agg(
    nMAE_SD_across_seeds=('test_nMAE','std'),R2_SD_across_seeds=('test_R2','std'))
save(source_display(v.merge(scorevar,on=['model','site','source'])),'06_methods_metadata/baseline_seed_variability_by_task.csv')
randomness=[
 {'model':'tabpfn','seed_argument':'random_state','controls':'estimator ensemble/preprocessing randomness; global Python/NumPy/Torch seeds also set in batch code',
  'ensemble_size':8,'missing_input_policy':'No external imputation; fixed TabPFN internal preprocessing preserved','external_target_transform':'none',
  'qualification':'ensemble size fixed at 8; measured seed variability does not identify an effect of changing ensemble size'},
 {'model':'xgboost','seed_argument':'random_state','controls':'training randomness including row/column sampling when enabled by selected parameters',
  'ensemble_size':None,'missing_input_policy':'Native NaN handling; no external imputation','external_target_transform':'none',
  'qualification':'full-history hyperparameters fixed across model seeds; each reduced-history sample retuned'},
 {'model':'catboost','seed_argument':'random_seed','controls':'training randomness including sampling/split-score randomization as enabled by parameters/defaults',
  'ensemble_size':None,'missing_input_policy':'Native NaN, nan_mode=Min; no external imputation','external_target_transform':'none',
  'qualification':'CPU; allow_const_label=True; same fixed candidates and three-fold temporal CV'},
 {'model':'rf','seed_argument':'random_state','controls':'bootstrap sampling and feature/split randomness of component trees',
  'ensemble_size':None,'missing_input_policy':'Native NaN support, criterion=squared_error; no external imputation','external_target_transform':'none',
  'qualification':'No new missingness indicators; all-NaN training columns removed using training rows only'}]
save(pd.DataFrame(randomness),'06_methods_metadata/model_missingness_randomness_and_ensemble_settings.csv')

availability=[]
for site,g in DATA.groupby('Site'):
    for src in sorted({t['target'] for t in TASKS}):
        exists=(site,src) in TASKMAP
        availability.append({'site':site,'source':src,'n_finite_reference_labels':int(np.isfinite(g[src].to_numpy(float)).sum()),
            'retained_as_task':exists,'reason':'identified reference contribution retained in frozen task whitelist' if exists else 'no retained task; unavailable sources are not zero-filled'})
save(source_display(pd.DataFrame(availability)),'06_methods_metadata/site_source_task_retention_matrix.csv')
evidence=[
 ('cohort','All 16 non-French sites in the 21-site registry; exclude the five French sites as documented cohort choice','registry + merge_protocol.json','archived cohort definition; no undocumented quality rationale inferred'),
 ('sample_size','Current observed minimum 76 total / 60 historical / 16 later observations; not a newly inferred prespecified eligibility threshold','current task and sample manifests','observed cohort characteristic'),
 ('historical_threshold','Original legacy selection used total>=100/history>=80/test>=20; subsequent Swiss and remaining-three additions include smaller sites','original selection_audit.json','batch-specific threshold; do not apply it to all 16 sites'),
 ('time_length','Use available dated records and exact archived 80/20 chronological sample IDs; no common minimum calendar duration located','tasks.json and registry','minimum duration is not invented'),
 ('source_retention','Eight harmonized categories; retain identified finite, nonconstant task references; absent sources remain unavailable','task whitelist and data','86 tasks, not all 16x8 combinations'),
 ('time_CV','Split unique normalized sampling dates with TimeSeriesSplit(n_splits=3); map date blocks back to rows; expanding histories','original and extension code','training strictly precedes validation; calendar durations need not be equal'),
 ('label_samples','ceil(full_history_n*fraction), archived nested selections, sampling seeds42–51; model seed42 for 10–70%','sampling_assignments.json','100% display harmonized to ten-model-seed baseline; original seed42 reference retained separately'),
 ('normalization','MAE / full historical target population SD, ddof=0; denominator fixed across conditions','task metadata','raw units remain unverified by user instruction'),
 ('uncertainty',f'Mean metric repetitions within each task; mean sources within site; equal site weights; paired site bootstrap {BOOTSTRAP_REPEATS}, seed {BOOTSTRAP_SEED}','completed four-model analysis','pointwise intervals; medians/IQR across sites, not across all seed records'),
 ('chemical_masking','Whole test columns set to NaN, same test IDs and species masks for all models; freeze fitted model','saved inputs and masking code','Not feature-deletion refitting'),
 ('LOSO','Leave one monitoring site out of aggregation and recompute; no held-out-site retraining','this requested sensitivity analysis','Not cross-site generalization validation'),
 ('module_masking','Chemical-prior modules; instrument equivalence across sites not established','user-requested modules','OC/EC primary module; LGA addition reported separately'),
 ('thresholds','nMAE<=.15/.20/.25 and nMAE<=.20 & R2>=.75 supplied by user','current user request','independent of comparator performance but not an externally validated regulatory/application standard'),
 ('reference_PMF','Existing full-record PMF reference contributions; no historical-only PMF refit','original protocols','Retrospective-reference prediction, not independent prospective source truth')]
save(pd.DataFrame(evidence,columns=['item','reported_value','evidence','qualification']),'06_methods_metadata/SI_methods_reproduction_metadata.csv')
write({'analysis_status':'ANALYZED; no primary model retraining',
       'units':'original stored scale as explicitly requested by user',
       'bootstrap':{'unit':'monitoring site','repetitions':BOOTSTRAP_REPEATS,'seed':BOOTSTRAP_SEED,'confidence_level':.95,'interval':'percentile of means; pointwise'},
       'IQR':'linear 25th/75th percentiles across site-level values after averaging repetitions',
       'CV_folds':len(folds),'minimum_selected_history_10pct':int(small.n_history_selected_min.min()),
       'minimum_CV_training_rows_10pct':int(small.minimum_fold_training_rows.min()),
       'uniform_100pct_display':'ten model-seed mean; original single-seed comparisons exported separately',
       'seed_mean_definition':'mean of per-seed metrics, not metrics of an averaged-prediction ensemble',
       'season_definition':'DJF=12,1,2; MAM=3,4,5; JJA=6,7,8; SON=9,10,11; month-of-year counts distinct from calendar year-month counts',
       'outlier_sensitivity':'post-hoc P99 XGBoost-referenced unique test-ID exclusions, applied identically to all models and matched baseline; primary data unchanged',
       '11_fallacy_checks':'All checked; site/source heterogeneity retained, all expected tasks retained, no seed pseudo-replication, no physical causal mechanism inferred from sensitivity alone, all requested thresholds reported'},'06_methods_metadata/analysis_definitions.json')
print('Block 6 completed: CV sizes, 344 full-history model-task parameter rows, software/weights and empirical seed variability.',flush=True)
