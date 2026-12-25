"""Read-only validated merge. Archive original sealed artifacts without rewriting them."""
from pathlib import Path
import json,hashlib,zipfile,gzip,csv,io,shutil,time,sys,copy
import numpy as np,pandas as pd
ROOT=Path(__file__).resolve().parents[1];OUT=ROOT/'outputs/merged_pm10_no_france_swiss_20261109';STAGE=OUT/'PM10_13sites_NoFrance_WithSwiss';STAGE.mkdir(parents=True,exist_ok=True)
PARENT=ROOT/'inputs/results/results'
SEED=ROOT/'inputs/results/results_experiments13_10seed'
SWISS=ROOT/'inputs/results/results_swiss_two_models_v2'
ASSET=ROOT/'outputs/pm10_11models_server_20261104/pm10_11models_4090'
def read(p):return json.loads(Path(p).read_text(encoding='utf-8-sig'))
def sha(p):
    h=hashlib.sha256()
    with Path(p).open('rb') as f:
        for b in iter(lambda:f.read(1048576),b''):h.update(b)
    return h.hexdigest()
def write(p,v):
    p=Path(p);p.parent.mkdir(parents=True,exist_ok=True);p.write_bytes(json.dumps(v,ensure_ascii=False,indent=2,allow_nan=False).encode('utf-8'))
def csvsave(p,d):p=Path(p);p.parent.mkdir(parents=True,exist_ok=True);d.to_csv(p,index=False,encoding='utf-8-sig',float_format='%.17g')
def need(x,m):
    if not x:raise RuntimeError(m)
def direct(y,p,den):
    e=y-p;sst=np.square(y-y.mean()).sum();return {'R2':float(1-np.square(e).sum()/sst) if sst>0 else None,'RMSE':float(np.sqrt(np.square(e).mean())),'MAE':float(np.abs(e).mean()),'nMAE':float(np.abs(e).mean()/den)}
def equal(a,b):
    for k in ['R2','RMSE','MAE','nMAE']:need(a[k] is None and b[k] is None or np.isclose(a[k],b[k],rtol=1e-8,atol=1e-8),'Metric mismatch '+k)
meta=pd.read_csv(ASSET/'data/all_21_site_characteristics.csv') if (ASSET/'data/all_21_site_characteristics.csv').exists() else pd.read_csv(ROOT/'outputs/pm10_temporal_server_3090_20261031/pm10_temporal_server/data/all_21_site_characteristics.csv')
fr=set(meta.loc[meta.Country.eq('France'),'Site']);pp=read(PARENT/'protocol.json');sp=read(SEED/'protocol.json');wp=read(SWISS/'protocol.json')
oldtasks=[t for t in sp['identity']['tasks'] if t['site'] not in fr];newtasks=wp['identity']['tasks'];tasks=oldtasks+newtasks
need(len(oldtasks)==45 and len(newtasks)==25 and len({t['site'] for t in tasks})==13,'Wrong cohort')
need(sp['identity']['parent_fingerprint']==pp['run_fingerprint'],'Old sources not linked')
need(sp['identity']['masking_manifest']['ranking_by_source']==wp['identity']['config']['ranking'],'Mask lists changed')
need(pp['config']['tabpfn']==wp['identity']['config']['tabpfn'],'TabPFN settings differ')
for name in ['numpy','pandas','scikit-learn','xgboost','torch','scipy','tabpfn']:
    need(pp['identity']['environment']['packages'][name]==wp['identity']['environment']['packages'][name],'Version mismatch '+name)
datafile=ASSET/'data/chemistry_and_pmf_labels.csv';need(sha(datafile)==pp['identity']['manifest']['files']['data/chemistry_and_pmf_labels.csv'],'Input data changed')
grid=ASSET/'data/xgboost_candidates_32.json';need(sha(grid)==pp['identity']['manifest']['files']['data/xgboost_candidates_32.json'] and read(grid)==wp['identity']['config']['candidates']['xgboost'],'XGBoost candidate list differs')
data=pd.read_csv(datafile).set_index('Data Row Index',drop=False);selected_sites={t['site'] for t in tasks};need(not selected_sites&fr,'France remains')
for t in oldtasks:need(t in pp['tasks'],'Changed original task/split')
models=['tabpfn','xgboost'];seeds=list(range(42,52));MET=['R2','RMSE','MAE','nMAE'];rank=wp['identity']['config']['ranking']
oldassign=read(PARENT/'inputs/sampling_assignments.json');newassign=read(ROOT/'outputs/pm10_swiss_only_20261109/pm10_swiss_only/data/sampling_assignments.json');assign=oldassign+newassign
lookup={(a['task_id'],a['nominal_train_percent'],a['sampling_seed']):a['train_ids'] for a in assign}
specs=[]
def add(root,tag,t,model,seed,phase,folder,pct=100,sample=None,k=0,mode='primary'):
    specs.append({'root':root,'tag':tag,'t':t,'model':model,'seed':seed,'phase':phase,'p':folder,'pct':pct,'sample':sample,'k':k,'mode':mode})
for t in tasks:
    swiss=t in newtasks;root=SWISS if swiss else SEED;tag='swiss_4090' if swiss else 'legacy_10seed_3090'
    for model in models:
        for seed in seeds:
            b=(root/'experiment_1_baseline/runs'/t['site']/t['slug']/model/f'seed{seed}') if swiss else root/'experiment_1_full_history_10seed/runs'/t['site']/t['slug']/f'seed{seed}'/model
            add(root,tag,t,model,seed,'baseline',b)
            for k in range(1,6):
                p=(root/'experiment_3_chemical_mask/runs'/t['site']/t['slug']/model/f'seed{seed}'/f'top{k}') if swiss else root/'experiment_3_paper_top5_10seed/runs'/t['site']/t['slug']/f'seed{seed}'/model/f'top{k}'
                add(root,tag,t,model,seed,'mask',p,k=k)
            if swiss:add(root,tag,t,model,seed,'baseline',root/'sensitivity_common_input/runs'/t['site']/t['slug']/model/f'seed{seed}',mode='common')
        for pct in [10,30,50,70]:
            for sample in seeds:
                r=SWISS if swiss else PARENT;tag2='swiss_4090' if swiss else 'legacy_budget_3090'
                p=(r/'experiment_2_label_budget/runs'/t['site']/t['slug']/model/f'p{pct:03}'/f's{sample}') if swiss else r/'experiment_2_label_efficiency/runs'/t['site']/t['slug']/f'p{pct:03}'/f's{sample}'/model
                add(r,tag2,t,model,42,'budget',p,pct,sample)
need(len(specs)==14500,'Wrong number of physical conditions')
cohort=[]
for site in sorted(selected_sites):
    tt=[t for t in tasks if t['site']==site];t=tt[0];m=meta[meta.Site.eq(site)].iloc[0]
    cohort.append({'site':site,'country':m.Country,'city':m.City,'latitude':m.Latitude,'longitude':m.Longitude,'n_train':len(t['train_ids']),'n_test':len(t['test_ids']),'n_tasks':len(tt),'batch':'Swiss RTX4090' if t in newtasks else 'Legacy RTX3090'})
csvsave(STAGE/'inputs/site_cohort.csv',pd.DataFrame(cohort));write(STAGE/'inputs/tasks_70.json',tasks)
selected=data[data.Site.isin(selected_sites)];csvsave(STAGE/'inputs/chemistry_and_pmf_labels_13sites.csv',selected)
write(STAGE/'inputs/sampling_assignments.json',[a for a in assign if a['task_id'] in {t['task_id'] for t in tasks}]);write(STAGE/'inputs/xgboost_candidates_32.json',read(grid))
write(STAGE/'inputs/paper_top5_rankings.json',rank)
for name,protocol in [('legacy_budget_original',pp),('legacy_10seed_original',sp),('swiss_original',wp)]:write(STAGE/f'provenance/{name}_protocol.json',protocol)
provenance={'cohort':'13 sites,70 tasks; former non-French8 sites/45 tasks plus Swiss5 sites/25 tasks','excluded_countries':['France'],'excluded_sites':sorted(fr),
 'original_source_roots':{'legacy_budget_3090':str(PARENT),'legacy_10seed_3090':str(SEED),'swiss_4090':str(SWISS)},
 'duplicate_legacy_directory_not_counted':'inputs/results/duplicate_legacy_copy',
 'hardware_difference':'Legacy8 sites RTX3090, Swiss5 sites RTX4090; major package versions match; not a single-hardware rerun.',
 'raw_artifacts':'Original sealed files archived verbatim in source_archives; original fingerprints and relative baseline references retained within each source archive.',
 'aggregation':'Average repeats per task, available sources within each site, then equal site means; paired site bootstrap 5000, seed 42.',
 'common_input_scope':'Swiss5 sites only; not a13-site validation. Kept separately.',
 '100percent':'Reference each task/model baseline seed42. Old parent seed42 predictions verified identical to10-seed archive seed42.',
 'interpretation':'Chronological prediction against retrospective full-period PMF labels; no PMF refit; test-only NaN masks, no feature-deletion retraining.',
 'source_units':'Original numeric scale preserved; no unit conversion; signed labels/predictions retained.'}
write(STAGE/'provenance/merge_protocol.json',provenance)
PART=OUT/'PM10_13sites_NoFrance_WithSwiss.partial.zip';FINAL=OUT/'PM10_13sites_NoFrance_WithSwiss.zip';archive_hashes={};archived=set();rows=[];bases={};state={'processed':0,'expected':14500,'status':'validating_and_archiving'}
write(OUT/'merge_progress.json',state)
predfile=STAGE/'predictions/all_predictions.csv.gz';predfile.parent.mkdir(exist_ok=True)
fields=['condition_id','source_batch','mode','phase','site','source','model','model_seed','sampling_seed','training_percent','top_k','Data Row Index','Split','Date','Observed','Predicted','Residual']
pred_count=0;started=time.perf_counter();basetestpred={};baseline_hash={}
def condition_id(s):return hashlib.sha256(json.dumps([s['mode'],s['phase'],s['t']['task_id'],s['model'],s['seed'],s['pct'],s['sample'],s['k']],separators=(',',':')).encode()).hexdigest()[:28]
with zipfile.ZipFile(PART,'w',zipfile.ZIP_DEFLATED,compresslevel=1,allowZip64=True) as z,gzip.open(predfile,'wt',encoding='utf-8-sig',newline='',compresslevel=1) as pf:
    pw=csv.writer(pf);pw.writerow(fields)
    def archive_file(path,name,expected=None):
        rel='PM10_13sites_NoFrance_WithSwiss/'+name
        if name in archived:return
        path=Path(path);need(path.is_file(),'Missing artifact '+str(path));h=hashlib.sha256()
        with path.open('rb') as src,z.open(rel,'w',force_zip64=True) as dest:
            for block in iter(lambda:src.read(1048576),b''):h.update(block);dest.write(block)
        digest=h.hexdigest();need(expected is None or digest==expected,'Changed artifact '+str(path));archive_hashes[name]=digest;archived.add(name)
    def sealed(folder,tag,root,expected_fp):
        done=read(folder/'done.json');need(done['status']=='complete' and done.get('fingerprint',done.get('run_fingerprint'))==expected_fp,'Wrong completion seal '+str(folder))
        for name,h in done['files'].items():need(Path(name).name==name,'Unsafe sealed filename');archive_file(folder/name,'source_archives/'+tag+'/'+(folder/name).relative_to(root).as_posix(),h)
        archive_file(folder/'done.json','source_archives/'+tag+'/'+(folder/'done.json').relative_to(root).as_posix());return done
    for s in specs:
        t=s['t'];p=s['p'];model=s['model'];seed=s['seed'];phase=s['phase'];mode=s['mode'];tag=s['tag'];root=s['root'];pct=s['pct'];sample=s['sample'];k=s['k'];cid=condition_id(s)
        expected_fp=wp['fingerprint'] if root==SWISS else sp['fingerprint'] if root==SEED else pp['run_fingerprint']
        sealed(p,tag,root,expected_fp);m=read(p/'metrics.json');a=read(p/'condition_inputs.json')
        need(m['site']==t['site'] and m['target']==t['target'] and m.get('model_key',m['model'])==model,'Wrong task/model')
        ids=lookup[(t['task_id'],pct,sample)] if phase=='budget' else t['train_ids'];te=t['test_ids']
        need(a['train_ids']==ids and a['test_ids']==te,'Different split or sampling ID')
        den=float(np.std(data.loc[t['train_ids'],t['target']],ddof=0));need(m['normalization_denominator']==den,'Changed denominator')
        features=a.get('features',t['features']);need(all(c in t['features'] for c in features),'Unexpected feature')
        need(len(ids)==m['n_train'] and len(te)==m['n_test'],'Sample count mismatch')
        pred=pd.read_csv(p/'predictions.csv.gz',float_precision='round_trip');train_metric=m.get('train',m.get('train_reference'));test_metric=m['test']
        for split in (['test'] if phase=='mask' else ['train','test']):
            q=pred[pred.Split.eq(split)];ii=te if split=='test' else ids
            need(q['Data Row Index'].tolist()==ii,'Prediction row IDs differ');need(q.Site.eq(t['site']).all() and q.Source.eq(t['target']).all(),'Prediction site/source differ')
            y=data.loc[ii,t['target']].to_numpy(float);pr=q.Predicted.to_numpy(float)
            need(np.array_equal(q.Observed.to_numpy(float),y) and np.isfinite(pr).all(),'Label mismatch or nonfinite predictions')
            need(pd.to_datetime(q.Date,format='mixed').tolist()==pd.to_datetime(data.loc[ii,'Date'],format='mixed').tolist(),'Date mismatch')
            need(np.allclose(q.Residual,y-pr,rtol=1e-10,atol=1e-8),'Wrong residual');equal(direct(y,pr,den),test_metric if split=='test' else train_metric)
        key=(t['task_id'],model,seed);key42=(t['task_id'],model,42);baseline=None;extra={}
        if phase=='baseline' and mode=='primary':bases[key]={'test':test_metric,'train':train_metric,'cid':cid};basetestpred[key]=pred[pred.Split.eq('test')].Predicted.to_numpy(float);baseline_hash[key]=sha(p/'done.json')
        if phase in ['mask','budget']:
            baseline=bases[key if phase=='mask' else key42];extra={j:test_metric[j]-baseline['test'][j] if test_metric[j] is not None else None for j in MET}
        if phase=='mask':
            need(m['baseline_done_sha256']==baseline_hash[key],'Mask paired baseline seal differs');equal(m['baseline_test'],baseline['test']);equal(m.get('delta',m.get('delta_from_same_seed_baseline')),extra)
            x=data.loc[te,features].to_numpy(float);columns=[features.index(c) for c in rank[t['target']][:k] if c in features];newcells=int(np.isfinite(x[:,columns]).sum()) if columns else 0;x[:,columns]=np.nan
            with np.load(p/'masked_inputs.npz',allow_pickle=False) as v:need(v['test_ids'].tolist()==te and v['features'].tolist()==features and np.array_equal(v['values'],x,equal_nan=True),'Wrong raw mask')
            if newcells==0:need(np.array_equal(pred.Predicted.to_numpy(float),basetestpred[key]),'No-op changed predictions')
        else:newcells=0
        if phase=='baseline' and mode=='primary' and tag=='legacy_10seed_3090' and seed==42:
            parent=PARENT/'experiment_1_baseline/runs'/t['site']/t['slug']/model;sealed(parent,'legacy_budget_3090',PARENT,pp['run_fingerprint']);pm=read(parent/'metrics.json');equal(pm['train'],train_metric);equal(pm['test'],test_metric)
            qp=pd.read_csv(parent/'predictions.csv.gz',float_precision='round_trip');need(np.array_equal(qp.Predicted.to_numpy(float),pred.Predicted.to_numpy(float)),'Old100% baseline predictions differ')
        row={'condition_id':cid,'prediction_condition_id':cid,'site':t['site'],'source':t['target'],'task_id':t['task_id'],'model':model,'mode':mode,'phase':phase,'model_seed':seed,'sampling_seed':sample,'training_percent':pct,'top_k':k,'n_train':len(ids),'n_test':len(te),'normalization_denominator':den,'source_batch':tag,'gpu':'RTX4090' if tag=='swiss_4090' else 'RTX3090','actually_perturbed':newcells>0,'new_nan_cells':newcells,'effective_species':sum(c in features for c in rank[t['target']][:k]) if phase=='mask' else 0,'shared_reference':False,'archive_directory':'source_archives/'+tag+'/'+p.relative_to(root).as_posix(),'source_fingerprint':expected_fp}
        for metric in MET:row['test_'+metric]=test_metric[metric];row['train_'+metric]=train_metric[metric];row['delta_'+metric]=extra.get(metric,0.);row['baseline_'+metric]=(baseline['test'] if baseline else test_metric)[metric]
        rows.append(row)
        for q in pred.itertuples(index=False,name=None):
            values=dict(zip(pred.columns,q));pw.writerow([cid,tag,mode,phase,t['site'],t['target'],model,seed,sample,pct,k,values['Data Row Index'],values['Split'],pd.Timestamp(values['Date']).strftime('%Y-%m-%d'),format(values['Observed'],'.17g'),format(values['Predicted'],'.17g'),format(values['Residual'],'.17g')]);pred_count+=1
        state['processed']+=1
        if state['processed']%500==0:write(OUT/'merge_progress.json',state);print(f"Validated and archived {state['processed']}/14500 conditions",flush=True)
    # Finish the gzip footer before including the merged prediction file.
    pf.close()
    # Retain sealed Swiss CV details; all sources/data in these folders are Swiss.
    for done in (SWISS/'tuning').rglob('done.json'):sealed(done.parent,'swiss_4090',SWISS,wp['fingerprint'])
    archive_file(ASSET/'models/tabpfn-v3-regressor-v3_default.ckpt','inputs/tabpfn-v3-regressor-v3_default.ckpt',pp['config']['checkpoint_sha256'])
    # Explicit100% aliases avoid adding ten artificial repeated fits/predictions.
    full=[]
    for row in rows:
        if row['mode']=='primary' and row['phase']=='baseline' and row['model_seed']==42:
            rr=dict(row);rr['phase']='budget';rr['sampling_seed']=None;rr['shared_reference']=True;rr['condition_id']=hashlib.sha256((row['condition_id']+'|budget100reference').encode()).hexdigest()[:28];full.append(rr)
    raw=pd.DataFrame(rows+full);need(len(raw)==14640 and len(full)==140,'Wrong normalized count');need(not raw.duplicated(['mode','phase','task_id','model','model_seed','sampling_seed','training_percent','top_k']).any(),'Duplicate conditions')
    csvsave(STAGE/'summary/raw_all_records.csv',raw)
    cols=['test_'+m for m in MET]+['delta_'+m for m in MET];keys=['mode','phase','model','training_percent','top_k']
    task=raw.groupby(keys+['site','source'],as_index=False)[cols].mean();site=task.groupby(keys+['site'],as_index=False)[cols].mean();csvsave(STAGE/'summary/task_repeat_means.csv',task);csvsave(STAGE/'summary/site_macro.csv',site)
    source=task.groupby(keys+['source'])[cols].agg(['mean','median','count']);source.columns=['_'.join(c) for c in source.columns];csvsave(STAGE/'summary/source_summary.csv',source.reset_index())
    stability=raw.groupby(keys+['site','source'])[cols].agg(['mean','std','median','min','max']);stability.columns=['_'.join(c) for c in stability.columns];csvsave(STAGE/'summary/repeat_stability.csv',stability.reset_index())
    overall=[];pairs=[]
    for key,g in site.groupby(keys):
        rec=dict(zip(keys,key));rec['n_sites']=len(g);g=g.sort_values('site');ix=np.random.default_rng(42).integers(len(g),size=(5000,len(g)))
        for c in cols:
            v=g[c].to_numpy(float);rec[c+'_mean']=np.mean(v);rec[c+'_median']=np.median(v);rec[c+'_CI_low'],rec[c+'_CI_high']=np.quantile(v[ix].mean(axis=1),[.025,.975])
        overall.append(rec)
    overall=pd.DataFrame(overall);csvsave(STAGE/'summary/overall_site_bootstrap.csv',overall)
    paired=site[site.model.eq('tabpfn')].merge(site[site.model.eq('xgboost')],on=['mode','phase','training_percent','top_k','site'],suffixes=('_tabpfn','_xgboost'))
    for key,g in paired.groupby(['mode','phase','training_percent','top_k']):
        rec=dict(zip(['mode','phase','training_percent','top_k'],key));rec['n_sites']=len(g);g=g.sort_values('site');ix=np.random.default_rng(42).integers(len(g),size=(5000,len(g)))
        for c in cols:
            v=(g[c+'_tabpfn']-g[c+'_xgboost']).to_numpy(float);rec[c+'_difference']=np.mean(v);rec[c+'_CI_low'],rec[c+'_CI_high']=np.quantile(v[ix].mean(axis=1),[.025,.975])
        pairs.append(rec)
    csvsave(STAGE/'summary/paired_TabPFN_vs_XGBoost.csv',pd.DataFrame(pairs))
    for phase,folder in [('baseline','experiment_1_baseline'),('budget','experiment_2_label_budget'),('mask','experiment_3_chemical_mask')]:csvsave(STAGE/f'{folder}/raw_metrics.csv',raw[raw['mode'].eq('primary')&raw.phase.eq(phase)])
    csvsave(STAGE/'swiss_only_common_input/raw_metrics.csv',raw[raw['mode'].eq('common')])
    report={'all_selected_conditions_verified':True,'physical_conditions':14500,'summary_rows_including100references':14640,'unique_sites':13,'tasks':70,'historical_unique_samples':1466,'test_unique_samples':372,'excluded_France_conditions':True,'all_test_ids_dates_labels_match':True,'all_original_seals_sha256_verified':True,'all_metrics_recomputed':True,'all_mask_matrices_verified':True,'all_old100_reference_predictions_exact':True,'normalized_prediction_rows':pred_count,'counts':raw.groupby(['mode','phase']).size().to_dict()}
    report['counts']={str(k):int(v) for k,v in report['counts'].items()};write(STAGE/'verification/merge_verification.json',report)
    print('All condition verification complete; creating combined summary and final archive.',flush=True)
    text=['PM10合并结果：排除法国，加入瑞士','', '13个站点、70个任务，历史样本1466条、后期测试372条。旧结果保留8站45任务，瑞士新增5站25任务。所有原始文件保持原样，未重新训练、未选择性剔除低性能任务。','',
      '三个主实验均按任务内重复平均、站点内来源平均、13站等权汇总。实验二100%引用实验一种子42；实验一和三平均10个模型种子。二者的100%统计口径不同。',
      '硬件批次：旧8站RTX3090，瑞士5站RTX4090；主要软件版本及TabPFN配置、XGBoost候选列表相同。保留批次字段，不能写成13站在同一硬件重新训练。',
      '统一输入补充对照只有瑞士5站，不纳入13站主实验。原先任务筛选保持不变。缺失物种不补零、不替换，不重算SHAP，不做删列重训。PMF标签来自全时期回顾性结果。','',
      '目录：summary为统一原始指标及汇总表；predictions/all_predictions.csv.gz为逐样本预测；source_archives在压缩包内保存筛选后各批次原始模型、指标、分片、遮蔽矩阵及原完成校验。原始模型文件中的服务器路径没有改写，重新加载模型时需指定当前本地权重路径及匹配软件环境。',
      '100%标签汇总引用通过prediction_condition_id指向基线预测，不在合并预测表中重复复制。原始协议放在provenance中，含原批次筛选信息；当前纳入范围以inputs/tasks_70.json、site_cohort.csv及summary为准。','',
      '总体测试结果（均值）：','', '|条件|模型|R²|RMSE|MAE|nMAE|站点数|','|---|---|---:|---:|---:|---:|---:|']
    for r in overall[overall['mode'].eq('primary')].itertuples(index=False):
        label='完整历史基线' if r.phase=='baseline' else f'历史标签{r.training_percent}%' if r.phase=='budget' else f'遮蔽Top{r.top_k}'
        text.append(f'|{label}|{r.model}|{r.test_R2_mean:.4f}|{r.test_RMSE_mean:.2f}|{r.test_MAE_mean:.2f}|{r.test_nMAE_mean:.4f}|{r.n_sites}|')
    (STAGE/'合并结果说明.md').write_text('\n'.join(text),encoding='utf-8')
    verifycode='''from pathlib import Path\nimport hashlib,json\nr=Path(__file__).resolve().parent\nm=json.loads((r/"archive_manifest.json").read_text(encoding="utf-8"))["files"]\nfor n,h in m.items():\n p=r/n;d=hashlib.sha256()\n with p.open("rb") as f:\n  for b in iter(lambda:f.read(1048576),b""):d.update(b)\n assert d.hexdigest()==h,"Changed or missing file: "+n\nprint("All merged artifacts verified:",len(m))\n'''
    (STAGE/'verify_merged.py').write_bytes(verifycode.encode())
    # Include this merger for provenance; source paths are recorded and may need relocation.
    shutil.copy2(Path(__file__),STAGE/'provenance/merge_program.py')
    for p in STAGE.rglob('*'):
        if p.is_file() and p.name!='archive_manifest.json':archive_file(p,p.relative_to(STAGE).as_posix())
    write(STAGE/'archive_manifest.json',{'algorithm':'SHA256','files':archive_hashes})
    z.write(STAGE/'archive_manifest.json','PM10_13sites_NoFrance_WithSwiss/archive_manifest.json')
PART.replace(FINAL)
write(OUT/'delivery_verification.json',{'archive':str(FINAL),'bytes':FINAL.stat().st_size,'sha256':sha(FINAL),'archived_files':len(archive_hashes)+1,'condition_verification':report,'elapsed_seconds':time.perf_counter()-started,'status':'complete'})
write(OUT/'merge_progress.json',{'status':'complete','processed':14500,'archive':str(FINAL)})
print(json.dumps(read(OUT/'delivery_verification.json'),ensure_ascii=False),flush=True)
