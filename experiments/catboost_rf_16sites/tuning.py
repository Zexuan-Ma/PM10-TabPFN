from __future__ import annotations
import gzip,json,sqlite3,time
from pathlib import Path
import numpy as np,pandas as pd
import common as C
from models import Bundle,NEURAL

def tune(folder,kind,x,y,dates,ids,mode,checkpoint,candidates,cfg,fp):
    """Fold-resumable search. Cached training-fold transforms never see validation."""
    folder=Path(folder);folder.mkdir(parents=True,exist_ok=True)
    identity={'fingerprint':fp,'model':kind,'mode':mode,'ids':ids,'features':list(x.columns),'candidates':candidates,'folds':3};signature=C.digest(identity)
    if (folder/'identity.json').exists():C.need(C.read(folder/'identity.json')==identity,'Tuning identity changed; old checkpoints preserved')
    else:C.write(folder/'identity.json',identity)
    if (folder/'done.json').exists():
        C.need(C.completed(folder,fp),'Tuning completion seal changed')
        selected=C.read(folder/'selected.json');C.need(selected['identity']==signature,'Changed selected tuning identity');return selected
    ff=C.folds(dates);membership=[];processing=[];processors=[]
    for index,(a,b) in enumerate(ff,1):
        for role,positions in [('train',a),('validation',b)]:
            for i in positions:membership.append({'fold':index,'role':role,'Data Row Index':ids[int(i)],'Date':dates[int(i)]})
        proc=C.FeatureProcessor(mode=='common' or kind in {'svr','ridge','knn','mlp','ft_transformer'}).fit(x.iloc[a]);processors.append(proc)
        processing.append({'fold':index,'training_ids':[ids[int(i)] for i in a],'validation_ids':[ids[int(i)] for i in b],'state':proc.state()})
    C.csv(folder/'cv_membership.csv',pd.DataFrame(membership));C.write(folder/'fold_preprocessing.json',processing)
    db=sqlite3.connect(folder/'candidate_folds.sqlite',timeout=120)
    db.execute('CREATE TABLE IF NOT EXISTS fold_records(candidate INTEGER,fold INTEGER,identity TEXT,payload BLOB,PRIMARY KEY(candidate,fold))');scores=[]
    try:
        for index,params in enumerate(candidates):
            records=[];failure=None;infeasible=False
            for fold,(a,b) in enumerate(ff,1):
                if kind=='knn' and params['n_neighbors']>len(a):failure=f'n_neighbors={params["n_neighbors"]} > CV training size={len(a)}';infeasible=True;break
                cached=db.execute('SELECT identity,payload FROM fold_records WHERE candidate=? AND fold=?',(index,fold)).fetchone()
                if cached:
                    C.need(cached[0]==signature,'CV fold checkpoint identity changed');records.append(json.loads(gzip.decompress(cached[1])));continue
                model=None;tic=time.perf_counter()
                try:
                    model=Bundle(kind,params,cfg['tuning_seed'],mode,checkpoint,cfg['threads_per_worker']);curve=[]
                    model.fit(x.iloc[a],y[a],xval=x.iloc[b] if kind in NEURAL else None,yval=y[b] if kind in NEURAL else None,
                      max_epochs=cfg['neural_max_epochs'],patience=cfg['neural_patience'],curve=curve,processor=processors[fold-1])
                    predicted=model.predict(x.iloc[b]);train_pred=model.predict(x.iloc[a]);loss=float(np.sqrt(np.square(y[b]-predicted).mean()));C.need(np.isfinite(loss),'Nonfinite CV loss')
                    den=float(np.std(y[a],ddof=0))
                    record={'candidate_id':index,'params':params,'fold':fold,'RMSE':loss,'best_epoch':getattr(model,'best_epoch',None),
                      'training_ids':[ids[int(i)] for i in a],'validation_ids':[ids[int(i)] for i in b],
                      'training_metrics':C.scores(y[a],train_pred,den),'validation_metrics':C.scores(y[b],predicted,den),
                      'CV_nMAE_denominator':den,'CV_nMAE_definition':'fold-training target SD; diagnostics only; selection uses raw RMSE; outer nMAE uses fixed full-history SD',
                      'validation_observed':y[b].tolist(),'validation_predicted':predicted.tolist(),'epochs':curve,
                      'train_target_mean':model.ymean,'train_target_sd':model.ysd,'elapsed_seconds':time.perf_counter()-tic,'completed_at_utc':C.now()}
                    payload=gzip.compress(json.dumps(C.plain(record),allow_nan=False).encode(),compresslevel=3)
                    db.execute('INSERT INTO fold_records VALUES (?,?,?,?)',(index,fold,signature,payload));db.commit();records.append(record)
                except Exception as exc:
                    C.write(folder/'last_failure.json',{'candidate':index,'fold':fold,'error':str(exc),'at_utc':C.now(),'identity':signature})
                    raise RuntimeError(f'Candidate {index}, fold {fold} failed; earlier folds retained; {exc}') from exc
                finally:
                    if model is not None:model.close()
            epochs=[r['best_epoch'] for r in records if r['best_epoch'] is not None]
            scores.append({'candidate_id':index,'params':params,'status':'infeasible' if infeasible else 'complete','error':failure,
              'mean_RMSE':float(np.mean([r['RMSE'] for r in records])) if not infeasible else None,
              'final_epochs':max(1,int(np.median(epochs))) if epochs and not infeasible else None,
              'elapsed_seconds':sum(r['elapsed_seconds'] for r in records),'folds_completed':len(records)})
        valid=[r for r in scores if r['status']=='complete'];C.need(valid,'No feasible tuning candidates');best=min(valid,key=lambda r:(r['mean_RMSE'],r['candidate_id']))
        chosen={'params':best['params'],'best_candidate_id':best['candidate_id'],'best_cv_RMSE':best['mean_RMSE'],'final_epochs':best['final_epochs'],
          'requested_candidates':len(candidates),'completed_candidates':len(valid),'infeasible_candidates':len(scores)-len(valid),'cv_folds':3,
          'selection':'minimum unweighted mean temporal-CV RMSE; tie candidate_id','candidate_seconds_sum':sum(r['elapsed_seconds'] for r in scores),'identity':signature,'fingerprint':fp}
        C.csv(folder/'tuning_results.csv',pd.DataFrame([{**{k:v for k,v in r.items() if k!='params'},'params':str(r['params'])} for r in scores]));C.write(folder/'selected.json',chosen)
        db.close();db=None
        C.seal(folder,fp,['identity.json','selected.json','tuning_results.csv','cv_membership.csv','fold_preprocessing.json','candidate_folds.sqlite'])
        return chosen
    finally:
        if db is not None:db.close()
