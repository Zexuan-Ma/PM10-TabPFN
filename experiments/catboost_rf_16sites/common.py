from __future__ import annotations
import gc,hashlib,json,math,os,sys,time
from pathlib import Path
from datetime import datetime,timezone
import numpy as np,pandas as pd

HERE=Path(__file__).resolve().parent
MODELS=['catboost','rf']
GPU_MODELS=set()
DETERMINISTIC=set()
METRICS=['R2','RMSE','MAE','nMAE']
def now():return datetime.now(timezone.utc).isoformat()
def read(p):return json.loads(Path(p).read_text(encoding='utf-8-sig'))
def sha(p):
    h=hashlib.sha256()
    with Path(p).open('rb') as f:
        for chunk in iter(lambda:f.read(1024*1024),b''):h.update(chunk)
    return h.hexdigest()
def digest(v):return hashlib.sha256(json.dumps(v,sort_keys=True,separators=(',',':'),ensure_ascii=True).encode()).hexdigest()
def plain(v):
    if isinstance(v,dict):return {str(k):plain(x) for k,x in v.items()}
    if isinstance(v,(list,tuple)):return [plain(x) for x in v]
    if hasattr(v,'tolist'):return plain(v.tolist())
    if isinstance(v,Path):return str(v)
    if isinstance(v,float) and not math.isfinite(v):return None
    return v
def write(p,v):
    p=Path(p);p.parent.mkdir(parents=True,exist_ok=True);tmp=p.with_name(p.name+'.tmp')
    tmp.write_text(json.dumps(plain(v),ensure_ascii=False,indent=2,allow_nan=False),encoding='utf-8');tmp.replace(p)
def csv(p,d):
    p=Path(p);p.parent.mkdir(parents=True,exist_ok=True);tmp=p.with_name(p.name+'.tmp')
    d.to_csv(tmp,index=False,encoding='utf-8-sig',float_format='%.17g',compression='gzip' if p.name.endswith('.gz') else None);tmp.replace(p)
def need(ok,msg):
    if not ok:raise RuntimeError(msg)
class Lock:
    def __init__(self,p):self.p=Path(p)
    def __enter__(self):
        self.p.parent.mkdir(parents=True,exist_ok=True);self.f=self.p.open('a+b');self.f.seek(0,2)
        if not self.f.tell():self.f.write(b'0');self.f.flush()
        self.f.seek(0)
        try:
            if os.name=='nt':
                import msvcrt
                msvcrt.locking(self.f.fileno(),msvcrt.LK_NBLCK,1)
            else:
                import fcntl
                fcntl.flock(self.f.fileno(),fcntl.LOCK_EX|fcntl.LOCK_NB)
        except OSError as e:self.f.close();raise RuntimeError('Another controller/worker owns this lock; do not start a second copy: '+str(self.p)) from e
        return self
    def __exit__(self,*args):
        self.f.seek(0)
        if os.name=='nt':
            import msvcrt
            msvcrt.locking(self.f.fileno(),msvcrt.LK_UNLCK,1)
        else:
            import fcntl
            fcntl.flock(self.f.fileno(),fcntl.LOCK_UN)
        self.f.close()
class Log:
    def __init__(self,root):
        self.path=Path(root)/'logs'/(datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S')+f'_{os.getpid()}.log')
        self.path.parent.mkdir(parents=True,exist_ok=True);self.f=self.path.open('a',encoding='utf-8',buffering=1)
    def __call__(self,s):
        text=now()+' '+s;print(text,flush=True);self.f.write(text+'\n')
def scores(y,p,den):
    y=np.asarray(y,float);p=np.asarray(p,float).reshape(-1);need(y.shape==p.shape and np.isfinite(y).all() and np.isfinite(p).all(),'Invalid predictions/labels')
    e=y-p;sst=float(np.square(y-y.mean()).sum());mae=float(np.abs(e).mean())
    return {'R2':1-float(np.square(e).sum())/sst if len(y)>1 and sst>0 else None,'RMSE':float(np.sqrt(np.square(e).mean())),'MAE':mae,'nMAE':mae/den if den>0 else None,'n':len(y)}
def seal(p,fp,names):write(Path(p)/'done.json',{'status':'complete','fingerprint':fp,'at_utc':now(),'files':{n:sha(Path(p)/n) for n in names}})
def completed(p,fp):
    p=Path(p)
    if not (p/'done.json').exists():return False
    d=read(p/'done.json');need(d['fingerprint']==fp and d['status']=='complete','Completed result protocol changed: '+str(p))
    for n,h in d['files'].items():need(Path(n).name==n and (p/n).is_file() and sha(p/n)==h,'Changed completed artifact: '+str(p/n)+'; no result was deleted')
    return True
def record_path(root,mode,phase,t,model,seed=42,pct=100,sample_seed=None,k=0):
    branch='sensitivity_common_input' if mode=='common' else {'baseline':'experiment_1_baseline','budget':'experiment_2_label_budget','mask':'experiment_3_chemical_mask'}[phase]
    p=Path(root)/branch/'runs'/t['site']/t['slug']/model
    return p/(f'p{pct:03}')/f's{sample_seed}' if phase=='budget' else p/f'seed{seed}'/(f'top{k}') if phase=='mask' else p/f'seed{seed}'
def folds(dates):
    from sklearn.model_selection import TimeSeriesSplit
    days=pd.to_datetime(pd.Series(dates),format='mixed').dt.normalize().to_numpy();unique=np.sort(np.unique(days));need(len(unique)>=4,'Not enough distinct historical dates for three-fold temporal CV')
    result=[]
    for tr,va in TimeSeriesSplit(n_splits=3).split(unique):
        a=np.flatnonzero(np.isin(days,unique[tr]));b=np.flatnonzero(np.isin(days,unique[va]));need(days[a].max()<days[b].min(),'CV boundary leakage');result.append((a,b))
    return result
def masked(x,ranking,k):
    z=x.copy();names=ranking[:k];present=[c for c in names if c in x];n=int(x[present].notna().sum().sum()) if present else 0
    prev=[c for c in ranking[:max(0,k-1)] if c in x];previous=int(x[prev].notna().sum().sum()) if prev else 0
    z.loc[:,present]=np.nan
    return z,{'requested_species':names,'available_species':present,'unavailable_species':[c for c in names if c not in x],'new_nan_cells':n,'new_nan_cells_this_step':n-previous,'actually_perturbed':n>0}
def prediction_frame(data,t,ids,split,y,p,model,seed,pct,sample_seed,k,mode):
    y=np.asarray(y,float);p=np.asarray(p,float)
    return pd.DataFrame({'Data Row Index':ids,'Site':t['site'],'Source':t['target'],'Split':split,'Date':data.loc[ids,'Date'].to_numpy(),'Observed':y,'Predicted':p,'Residual':y-p,'Model':model,'Model Seed':seed,'Training Percent':pct,'Sampling Seed':sample_seed,'Top k':k,'Mode':mode})

class FeatureProcessor:
    """Fit observed-only means/SD on current fold. Fixed all-species missing flags."""
    def __init__(self,finite):self.finite=finite
    def fit(self,x):
        a=np.asarray(x,float);self.input_features=list(x.columns);observed=np.isfinite(a);count=observed.sum(axis=0)
        self.keep=count>0;need(self.keep.any(),'All training chemistry missing')
        self.means=np.divide(np.where(observed,a,0).sum(axis=0),count,out=np.zeros(a.shape[1]),where=count>0)
        var=np.divide(np.where(observed,np.square(a-self.means),0).sum(axis=0),count,out=np.zeros(a.shape[1]),where=count>0)
        self.scales=np.sqrt(var)
        eps=np.finfo(np.float64).eps;constant=var<=count*eps*var+np.square(count*self.means*eps)
        self.scales[constant|~np.isfinite(self.scales)|(self.scales==0)]=1
        return self
    def transform(self,x):
        need(list(x.columns)==self.input_features,'Processor feature order changed')
        a=x.to_numpy(float)
        if not self.finite:return a[:,self.keep]
        flags=np.isnan(a).astype(float);z=(a-self.means)/self.scales;z[np.isnan(z)]=0.
        # All-NaN fold columns cannot supply chemical information; finite placeholders remain zero.
        return np.concatenate([z,flags],axis=1)
    def state(self):return {'finite_input':self.finite,'input_features':self.input_features,'observed_training_columns':self.keep,'means':self.means,'scales':self.scales,'missing_flags':'all input species, 1=NaN, computed before zero placeholder' if self.finite else None,'fit_scope':'current selected historical training rows or current CV training fold only'}
