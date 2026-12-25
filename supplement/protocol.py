"""Protocol utilities. No fitting, imputation, target replacement, or clipping."""
from __future__ import annotations
import hashlib, json, math, os, platform, sys
from pathlib import Path
from datetime import datetime, timezone
import numpy as np
import pandas as pd

HERE=Path(__file__).resolve().parent
VENDOR_SOURCE=HERE/'vendor/tabpfn/src'
# The original training used a vendored source snapshot whose package version is
# also 8.1.0. Its implementation differs from the public wheel of that version.
if VENDOR_SOURCE.is_dir():sys.path.insert(0,str(VENDOR_SOURCE))
MODELS=['tabpfn','xgboost','catboost','rf']
METRICS=['nMAE','R2','MAE','RMSE']

def now():return datetime.now(timezone.utc).isoformat()
def read(p):return json.loads(Path(p).read_text(encoding='utf-8-sig'))
def need(test,message):
    if not test:raise RuntimeError(message)

def windows_process_alive(pid):
    """Read process liveness without sending a signal or terminating anything."""
    import ctypes
    from ctypes import wintypes
    kernel=ctypes.WinDLL('kernel32',use_last_error=True)
    kernel.OpenProcess.argtypes=[wintypes.DWORD,wintypes.BOOL,wintypes.DWORD]
    kernel.OpenProcess.restype=wintypes.HANDLE
    kernel.GetExitCodeProcess.argtypes=[wintypes.HANDLE,ctypes.POINTER(wintypes.DWORD)]
    kernel.GetExitCodeProcess.restype=wintypes.BOOL
    kernel.CloseHandle.argtypes=[wintypes.HANDLE]
    handle=kernel.OpenProcess(0x1000,False,int(pid))
    if not handle:return ctypes.get_last_error()==5  # Access denied: conservatively alive.
    try:
        code=wintypes.DWORD()
        return not kernel.GetExitCodeProcess(handle,ctypes.byref(code)) or code.value==259
    finally:kernel.CloseHandle(handle)
def sha(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as f:
        for b in iter(lambda:f.read(1024*1024),b''):h.update(b)
    return h.hexdigest()
def digest(obj):return hashlib.sha256(json.dumps(obj,sort_keys=True,separators=(',',':'),ensure_ascii=True).encode()).hexdigest()
def plain(obj):
    if isinstance(obj,dict):return {str(k):plain(v) for k,v in obj.items()}
    if isinstance(obj,(list,tuple)):return [plain(v) for v in obj]
    if isinstance(obj,Path):return str(obj)
    if hasattr(obj,'tolist'):return plain(obj.tolist())
    if isinstance(obj,float) and not math.isfinite(obj):return None
    return obj
def write(p,obj):
    p=Path(p);p.parent.mkdir(parents=True,exist_ok=True)
    tmp=p.with_name(p.name+'.tmp')
    tmp.write_text(json.dumps(plain(obj),ensure_ascii=False,indent=2,allow_nan=False),encoding='utf-8');tmp.replace(p)
def csv(p,frame):
    p=Path(p);p.parent.mkdir(parents=True,exist_ok=True);tmp=p.with_name(p.name+'.tmp')
    frame.to_csv(tmp,index=False,encoding='utf-8-sig',float_format='%.17g',compression='gzip' if p.name.endswith('.gz') else None);tmp.replace(p)
def inside(path,root=HERE):
    path=Path(path);path=(root/path).resolve() if not path.is_absolute() else path.resolve()
    need(path.is_relative_to(root.resolve()),'Asset path leaves the supplied package: '+str(path))
    return path

class Lock:
    def __init__(self,path):self.path=Path(path)
    def __enter__(self):
        self.path.parent.mkdir(parents=True,exist_ok=True);self.f=self.path.open('a+b')
        self.f.seek(0,2)
        if not self.f.tell():self.f.write(b'0');self.f.flush()
        self.f.seek(0)
        try:
            if os.name=='nt':
                import msvcrt
                msvcrt.locking(self.f.fileno(),msvcrt.LK_NBLCK,1)
            else:
                import fcntl
                fcntl.flock(self.f.fileno(),fcntl.LOCK_EX|fcntl.LOCK_NB)
        except OSError as e:
            self.f.close();raise RuntimeError('Another run owns '+str(self.path)) from e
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

def scores(y,p,sd):
    y=np.asarray(y,float);p=np.asarray(p,float).reshape(-1)
    need(y.shape==p.shape and np.isfinite(y).all() and np.isfinite(p).all(),'Nonfinite reference/prediction or wrong prediction length')
    need(sd>0 and math.isfinite(sd),'Invalid fixed historical normalizer')
    e=y-p;ss=float(np.square(y-y.mean()).sum())
    return {'nMAE':float(np.abs(e).mean()/sd),'R2':float(1-np.square(e).sum()/ss) if ss>0 else None,
            'MAE':float(np.abs(e).mean()),'RMSE':float(np.sqrt(np.square(e).mean()))}

def transform(frame,state):
    if state is None:return frame
    need(list(frame.columns)==state['input_features'],'Saved preprocessor feature order mismatch')
    a=frame.to_numpy(float);keep=np.asarray(state['observed_training_columns'],bool)
    need(len(keep)==a.shape[1],'Invalid saved preprocessor keep mask')
    if not state['finite_input']:return a[:,keep]
    # Retained for audit compatibility; primary assets should all use native NaN inputs.
    means=np.asarray(state['means'],float);scales=np.asarray(state['scales'],float)
    flags=np.isnan(a).astype(float);z=(a-means)/scales;z[np.isnan(z)]=0.
    return np.concatenate([z,flags],axis=1)

def mask(frame,species):
    z=frame.copy();present=[s for s in species if s in frame.columns]
    effective=[s for s in present if frame[s].notna().any()]
    count=int(frame[present].notna().to_numpy().sum()) if present else 0
    affected=int(frame[present].notna().any(axis=1).sum()) if present else 0
    if present:z.loc[:,present]=np.nan
    return z,{'requested_species':'|'.join(species),'available_species':'|'.join(present),'masked_species':'|'.join(effective),
              'n_effective_species':len(effective),'masked_cells':count,'affected_test_samples':affected,'actually_perturbed':count>0}

def verify_metrics(current,stored,cfg,label):
    for k in METRICS:
        a=current[k];b=stored[k]
        need((a is None and b is None) or (a is not None and b is not None and np.isclose(a,b,rtol=cfg['metric_rtol'],atol=cfg['metric_atol'])),f'{label} metric {k} differs: restored={a}, archived={b}. No results accepted; no refit or tolerance override.')

def check_predictions(pred,expected,y,sd,stored,cfg):
    need(np.isfinite(pred).all(),'Restored predictions are not finite')
    maxdiff=float(np.abs(pred-expected).max());tol=cfg['prediction_absolute_tolerance']+cfg['prediction_sigma_relative_tolerance']*max(1.,sd)
    need(maxdiff<=tol,f'Restored unmasked predictions differ: maximum absolute difference={maxdiff:.12g}, allowed={tol:.12g}. Restore the original software/GPU environment; the program will not refit or relax this check.')
    current=scores(y,pred,sd);verify_metrics(current,stored,cfg,'Restored unmasked')
    return {'passed':True,'max_absolute_difference':maxdiff,'allowed_absolute_difference':tol,'difference_over_sigma_hist':maxdiff/sd,'metrics':current}

def completed(folder,fingerprint):
    folder=Path(folder)
    if not (folder/'done.json').exists():return False
    d=read(folder/'done.json');need(d['fingerprint']==fingerprint and d['status']=='complete','Completed record belongs to another protocol: '+str(folder))
    for name,h in d['files'].items():
        p=inside(folder/name,folder)
        need(p.is_file() and sha(p)==h,'Completed output changed or missing: '+str(p))
    return True

def environment(models,check=True):
    import importlib.metadata as meta
    import importlib.util
    cfg=read(HERE/'config.json');needed=['numpy','pandas','scipy','scikit-learn','joblib']
    needed+=['xgboost'] if 'xgboost' in models else []
    needed+=['catboost'] if 'catboost' in models else []
    needed+=['torch','safetensors','einops','huggingface-hub','pydantic','pydantic-settings','tqdm','filelock','lightgbm'] if 'tabpfn' in models else []
    module_names={'scikit-learn':'sklearn','huggingface-hub':'huggingface_hub','pydantic-settings':'pydantic_settings'}
    versions={};missing=[]
    for name in needed:
        try:
            versions[name]=meta.version(name)
            if importlib.util.find_spec(module_names.get(name,name.replace('-','_'))) is None:missing.append(name)
        except meta.PackageNotFoundError:missing.append(name)
    if check:
        need(sys.version_info[:2]>=(3,11),'Use an existing Python 3.11 or newer environment, for example the existing my_env_clean environment')
        need(not missing,'Required packages are missing from the current environment: '+', '.join(missing)+'. No packages were installed or upgraded; select an existing environment that has these dependencies, or run only the available models using --models.')
    differences={p:{'current':v,'original_training':cfg['training_versions'][p]} for p,v in versions.items() if p in cfg['training_versions'] and v not in cfg['training_versions'][p]}
    result={'python':platform.python_version(),'platform':platform.platform(),'packages':versions,'missing_packages':missing,
            'version_differences_from_training':differences,'environment_policy':'use the current environment without installation or upgrades; require stable repeated current-environment controls and exact immutable inputs; record TabPFN archive drift separately; retain strict CPU archive checks'}
    if 'tabpfn' in models:
        spec=importlib.util.find_spec('tabpfn')
        if check:
            need(spec is not None and spec.origin is not None and Path(spec.origin).resolve().is_relative_to(VENDOR_SOURCE.resolve()),'TabPFN must be imported from the supplied original training source in vendor/tabpfn/src')
        result['tabpfn_source']=str(Path(spec.origin).resolve()) if spec and spec.origin else None
        result['tabpfn_source_manifest_sha256']=sha(HERE/'vendor/tabpfn/ORIGINAL_SOURCE_MANIFEST.json')
        try:versions['tabpfn_distribution_metadata']=meta.version('tabpfn')
        except meta.PackageNotFoundError:versions['tabpfn_distribution_metadata']='not installed; supplied original source is used'
        result['tabpfn_source_declared_version']='8.1.0 original training snapshot'
        import torch
        if check:need(torch.cuda.is_available(),'TabPFN requires a visible CUDA GPU; CPU fallback is disabled for these archived states')
        try:
            import tabpfn
            if check:need(hasattr(tabpfn,'TabPFNRegressor'),'Existing dependencies cannot import the supplied TabPFN regressor')
        except Exception as e:raise RuntimeError('Cannot import the original TabPFN source with the existing dependencies: '+str(e)+'. The environment was not modified.') from e
        result.update(CUDA=torch.version.cuda,GPU=torch.cuda.get_device_name(0) if torch.cuda.is_available() else None)
    return result
