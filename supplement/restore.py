"""Restore original estimators without fitting any estimator or preprocessor."""
from __future__ import annotations
import copy,gc,json,os,random,tempfile,zipfile
from pathlib import Path
import numpy as np
import protocol as P

def relocate_state(source,checkpoint,cache):
    """Change only the checkpoint path in a verified, derived fit-state cache."""
    key=P.digest({'source_sha256':P.sha(source),'checkpoint':checkpoint.as_posix()})
    target=Path(cache)/(key+'.tabpfn_fit');target.parent.mkdir(parents=True,exist_ok=True)
    with zipfile.ZipFile(source) as src:
        entries=src.infolist();names=[item.filename for item in entries]
        P.need(len(names)==len(set(names)),'Duplicate fit-state archive members')
        candidates=[n for n in names if n.replace('\\','/')=='init_params.json']
        P.need(len(candidates)==1,'Expected exactly one init_params.json in fit state')
        name=candidates[0]
        # Read before writing. writestr mutates its ZipInfo argument, so passing
        # source entries directly would invalidate the source reader's offsets.
        payload={item.filename:src.read(item) for item in entries}
        archive_comment=src.comment
    params=json.loads(payload[name]);params['model_path']=checkpoint.as_posix()

    def matches(path):
        try:
            with zipfile.ZipFile(path) as dst:
                if dst.namelist()!=names:return False
                for member in names:
                    content=dst.read(member)  # Also checks each member's CRC.
                    if member==name:
                        if json.loads(content)!=params:return False
                    elif content!=payload[member]:return False
            return True
        except (OSError,zipfile.BadZipFile,UnicodeError,ValueError,KeyError,EOFError):
            return False

    if not target.exists() or not matches(target):
        fd,tmp_name=tempfile.mkstemp(prefix=key+'.',suffix='.tmp',dir=target.parent)
        os.close(fd);tmp=Path(tmp_name)
        try:
            with zipfile.ZipFile(tmp,'w',zipfile.ZIP_DEFLATED) as dst:
                dst.comment=archive_comment
                for item in entries:
                    content=json.dumps(params).encode('utf-8') if item.filename==name else payload[item.filename]
                    dst.writestr(copy.copy(item),content)
            P.need(matches(tmp),'Relocation changed the fitted payload or checkpoint path')
            tmp.replace(target)
        finally:
            tmp.unlink(missing_ok=True)
    return target

class Restored:
    def __init__(self,asset,output,threads=2,device='cuda'):
        self.asset=asset;self.kind=asset['model'];self.threads=threads
        folder=P.inside(asset['relative_model_dir']);model_file=folder/asset['model_file']
        P.need(P.sha(model_file)==asset['model_sha256'],'Saved model SHA-256 mismatch '+str(model_file))
        for name,h in asset['file_hashes'].items():P.need(P.sha(P.inside(folder/name,folder))==h,'Saved asset changed '+str(folder/name))
        if self.kind=='tabpfn':
            import torch
            from tabpfn import TabPFNRegressor
            seed=int(asset['model_seed']);random.seed(seed);np.random.seed(seed);torch.manual_seed(seed)
            if torch.cuda.is_available():torch.cuda.manual_seed_all(seed)
            torch.set_num_threads(threads);torch.backends.cudnn.benchmark=False;torch.backends.cudnn.deterministic=True;torch.set_float32_matmul_precision('highest')
            ckpt=P.HERE/'weights/tabpfn-v3-regressor-v3_default.ckpt'
            P.need(P.sha(ckpt)==P.read(P.HERE/'config.json')['checkpoint_sha256'],'Wrong TabPFN checkpoint')
            state=relocate_state(model_file,ckpt,Path(output)/'restored_fit_cache')
            self.model=TabPFNRegressor.load_from_fit_state(state,device=device)
        elif self.kind=='xgboost' and model_file.suffix=='.ubj':
            from xgboost import XGBRegressor
            self.model=XGBRegressor();self.model.load_model(model_file);self.model.set_params(n_jobs=threads,device='cpu')
        else:
            import joblib
            self.model=joblib.load(model_file)
            if self.kind in ['rf','xgboost']:self.model.set_params(n_jobs=threads)
    def predict(self,frame):
        z=P.transform(frame,self.asset['preprocessing_state'])
        p=self.model.predict(z,thread_count=self.threads) if self.kind=='catboost' else self.model.predict(z)
        target=self.asset['target_transform']
        return np.asarray(p,float).reshape(-1)*target['ysd']+target['ymean']
    def close(self):
        del self.model;gc.collect()
        if self.kind=='tabpfn':
            import torch
            torch.cuda.empty_cache()
