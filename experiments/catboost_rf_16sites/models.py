"""CPU CatBoost and random forest with native numerical missing-value handling."""
from __future__ import annotations
import copy,random
from pathlib import Path
import numpy as np
import common as C

NEURAL=set()
FINITE=set()

class Bundle:
    def __init__(self,kind,params,seed,mode='primary',checkpoint=None,threads=2):
        C.need(kind in C.MODELS and mode=='primary','Only the two native-NaN CPU pipelines are supported')
        self.kind=kind;self.params=copy.deepcopy(params);self.seed=seed;self.mode=mode
        self.checkpoint='not_required';self.threads=threads;self.proc=C.FeatureProcessor(False)
        self.ymean=0.;self.ysd=1.

    def fit(self,x,y,processor=None,**unused):
        random.seed(self.seed);np.random.seed(self.seed)
        self.proc=copy.deepcopy(processor) if processor is not None else self.proc.fit(x)
        z=self.proc.transform(x);y=np.asarray(y,float)
        C.need(np.isfinite(y).all(),'Missing or infinite reference label; never zero-fill')
        C.need(not np.isinf(z).any(),'Infinite chemical measurement')
        if self.kind=='catboost':
            from catboost import CatBoostRegressor
            self.model=CatBoostRegressor(loss_function='RMSE',task_type='CPU',thread_count=self.threads,
                random_seed=self.seed,nan_mode='Min',allow_const_label=True,allow_writing_files=False,
                verbose=False,**copy.deepcopy(self.params))
        else:
            from sklearn.ensemble import RandomForestRegressor
            self.model=RandomForestRegressor(criterion='squared_error',bootstrap=True,
                random_state=self.seed,n_jobs=self.threads,**copy.deepcopy(self.params))
        self.model.fit(z,y)
        return self

    def predict(self,x):
        pred=np.asarray(self.model.predict(self.proc.transform(x)),float).reshape(-1)
        C.need(np.isfinite(pred).all(),'Nonfinite prediction')
        # Preserve signed predictions exactly as in the existing benchmark.
        return pred

    def save(self,folder):
        import joblib
        folder=Path(folder)
        C.write(folder/'model_config.json',{'kind':self.kind,'params':self.params,'seed':self.seed,
            'mode':self.mode,'checkpoint':self.checkpoint,'threads':self.threads,'ymean':0.,'ysd':1.,
            'input_dimensions':int(self.proc.keep.sum()),'target_transform':'none',
            'prediction_postprocessing':'none; signed predictions are not clipped'})
        C.write(folder/'preprocessing.json',self.proc.state())
        joblib.dump(self.proc,folder/'processor.joblib')
        joblib.dump(self.model,folder/'model.joblib',compress=3)
        return ['model_config.json','preprocessing.json','processor.joblib','model.joblib']

    @classmethod
    def load(cls,folder,checkpoint=None):
        import joblib
        folder=Path(folder);m=C.read(folder/'model_config.json')
        obj=cls(m['kind'],m['params'],m['seed'],m['mode'],threads=m['threads'])
        obj.proc=joblib.load(folder/'processor.joblib');obj.model=joblib.load(folder/'model.joblib')
        return obj

    def close(self,aggressive=False):
        if hasattr(self,'model'):del self.model
