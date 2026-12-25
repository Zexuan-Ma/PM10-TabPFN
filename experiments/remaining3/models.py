from __future__ import annotations
import copy,gc,random,warnings
from pathlib import Path
import numpy as np
import common as C

NEURAL={'mlp','ft_transformer'}
FINITE={'svr','ridge','knn','mlp','ft_transformer'}
def set_seed(seed):
    import torch
    random.seed(seed);np.random.seed(seed);torch.manual_seed(seed);torch.set_num_threads(2)
    if torch.cuda.is_available():torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.benchmark=False;torch.backends.cudnn.deterministic=True;torch.set_float32_matmul_precision('highest')

class Bundle:
    def __init__(self,kind,params,seed,mode,checkpoint,threads=2):
        self.kind=kind;self.params=copy.deepcopy(params);self.seed=seed;self.mode=mode;self.checkpoint=str(checkpoint);self.threads=threads
        self.proc=C.FeatureProcessor(mode=='common' or kind in FINITE)
    def build_nn(self,d):
        import torch
        p=self.params
        if self.kind=='mlp':
            from rtdl_revisiting_models import MLP
            return MLP(d_in=d,d_out=1,n_blocks=p['n_blocks'],d_block=p['d_block'],dropout=p['dropout'])
        from rtdl_revisiting_models import FTTransformer
        return FTTransformer(n_cont_features=d,cat_cardinalities=[],d_out=1,n_blocks=p['n_blocks'],d_block=p['d_block'],attention_n_heads=4,
           attention_dropout=p['attention_dropout'],ffn_d_hidden=None,ffn_d_hidden_multiplier=4/3,ffn_dropout=p['ffn_dropout'],residual_dropout=0.)
    def forward(self,x):return self.model(x,None).squeeze(-1) if self.kind=='ft_transformer' else self.model(x).squeeze(-1)
    def fit(self,x,y,xval=None,yval=None,epochs=None,max_epochs=200,patience=20,curve=None,processor=None):
        set_seed(self.seed)
        self.proc=copy.deepcopy(processor) if processor is not None else self.proc.fit(x)
        z=self.proc.transform(x);y=np.asarray(y,float)
        self.ymean=float(y.mean()) if self.kind in FINITE else 0.;self.ysd=float(np.std(y)) if self.kind in FINITE else 1.
        if self.ysd==0:self.ysd=1.
        target=(y-self.ymean)/self.ysd;p=copy.deepcopy(self.params)
        if self.kind in NEURAL:
            import torch
            self.device='cuda';self.model=self.build_nn(z.shape[1]).to(self.device)
            params=self.model.make_parameter_groups() if self.kind=='ft_transformer' else self.model.parameters()
            optimizer=torch.optim.AdamW(params,lr=p['learning_rate'],weight_decay=p['weight_decay'])
            xx=torch.as_tensor(z,dtype=torch.float32,device=self.device);yy=torch.as_tensor(target,dtype=torch.float32,device=self.device)
            vx=torch.as_tensor(self.proc.transform(xval),dtype=torch.float32,device=self.device) if xval is not None else None
            vy=torch.as_tensor((np.asarray(yval,float)-self.ymean)/self.ysd,dtype=torch.float32,device=self.device) if yval is not None else None
            count=epochs if epochs is not None else max_epochs;best=float('inf');best_state=None;self.best_epoch=1;stale=0
            for epoch in range(1,count+1):
                self.model.train();order=torch.randperm(len(xx),device=self.device);loss_sum=0.
                for ix in order.split(min(p['batch_size'],len(xx))):
                    optimizer.zero_grad(set_to_none=True);loss=torch.square(self.forward(xx[ix])-yy[ix]).mean();C.need(torch.isfinite(loss).item(),'Nonfinite neural training loss')
                    loss.backward();torch.nn.utils.clip_grad_norm_(self.model.parameters(),1.);optimizer.step();loss_sum+=float(loss.detach())*len(ix)
                self.model.eval()
                with torch.no_grad():val=float(torch.square(self.forward(vx)-vy).mean()) if vx is not None else None
                if curve is not None:curve.append({'epoch':epoch,'training_scaled_MSE':loss_sum/len(xx),'validation_scaled_MSE':val})
                if val is not None:
                    if val<best-1e-10:
                        best=val;self.best_epoch=epoch;stale=0;best_state={k:v.detach().cpu().clone() for k,v in self.model.state_dict().items()}
                    else:stale+=1
                    if stale>=patience:break
                else:self.best_epoch=epoch
            if best_state is not None:self.model.load_state_dict(best_state)
            self.model.eval();return self
        if self.kind=='xgboost':
            from xgboost import XGBRegressor
            self.model=XGBRegressor(objective='reg:squarederror',tree_method='hist',device='cpu',n_jobs=self.threads,random_state=self.seed,verbosity=0,**p)
        elif self.kind=='catboost':
            from catboost import CatBoostRegressor
            self.model=CatBoostRegressor(loss_function='RMSE',task_type='CPU',thread_count=self.threads,random_seed=self.seed,nan_mode='Min',allow_writing_files=False,verbose=False,**p)
        elif self.kind in ('rf','extra_trees'):
            from sklearn.ensemble import RandomForestRegressor,ExtraTreesRegressor
            cls=RandomForestRegressor if self.kind=='rf' else ExtraTreesRegressor
            self.model=cls(criterion='squared_error',n_jobs=self.threads,random_state=self.seed,**p)
        elif self.kind=='lightgbm':
            from lightgbm import LGBMRegressor
            self.model=LGBMRegressor(objective='regression',n_jobs=self.threads,random_state=self.seed,verbosity=-1,deterministic=True,force_col_wise=True,subsample_freq=1,**p)
        elif self.kind=='svr':
            from sklearn.svm import SVR
            self.model=SVR(kernel='rbf',cache_size=256,**p)
        elif self.kind=='ridge':
            from sklearn.linear_model import Ridge
            self.model=Ridge(solver='svd',**p)
        elif self.kind=='knn':
            from sklearn.neighbors import KNeighborsRegressor
            C.need(p['n_neighbors']<=len(z),'KNN candidate infeasible for current CV training size')
            self.model=KNeighborsRegressor(algorithm='brute',n_jobs=self.threads,**p)
        elif self.kind=='tabpfn':
            from tabpfn import TabPFNRegressor
            self.model=TabPFNRegressor(model_path=self.checkpoint,device='cuda',random_state=self.seed,**p)
        else:raise ValueError(self.kind)
        with warnings.catch_warnings():
            warnings.filterwarnings('ignore',message='X does not have valid feature names')
            self.model.fit(z,target)
        return self
    def predict(self,x):
        z=self.proc.transform(x)
        if self.kind in NEURAL:
            import torch
            self.model.eval()
            with torch.no_grad():pred=self.forward(torch.as_tensor(z,dtype=torch.float32,device=self.device)).cpu().numpy()
        else:
            with warnings.catch_warnings():
                warnings.filterwarnings('ignore',message='X does not have valid feature names')
                pred=self.model.predict(z)
        pred=np.asarray(pred,float).reshape(-1)*self.ysd+self.ymean
        C.need(np.isfinite(pred).all(),'Nonfinite model predictions');return pred
    def save(self,folder):
        import joblib
        folder=Path(folder);meta={'kind':self.kind,'params':self.params,'seed':self.seed,'mode':self.mode,'checkpoint':self.checkpoint,'threads':self.threads,'ymean':self.ymean,'ysd':self.ysd,'input_dimensions':len(self.proc.input_features)*(2 if self.proc.finite else 1)}
        C.write(folder/'model_config.json',meta);C.write(folder/'preprocessing.json',self.proc.state());joblib.dump(self.proc,folder/'processor.joblib')
        if self.kind in NEURAL:
            import torch
            torch.save({k:v.cpu() for k,v in self.model.state_dict().items()},folder/'network.pt');files=['network.pt']
        elif self.kind=='tabpfn':self.model.save_fit_state(folder/'model.tabpfn_fit');files=['model.tabpfn_fit']
        else:joblib.dump(self.model,folder/'model.joblib',compress=3);files=['model.joblib']
        return ['model_config.json','preprocessing.json','processor.joblib']+files
    @classmethod
    def load(cls,folder,checkpoint=None):
        import joblib
        folder=Path(folder);m=C.read(folder/'model_config.json');obj=cls(m['kind'],m['params'],m['seed'],m['mode'],checkpoint or m['checkpoint'],m['threads'])
        obj.proc=joblib.load(folder/'processor.joblib');obj.ymean=m['ymean'];obj.ysd=m['ysd'];set_seed(obj.seed)
        if obj.kind in NEURAL:
            import torch
            obj.device='cuda';obj.model=obj.build_nn(m['input_dimensions']).to(obj.device);obj.model.load_state_dict(torch.load(folder/'network.pt',map_location='cuda',weights_only=True));obj.model.eval()
        elif obj.kind=='tabpfn':
            from tabpfn import TabPFNRegressor
            # Saved in the same run directory/environment; checkpoint path is locked at launch.
            obj.model=TabPFNRegressor.load_from_fit_state(folder/'model.tabpfn_fit',device='cuda')
        else:obj.model=joblib.load(folder/'model.joblib')
        return obj
    def close(self,aggressive=False):
        if hasattr(self,'model'):del self.model
        # Refcounting releases this estimator; avoid millions of full-GC/cache flushes.
        if aggressive:gc.collect()
        if aggressive and self.kind in C.GPU_MODELS:
            import torch
            torch.cuda.empty_cache()
