#!/usr/bin/env python3
"""Real-data TabPFN CUDA compatibility check; never substitutes for experiment runs."""
from pathlib import Path
import json
import time
import traceback

def main():
    import numpy as np
    import torch
    import run_experiments as exp
    start=time.perf_counter()
    destination=exp.HERE/'setup_checks/gpu_preflight.json'
    report={'role':'hardware compatibility only; not scientific experiment completion','started_at_utc':exp.now(),
            'torch':torch.__version__,'cuda_runtime':torch.version.cuda}
    try:
        if not torch.cuda.is_available():raise RuntimeError('CUDA is unavailable. Do not launch the paid full job until the GPU environment works.')
        torch.set_num_threads(2);torch.set_num_interop_threads(1)
        cfg,tasks,data,*_=exp.validate_inputs()
        checkpoint=exp.HERE/'models/tabpfn-v3-regressor-v3_default.ckpt'
        if exp.sha(checkpoint)!=cfg['checkpoint_sha256']:raise RuntimeError('Checkpoint hash mismatch')
        a=torch.ones((32,32),device='cuda');b=a@a;torch.cuda.synchronize()
        assert torch.isfinite(b).all()
        from tabpfn import TabPFNRegressor
        task=tasks[0];ids=exp.selected_ids(task,10,cfg['sampling_seeds'][0])
        features=[f for f in task['features'] if data.loc[ids,f].notna().any()]
        model=TabPFNRegressor(**cfg['tabpfn'],model_path=str(checkpoint),device='cuda',random_state=cfg['model_seed'])
        model.fit(data.loc[ids,features].astype(float),data.loc[ids,task['target']].astype(float))
        pred=np.asarray(model.predict(data.loc[task['test_ids'],features].astype(float)),float)
        torch.cuda.synchronize()
        assert np.isfinite(pred).all() and int(model.n_estimators_)==8
        report.update(status='passed',gpu=torch.cuda.get_device_name(0),site=task['site'],source=task['target'],
                      actual_train_samples=len(ids),test_samples=len(pred),n_estimators=8,
                      elapsed_seconds=time.perf_counter()-start,peak_torch_memory_bytes=torch.cuda.max_memory_allocated())
        exp.write_json(destination,report)
        print(json.dumps(report,ensure_ascii=False,indent=2))
    except Exception:
        report.update(status='failed',error=traceback.format_exc(),elapsed_seconds=time.perf_counter()-start)
        exp.write_json(destination,report)
        raise

if __name__=='__main__':main()
