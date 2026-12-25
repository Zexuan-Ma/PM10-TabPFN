#!/usr/bin/env python3
"""Portable, resumable PM10 retrospective chronological experiments 1 and 2."""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timezone
import gc
import hashlib
import importlib.metadata
import json
import math
import multiprocessing
from multiprocessing.connection import wait as wait_connections
import os
from pathlib import Path
import platform
import random
import signal
import sys
import time
import traceback

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE / "vendor" / "tabpfn" / "src"))
for key in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ.setdefault(key, "2")
os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("HF_HUB_DISABLE_TELEMETRY", "1")
os.environ.setdefault("TABPFN_DISABLE_TELEMETRY", "1")


def now():
    return datetime.now(timezone.utc).isoformat()


def sha(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for b in iter(lambda: f.read(1024 * 1024), b""):
            h.update(b)
    return h.hexdigest()


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8-sig"))


def clean(v):
    if isinstance(v, dict): return {str(k): clean(x) for k, x in v.items()}
    if isinstance(v, (list, tuple)): return [clean(x) for x in v]
    if hasattr(v, "item"): return clean(v.item())
    if isinstance(v, float) and not math.isfinite(v): return None
    return v


def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_name(path.name + ".tmp")
    temp.write_text(json.dumps(clean(value), ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8")
    temp.replace(path)


def write_csv(frame, path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_name(path.name + ".tmp")
    frame.to_csv(temp, index=False, encoding="utf-8-sig", float_format="%.17g",
                 compression="gzip" if path.name.endswith(".gz") else None)
    temp.replace(path)


class Log:
    def __init__(self, root):
        p = root / "logs" / (datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S") + f"_{os.getpid()}.log")
        p.parent.mkdir(parents=True, exist_ok=True)
        self.handle = p.open("a", encoding="utf-8", buffering=1)
        self.path = p

    def __call__(self, msg):
        text = f"{now()} {msg}"
        print(text, flush=True)
        self.handle.write(text + "\n")


class Lock:
    """OS-managed advisory lock; crashes release it, stale JSON never blocks resumption."""
    def __init__(self, path): self.path = path; self.handle = None

    def __enter__(self):
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.handle = self.path.open("a+b")
        self.handle.seek(0, 2)
        if self.handle.tell() == 0:
            self.handle.write(b"0"); self.handle.flush()
        self.handle.seek(0)
        try:
            if os.name == "nt":
                import msvcrt
                msvcrt.locking(self.handle.fileno(), msvcrt.LK_NBLCK, 1)
            else:
                import fcntl
                fcntl.flock(self.handle.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError as e:
            self.handle.close()
            raise RuntimeError("Another process holds this output directory. Do not start a second copy.") from e
        return self

    def __exit__(self, *_):
        if os.name == "nt":
            import msvcrt
            self.handle.seek(0); msvcrt.locking(self.handle.fileno(), msvcrt.LK_UNLCK, 1)
        else:
            import fcntl
            fcntl.flock(self.handle.fileno(), fcntl.LOCK_UN)
        self.handle.close()


def stable_seed(*parts):
    return int.from_bytes(hashlib.sha256("|".join(map(str, parts)).encode()).digest()[:4], "little")


def selected_ids(task, pct, seed):
    import numpy as np
    if pct == 100: return list(task["train_ids"])
    n = (len(task["train_ids"]) * pct + 99) // 100
    permutation = np.random.default_rng(stable_seed("learning", task["site"], seed)).permutation(task["train_ids"])
    selected = set(map(int, permutation[:n]))
    return [i for i in task["train_ids"] if i in selected]


def validate_inputs():
    import numpy as np
    import pandas as pd
    cfg = read_json(HERE / "config.json")
    manifest = read_json(HERE / "input_manifest.json")
    for relative, expected in manifest["files"].items():
        if sha(HERE / relative) != expected:
            raise ValueError(f"Package input hash mismatch: {relative}")
    tasks = read_json(HERE / "data" / "tasks_69.json")
    data = pd.read_csv(HERE / "data" / "chemistry_and_pmf_labels.csv").set_index("Data Row Index", drop=False)
    data.index.name = None  # Keep the ID column available without pandas label/index ambiguity.
    if not data.index.is_unique: raise ValueError("Duplicate sample IDs")
    dates = pd.to_datetime(data["Date"], format="mixed", errors="raise").dt.normalize()
    sites = {t["site"] for t in tasks}
    assert len(tasks) == 69 and len(sites) == 12
    assert set(data.groupby("Site").size()[lambda x: x >= 100].index) == sites
    known_pairs = set()
    summary, counts, assignments = [], [], []
    for t in tasks:
        key = t["site"], t["target"]
        assert key not in known_pairs; known_pairs.add(key)
        group = data.loc[data.Site.eq(t["site"])].copy()
        group["_day"] = dates.loc[group.index]
        group = group.sort_values(["_day", "Data Row Index"])
        cut = group.iloc[len(group) - math.ceil(len(group) * .2)]["_day"]
        tr = group.index[group._day < cut].astype(int).tolist()
        te = group.index[group._day >= cut].astype(int).tolist()
        assert (tr, te) == (t["train_ids"], t["test_ids"]), key
        assert len(tr) == t["n_train"] and len(te) == t["n_test"]
        assert len(tr) >= 80 and len(te) >= 20
        assert dates.loc[tr].max() < dates.loc[te].min()
        assert np.isfinite(data.loc[tr + te, t["target"]].to_numpy(float)).all()
        assert data.loc[tr, t["target"]].nunique() > 1 and data.loc[te, t["target"]].nunique() > 1
        features = [f for f in cfg["chemistry"] if data.loc[tr, f].notna().any()]
        assert features == t["features"]
        assert not np.isinf(data.loc[tr + te, features].to_numpy(float)).any()
        denom = float(np.std(data.loc[tr, t["target"]].to_numpy(float), ddof=0))
        summary.append({"site":t["site"], "target":t["target"], "n_train":len(tr), "n_test":len(te),
                        "n_features":len(features), "normalization_denominator":denom})
        for pct in cfg["fractions"]:
            for seed in ([None] if pct == 100 else cfg["sampling_seeds"]):
                ids = selected_ids(t, pct, seed)
                assert len(ids) == math.ceil(len(tr) * pct / 100)
                assert not set(ids) & set(te) and set(ids) <= set(tr)
                if dates.loc[ids].nunique() < 4: raise ValueError(f"Insufficient dates: {key} {pct} {seed}")
                assignments.append({"site":t["site"],"target":t["target"],"task_id":t["task_id"],
                                    "nominal_train_percent":pct,"sampling_seed":seed,"train_ids":ids,"test_ids":te})
            counts.append({"site":t["site"],"target":t["target"],"nominal_train_percent":pct,
                           "n_train_pool":len(tr),"n_train_actual":len(ids),"n_test":len(te),
                           "actual_train_percent":100 * len(ids) / len(tr)})
        for seed in cfg["sampling_seeds"]:
            prev = set()
            for pct in sorted(cfg["fractions"]):
                curr = set(selected_ids(t,pct,seed))
                assert prev <= curr
                prev = curr
    return cfg, tasks, data, summary, counts, assignments


def chronological_folds(dates):
    import numpy as np
    import pandas as pd
    from sklearn.model_selection import TimeSeriesSplit
    days = pd.to_datetime(dates, format="mixed", errors="raise").dt.normalize().to_numpy()
    unique = np.sort(np.unique(days))
    if len(unique) < 4: raise ValueError("Three-fold temporal CV needs at least four unique dates")
    folds, detail = [], []
    for k, (tr, va) in enumerate(TimeSeriesSplit(n_splits=3).split(unique), 1):
        a = np.flatnonzero(np.isin(days, unique[tr])); b = np.flatnonzero(np.isin(days, unique[va]))
        assert days[a].max() < days[b].min()
        folds.append((a,b))
        detail.append({"fold":k,"n_train":len(a),"n_validation":len(b),
                       "train_end":str(pd.Timestamp(days[a].max()).date()),
                       "validation_start":str(pd.Timestamp(days[b].min()).date())})
    return folds, detail


def scores(y, p, denominator):
    import numpy as np
    y, p = np.asarray(y, float), np.asarray(p, float).reshape(-1)
    if y.shape != p.shape or not np.isfinite(y).all() or not np.isfinite(p).all():
        raise ValueError("Nonfinite or mismatched predictions")
    sst = float(np.square(y-y.mean()).sum()); mae = float(np.abs(y-p).mean())
    return {"R2":1-float(np.square(y-p).sum())/sst if len(y)>1 and sst>0 else None,
            "RMSE":float(np.sqrt(np.square(y-p).mean())),"MAE":mae,
            "nMAE":mae/denominator if denominator>0 else None,"n":len(y)}


def environment():
    import torch
    packages = {}
    for name in ["numpy","pandas","scikit-learn","xgboost","torch","scipy","tabpfn"]:
        try: packages[name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError: packages[name] = "not installed (source bundled)"
    return {"python":platform.python_version(),"system":platform.platform(),"packages":packages,
            "cuda_available":torch.cuda.is_available(),"torch_cuda":torch.version.cuda,
            "gpu":torch.cuda.get_device_name(0) if torch.cuda.is_available() else None}


def record_ok(folder, fingerprint):
    done = folder / "done.json"
    if not done.exists(): return False
    d = read_json(done)
    if d["run_fingerprint"] != fingerprint:
        raise ValueError(f"Existing run has a different protocol/environment: {folder}. Use a new output directory.")
    for name, expected in d["files"].items():
        p = folder / name
        if not p.is_file() or sha(p) != expected:
            raise ValueError(f"Completed result is missing or altered: {p}. Existing results have been preserved.")
    return True


def seal(folder, fingerprint, files):
    write_json(folder/"done.json", {"status":"complete","completed_at_utc":now(),
                                  "run_fingerprint":fingerprint,"files":{n:sha(folder/n) for n in files}})


def fit_condition(root, task, model_key, pct, seed, cfg, data, runtime, fingerprint, log, folder):
    import numpy as np
    import pandas as pd
    if record_ok(folder, fingerprint): return False
    folder.mkdir(parents=True, exist_ok=True)
    started = time.perf_counter()
    ids = selected_ids(task,pct,seed)
    features = [f for f in task["features"] if data.loc[ids,f].notna().any()]
    excluded = [f for f in task["features"] if f not in features]
    if not features: raise ValueError("No observed training feature in current sample")
    x = data.loc[ids,features].astype(float); y = data.loc[ids,task["target"]].astype(float)
    xt = data.loc[task["test_ids"],features].astype(float); yt = data.loc[task["test_ids"],task["target"]].astype(float)
    denominator = float(np.std(data.loc[task["train_ids"],task["target"]].to_numpy(float), ddof=0))
    assignment = {"site":task["site"],"target":task["target"],"task_id":task["task_id"],
                  "nominal_train_percent":pct,"sampling_seed":seed,"train_ids":ids,"test_ids":task["test_ids"],
                  "features":features,"excluded_all_missing_features":excluded,
                  "normalization_denominator":denominator,"normalization_ddof":0,
                  "normalization_definition":"SD of complete historical reference labels, scoring only"}
    write_json(folder/"condition_inputs.json",assignment)
    log(f"START {task['site']} | {task['target']} | {model_key} | {pct}% | seed={seed} | train={len(ids)} test={len(yt)}")
    extra = {}; files = ["condition_inputs.json","predictions.csv.gz","metrics.json"]
    model = None
    if model_key == "xgboost":
        from xgboost import XGBRegressor
        folds, cv_summary = chronological_folds(data.loc[ids,"Date"])
        splits = []
        for k,(tr,va) in enumerate(folds,1):
            for role, positions in [("train",tr),("validation",va)]:
                splits += [{"Data Row Index":ids[int(i)],"Fold":k,"Role":role,"Date":data.loc[ids[int(i)],"Date"]} for i in positions]
        write_csv(pd.DataFrame(splits),folder/"cv_splits.csv")
        write_json(folder/"cv_summary.json",{"n_splits":3,"budget_only":True,"same_day_groups_preserved":True,"folds":cv_summary})
        candidates = read_json(HERE/"data"/"xgboost_candidates_32.json")
        def estimator(params):
            return XGBRegressor(objective="reg:squarederror",tree_method="hist",device=runtime["xgb_device"],
                                n_jobs=cfg["xgboost"]["threads_per_fit"],random_state=cfg["model_seed"],verbosity=0,**params)
        def evaluate(k, params):
            start = time.perf_counter(); losses=[]
            for a,b in folds:
                obj=estimator(params); obj.fit(x.iloc[a],y.iloc[a],verbose=False)
                p=np.asarray(obj.predict(x.iloc[b]),float)
                if not np.isfinite(p).all(): raise ValueError("Nonfinite CV predictions")
                losses.append(float(np.sqrt(np.square(y.iloc[b].to_numpy()-p).mean())))
            return {"candidate_id":k,**params,**{f"fold_{i+1}_RMSE":v for i,v in enumerate(losses)},
                    "mean_RMSE":float(np.mean(losses)),"candidate_seconds":time.perf_counter()-start}
        tuning_file=folder/"tuning_results.csv"
        rows=[]
        # Preserve and reuse independently completed candidates after an interruption.
        if tuning_file.exists():
            cached=pd.read_csv(tuning_file)
            for r in cached.to_dict("records"):
                k=int(r["candidate_id"])
                if not (0<=k<len(candidates)): raise ValueError("Invalid cached candidate ID")
                if any(not np.isclose(float(r[key]),float(v),rtol=0,atol=1e-14) for key,v in candidates[k].items()):
                    raise ValueError("Cached tuning parameters changed")
                rows.append(r)
        existing={int(r["candidate_id"]) for r in rows}
        workers=1 if runtime["xgb_device"].startswith("cuda") else cfg["xgboost"]["candidate_workers"]
        with ThreadPoolExecutor(max_workers=workers) as pool:
            futures=[pool.submit(evaluate,k,p) for k,p in enumerate(candidates) if k not in existing]
            for future in as_completed(futures):
                rows.append(future.result())
                write_csv(pd.DataFrame(rows).sort_values("candidate_id"),tuning_file)
        tuning=pd.DataFrame(rows).sort_values(["mean_RMSE","candidate_id"],kind="stable")
        assert len(tuning)==32 and tuning.candidate_id.nunique()==32
        tuning["rank"]=np.arange(1,33); write_csv(tuning,tuning_file)
        best_id=int(tuning.iloc[0].candidate_id); best=candidates[best_id]
        model=estimator(best); model.fit(x,y,verbose=False)
        actual_device=json.loads(model.get_booster().save_config())["learner"]["generic_param"]["device"]
        if runtime["xgb_device"]=="cuda" and not actual_device.startswith("cuda"):
            raise RuntimeError("XGBoost fell back from requested CUDA. Result not marked complete; check GPU/runtime.")
        p_train=np.asarray(model.predict(x),float); p_test=np.asarray(model.predict(xt),float)
        model.save_model(folder/"model.ubj")
        extra={"selected_params":best,"best_candidate_id":best_id,"best_cv_mean_RMSE":float(tuning.iloc[0].mean_RMSE),
               "candidate_count":32,"cv_folds":3,"device":runtime["xgb_device"],"actual_device":actual_device}
        files += ["model.ubj","tuning_results.csv","cv_splits.csv","cv_summary.json"]
    else:
        import torch
        from tabpfn import TabPFNRegressor
        random.seed(cfg["model_seed"]); np.random.seed(cfg["model_seed"]); torch.manual_seed(cfg["model_seed"])
        if torch.cuda.is_available(): torch.cuda.manual_seed_all(cfg["model_seed"])
        torch.backends.cudnn.benchmark=False; torch.backends.cudnn.deterministic=True
        torch.set_float32_matmul_precision("highest")
        params={**cfg["tabpfn"],"model_path":str(runtime["checkpoint"]),"device":runtime["tabpfn_device"],"random_state":cfg["model_seed"]}
        model=TabPFNRegressor(**params); model.fit(x,y)
        assert int(model.n_estimators_)==8
        p_train=np.asarray(model.predict(x),float).reshape(-1); p_test=np.asarray(model.predict(xt),float).reshape(-1)
        model.save_fit_state(folder/"model.tabpfn_fit")
        extra={"n_estimators":8,"device":runtime["tabpfn_device"],"checkpoint_sha256":cfg["checkpoint_sha256"]}
        files += ["model.tabpfn_fit"]
    frames=[]
    for split,ii,yy,pp in [("train",ids,y.to_numpy(),p_train),("test",task["test_ids"],yt.to_numpy(),p_test)]:
        frames.append(pd.DataFrame({"Data Row Index":ii,"Site":task["site"],"Source":task["target"],"Split":split,
                                    "Date":data.loc[ii,"Date"].to_numpy(),"Observed":yy,"Predicted":pp,"Residual":yy-pp}))
    metrics={"site":task["site"],"target":task["target"],"task_id":task["task_id"],"model_key":model_key,
             "model":"TabPFN-3" if model_key=="tabpfn" else "Tuned XGBoost","nominal_train_percent":pct,
             "sampling_seed":seed,"n_train":len(ids),"n_train_pool":task["n_train"],"n_test":len(yt),
             "feature_count":len(features),"features":features,"normalization_denominator":denominator,
             "train":scores(y,p_train,denominator),"test":scores(yt,p_test,denominator),
             "run_fingerprint":fingerprint,"model_seed":cfg["model_seed"],
             "elapsed_seconds":time.perf_counter()-started,"completed_at_utc":now(),
             "predictions_file":str((folder/"predictions.csv.gz").relative_to(root)),**extra}
    write_csv(pd.concat(frames,ignore_index=True),folder/"predictions.csv.gz")
    write_json(folder/"metrics.json",metrics); seal(folder,fingerprint,files)
    del model; gc.collect()
    if model_key=="tabpfn":
        import torch
        if torch.cuda.is_available(): torch.cuda.empty_cache()
    log(f"DONE {task['site']} | {task['target']} | {model_key} | {pct}% | R2={metrics['test']['R2']} | seconds={metrics['elapsed_seconds']:.1f}")
    return True


def baseline_folder(root,t,model):
    return root/"experiment_1_baseline"/"runs"/t["site"]/t["slug"]/model


def budget_folder(root,t,pct,seed,model):
    return root/"experiment_2_label_efficiency"/"runs"/t["site"]/t["slug"]/f"p{pct:03}"/("full" if pct==100 else f"s{seed}")/model


def link_full_budget(root,t,model,fingerprint):
    folder=budget_folder(root,t,100,None,model)
    if record_ok(folder,fingerprint): return
    source=baseline_folder(root,t,model)
    if not record_ok(source,fingerprint): raise ValueError("Full-budget baseline not complete")
    folder.mkdir(parents=True,exist_ok=True)
    m=read_json(source/"metrics.json")
    m["baseline_reference"]=str(source.relative_to(root)); m["shared_full_baseline"]=True
    # Model and predictions live once at baseline_reference, relative to output root.
    write_json(folder/"metrics.json",m)
    write_json(folder/"baseline_reference.json",{"directory":m["baseline_reference"],"metrics_sha256":sha(source/"metrics.json")})
    seal(folder,fingerprint,["metrics.json","baseline_reference.json"])


def condition_plan(root, tasks, models, fractions, seeds, include_labels):
    """Build the unchanged scientific conditions, independently of scheduling."""
    plan=[]
    for task in tasks:
        for model in models:
            plan.append((task,model,100,None,baseline_folder(root,task,model)))
    if include_labels:
        for task in tasks:
            for pct in fractions:
                if pct==100: continue
                for seed in seeds:
                    for model in models:
                        plan.append((task,model,pct,seed,budget_folder(root,task,pct,seed,model)))
    return plan


def _model_worker(root, model, tasks, fractions, seeds, include_labels,
                  cfg, data, runtime, fingerprint):
    """One serial model lane; XGBoost retains its own candidate-level CPU parallelism.

    This target is spawned, never forked after the parent has queried CUDA. Each
    lane owns only its model directories and progress file. Only the parent writes
    protocol, shared inputs, global progress and aggregate analysis.
    """
    progress_path=root/f"progress_{model}.json"
    with Lock(root/"worker_locks"/f"{model}.lock"):
        log=Log(root)
        started=time.perf_counter(); new_runs=0
        state={"status":"running","model":model,"pid":os.getpid(),
               "parent_pid":os.getppid(),"started_at_utc":now(),
               "run_fingerprint":fingerprint,"new_fits_this_launch":0}
        try:
            if model=="tabpfn":
                import torch
                # The dedicated GPU lane uses the two CPU cores left beside the
                # three XGBoost candidates x two threads. No second GPU lane.
                torch.set_num_threads(2)
                torch.set_num_interop_threads(1)
            plan=condition_plan(root,tasks,[model],fractions,seeds,include_labels)
            state["selected_conditions"]=len(plan)
            write_json(progress_path,state)
            log(f"WORKER START model={model} pid={os.getpid()} selected_conditions={len(plan)}")
            for index,(task,key,pct,seed,folder) in enumerate(plan,1):
                state.update(updated_at_utc=now(),condition_index=index,site=task["site"],
                             source=task["target"],percent=pct,seed=seed,
                             new_fits_this_launch=new_runs)
                write_json(progress_path,state)
                new_runs+=int(fit_condition(root,task,key,pct,seed,cfg,data,runtime,fingerprint,log,folder))
                if pct==100: link_full_budget(root,task,key,fingerprint)
            state.update(status="selected_conditions_complete",updated_at_utc=now(),
                         new_fits_this_launch=new_runs,elapsed_seconds=time.perf_counter()-started)
            write_json(progress_path,state)
            log(f"WORKER DONE model={model} new_fits={new_runs}")
        except BaseException as exc:
            state.update(status="interrupted" if isinstance(exc,KeyboardInterrupt) else "failed",
                         updated_at_utc=now(),new_fits_this_launch=new_runs,
                         error=str(exc),elapsed_seconds=time.perf_counter()-started)
            write_json(progress_path,state)
            log(traceback.format_exc())
            raise
        finally:
            log.handle.close()


def run_model_lanes(root,tasks,fractions,seeds,include_labels,cfg,data,runtime,fingerprint,log):
    """Run exactly one CPU XGBoost and one GPU TabPFN process; wait by OS events."""
    context=multiprocessing.get_context("spawn")
    processes={}; metadata={}; errors=[]
    previous_sigterm=signal.getsignal(signal.SIGTERM)

    def interrupt_parent(signum, frame):
        raise KeyboardInterrupt(f"Parent received signal {signum}; stopping owned model workers")

    def publish_workers():
        write_json(root/"worker_processes.json",{"parent_pid":os.getpid(),"updated_at_utc":now(),"workers":metadata})
        active=read_json(root/"active_process.json")
        active["workers"]=metadata
        active["execution_mode"]="one_cpu_xgboost_lane_plus_one_tabpfn_lane"
        write_json(root/"active_process.json",active)

    def stop_owned_workers():
        # Graceful process termination first, bounded waits, hard kill only for
        # our own still-alive children. Never touch another run's processes.
        for process in processes.values():
            if process.pid is not None and process.is_alive(): process.terminate()
        for model,process in processes.items():
            if process.pid is None: continue
            process.join(timeout=10)
            if process.is_alive():
                process.kill(); process.join(timeout=5)
            metadata[model].update(exit_code=process.exitcode,ended_at_utc=now())
            p=root/f"progress_{model}.json"
            state=read_json(p) if p.exists() else {"model":model,"pid":process.pid}
            if state.get("status") not in ["selected_conditions_complete","failed","interrupted"]:
                state.update(status="stopped_by_parent",updated_at_utc=now())
                write_json(p,state)

    signal.signal(signal.SIGTERM,interrupt_parent)
    try:
        for model in ["xgboost","tabpfn"]:
            process=context.Process(target=_model_worker,
                                    args=(root,model,tasks,fractions,seeds,include_labels,
                                          cfg,data,runtime,fingerprint),name=f"pm10_{model}")
            processes[model]=process
            metadata[model]={"pid":None,"started_at_utc":now(),"exit_code":None}
            process.start()
            metadata[model]["pid"]=process.pid
        publish_workers()
        write_json(root/"progress.json",{"status":"running","execution_mode":"parallel_models",
                                        "updated_at_utc":now(),"workers":metadata,
                                        "detail":"Per-model conditions are in progress_xgboost.json and progress_tabpfn.json"})
        log("PARALLEL: one XGBoost CPU lane (3 candidates x 2 threads) plus one TabPFN lane (GPU, 2 CPU threads)")
        remaining={process.sentinel:model for model,process in processes.items()}
        while remaining:
            # No timer polling or recurring supervision: wake only on worker exit.
            for sentinel in wait_connections(list(remaining)):
                model=remaining.pop(sentinel); process=processes[model]
                process.join()
                metadata[model].update(exit_code=process.exitcode,ended_at_utc=now())
                if process.exitcode:
                    errors.append(f"{model} worker exited with code {process.exitcode}; see progress_{model}.json and logs")
                    log(f"WORKER FAILURE {model}; independent remaining lane will finish its saved work")
                else:
                    log(f"WORKER EXIT {model}: success")
                publish_workers()
        new_runs=sum(int(read_json(root/f"progress_{model}.json").get("new_fits_this_launch",0))
                     for model in processes if (root/f"progress_{model}.json").exists())
        return new_runs,errors
    except BaseException:
        stop_owned_workers()
        publish_workers()
        raise
    finally:
        signal.signal(signal.SIGTERM,previous_sigterm)
        for process in processes.values():
            if not process.is_alive(): process.close()


def main(argv=None):
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output",type=Path,default=HERE/"results")
    parser.add_argument("--experiment",choices=["all","baseline","labels"],default="all")
    parser.add_argument("--models",nargs="+",choices=["xgboost","tabpfn"],default=["xgboost","tabpfn"])
    parser.add_argument("--checkpoint",type=Path,default=HERE/"models"/"tabpfn-v3-regressor-v3_default.ckpt")
    parser.add_argument("--tabpfn-device",default="auto",choices=["auto","cpu","cuda"])
    parser.add_argument("--xgb-device",default="cpu",choices=["cpu","cuda"])
    parser.add_argument("--parallel-models",action="store_true",
                        help="Run one CPU XGBoost lane and one TabPFN lane simultaneously; unchanged statistical budget")
    parser.add_argument("--check",action="store_true",help="Validate real data and dependencies, without fitting")
    parser.add_argument("--summarize-only",action="store_true")
    parser.add_argument("--smoke",action="store_true",help="Separate QA output: first task; 100% baseline and 10% seed42 only")
    parser.add_argument("--pilot",action="store_true",help="Separate pilot output: GRE-fr_UB and MAD-EA_TR; full statistical budget")
    args=parser.parse_args(argv)
    if args.parallel_models and args.xgb_device!="cpu":
        parser.error("--parallel-models reserves the GPU for TabPFN; keep --xgb-device cpu")
    root=args.output.resolve()
    if args.smoke and args.pilot: parser.error("Choose smoke or pilot")
    if args.smoke: root=root/"smoke_test"
    if args.pilot: root=root/"pilot_two_sites"
    cfg,tasks,data,task_summary,counts,assignments=validate_inputs()
    import numpy as np
    import pandas as pd
    if args.smoke: tasks=tasks[:1]
    if args.pilot: tasks=[t for t in tasks if t["site"] in ["GRE-fr_UB","MAD-EA_TR"]]
    env=environment()
    runtime={"checkpoint":str(args.checkpoint.resolve()),"xgb_device":args.xgb_device,
             "tabpfn_device":("cuda" if env["cuda_available"] else "cpu") if args.tabpfn_device=="auto" else args.tabpfn_device}
    if "cuda" in [runtime["tabpfn_device"],runtime["xgb_device"]] and not env["cuda_available"]:
        raise RuntimeError("CUDA requested but unavailable. Install a compatible PyTorch/driver, or explicitly choose CPU.")
    if "tabpfn" in args.models:
        if not args.checkpoint.is_file(): raise FileNotFoundError(f"Missing model checkpoint: {args.checkpoint}")
        if sha(args.checkpoint)!=cfg["checkpoint_sha256"]: raise ValueError("Checkpoint SHA256 does not match the locked experiment")
        from tabpfn import TabPFNRegressor
        assert callable(TabPFNRegressor.save_fit_state)
    from xgboost import build_info
    if args.xgb_device=="cuda" and not build_info().get("USE_CUDA",False): raise RuntimeError("XGBoost was built without CUDA")
    if args.check:
        print(json.dumps({"validation":"passed","sites":len({t['site'] for t in tasks}),"tasks":len(tasks),
                          "unique_site_samples":len(set(i for t in tasks for i in t['train_ids']+t['test_ids'])),
                          "historical_samples":len(set(i for t in tasks for i in t['train_ids'])),
                          "test_samples":len(set(i for t in tasks for i in t['test_ids'])),
                          "fractions":cfg["fractions"],"sampling_seeds":cfg["sampling_seeds"],
                          "unique_full_protocol_fits":5658,"runtime":runtime,"environment":env,
                          "parallel_model_lanes":bool(args.parallel_models and set(args.models)=={"xgboost","tabpfn"})},ensure_ascii=False,indent=2))
        return 0
    root.mkdir(parents=True,exist_ok=True)
    # Fingerprint ignores machine paths and command order, but locks scientific and numerical settings.
    identity={"config":cfg,"manifest":read_json(HERE/"input_manifest.json"),"environment":env,
              "runtime":{k:v for k,v in runtime.items() if k!="checkpoint"},
              "task_ids":[t["task_id"] for t in tasks],"scope":"smoke" if args.smoke else "pilot" if args.pilot else "full"}
    fingerprint=hashlib.sha256(json.dumps(identity,sort_keys=True).encode()).hexdigest()
    with Lock(root/"runner.lock"):
        protocol=root/"protocol.json"
        if protocol.exists() and read_json(protocol)["run_fingerprint"]!=fingerprint:
            raise ValueError("Output was made with a different data/protocol/runtime. Preserve it and select a new --output directory.")
        write_json(protocol,{"run_fingerprint":fingerprint,"config":cfg,"tasks":tasks,"identity":identity})
        write_json(root/"environment.json",env)
        write_json(root/"active_process.json",{"pid":os.getpid(),"hostname":platform.node(),"started_at_utc":now(),"executable":sys.executable})
        pd_tasks={t["task_id"] for t in tasks}
        write_csv(pd.DataFrame([s for s in task_summary if (s["site"],s["target"]) in {(t["site"],t["target"]) for t in tasks}]),root/"inputs"/"task_sample_counts.csv")
        write_csv(pd.DataFrame([r for r in counts if r["site"] in {t["site"] for t in tasks} and (r["site"],r["target"]) in {(t["site"],t["target"]) for t in tasks}]),root/"inputs"/"training_sample_counts.csv")
        write_json(root/"inputs"/"sampling_assignments.json",[a for a in assignments if a["task_id"] in pd_tasks])
        log=Log(root); log(f"SCOPE={identity['scope']} tasks={len(tasks)} models={args.models}; same command resumes validated completed runs")
        log(f"XGBoost={runtime['xgb_device']}; TabPFN={runtime['tabpfn_device']}; original NaN retained")
        if not env["cuda_available"] and "tabpfn" in args.models: log("CUDA unavailable; TabPFN will use CPU. Statistical budget is unchanged.")
        start=time.perf_counter(); new_runs=0; worker_errors=[]
        try:
            if not args.summarize_only:
                fractions=[10,100] if args.smoke else cfg["fractions"]
                seeds=cfg["sampling_seeds"][:1] if args.smoke else cfg["sampling_seeds"]
                if args.parallel_models and set(args.models)=={"xgboost","tabpfn"}:
                    new_runs,worker_errors=run_model_lanes(root,tasks,fractions,seeds,args.experiment in ["all","labels"],
                                                         cfg,data,runtime,fingerprint,log)
                else:
                    if "tabpfn" in args.models:
                        import torch
                        torch.set_num_threads(2)
                        torch.set_num_interop_threads(1)
                    plan=condition_plan(root,tasks,args.models,fractions,seeds,args.experiment in ["all","labels"])
                    for index,(t,model,pct,seed,folder) in enumerate(plan,1):
                        write_json(root/"progress.json",{"status":"running","updated_at_utc":now(),"condition_index":index,
                                                        "selected_conditions":len(plan),"site":t["site"],"source":t["target"],
                                                        "model":model,"percent":pct,"seed":seed})
                        new_runs+=int(fit_condition(root,t,model,pct,seed,cfg,data,runtime,fingerprint,log,folder))
                        if pct==100: link_full_budget(root,t,model,fingerprint)
            from analyze_results import analyze
            result=analyze(root,tasks,cfg,allow_incomplete=True)
            result["scope"]=identity["scope"]
            result["worker_errors"]=worker_errors
            result["full_protocol_complete"]=result.get("all_complete",False) and identity["scope"]=="full"
            write_json(root/"completion_audit.json",result)
            if worker_errors:
                raise RuntimeError("; ".join(worker_errors))
            if result.get("all_complete",False):
                from verify_results import verify
                verified=verify(root)
                write_json(root/"independent_verification.json",verified)
                if not verified.get("all_complete",False) or verified.get("failures"):
                    raise RuntimeError("Independent final verification failed; see independent_verification.json")
            status="complete" if result["full_protocol_complete"] else "scope_complete" if result.get("all_complete",False) else "partial_complete"
            write_json(root/"progress.json",{"status":status,
                                            "updated_at_utc":now(),"new_fits_this_launch":new_runs,"elapsed_seconds":time.perf_counter()-start})
            log(f"FINISHED selected command; full protocol complete={result['full_protocol_complete']}; audit={root/'completion_audit.json'}")
        except BaseException as exc:
            state="interrupted" if isinstance(exc,KeyboardInterrupt) else "failed"
            write_json(root/"progress.json",{"status":state,"updated_at_utc":now(),"error":str(exc),"elapsed_seconds":time.perf_counter()-start})
            log(traceback.format_exc())
            raise
        finally:
            active=read_json(root/"active_process.json")
            active.update(pid=os.getpid(),hostname=platform.node(),ended_at_utc=now(),process_exited=True)
            write_json(root/"active_process.json",active)
            log.handle.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
