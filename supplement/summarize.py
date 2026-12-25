"""Site-based summaries of frozen-model chemical-panel sensitivity experiments.

No estimator is fitted or imported here. Incomplete repeat groups are retained
in the task audit but never silently substituted for a ten-repeat result.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
from pathlib import Path
from datetime import datetime, timezone

import numpy as np
import pandas as pd

MODELS = ("tabpfn", "xgboost", "catboost", "rf")
SEEDS = set(range(42, 52))
CONDITIONS = (
    "none", "secondary_inorganic_ions", "sea_salt_ions", "carbon_OC_EC",
    "core_elements", "carbon_OC_EC_plus_LGA", "all_water_soluble_ions",
    "published_top2",
)
METRICS = ("nMAE", "R2", "MAE", "RMSE")
GROUP = ["site", "source", "task_id", "model", "phase", "training_percent", "condition"]
_CONFIG = json.loads(Path(__file__).with_name('config.json').read_text(encoding='utf-8-sig'))
BOOTSTRAP_REPEATS = int(_CONFIG['bootstrap_repeats'])
BOOTSTRAP_SEED = int(_CONFIG['bootstrap_seed'])
SOURCE_NAMES = {
    "Crustal": "Crustal dust", "Industrial": "Industrial emissions",
    "Secondary nitrate": "Nitrate-rich particles",
    "Secondary sulfate": "Sulfate-rich particles", "Sea-salt": "Sea salt",
}


def sha(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def read(path):
    return json.loads(Path(path).read_text(encoding="utf-8-sig"))


def plain(value):
    if isinstance(value, dict):
        return {str(k): plain(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [plain(v) for v in value]
    if isinstance(value, np.generic):
        return plain(value.item())
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, float) and not math.isfinite(value):
        return None
    return value


def write_json(path, value):
    path = Path(path)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps(plain(value), ensure_ascii=False, indent=2,
                              allow_nan=False), encoding="utf-8")
    tmp.replace(path)


def write_csv(path, frame):
    path = Path(path)
    tmp = path.with_name(path.name + ".tmp")
    frame.to_csv(tmp, index=False, encoding="utf-8-sig", float_format="%.17g")
    tmp.replace(path)


class SiteBootstrap:
    """Percentile CIs for means, with paired draws keyed by sorted site IDs."""

    def __init__(self, repeats=BOOTSTRAP_REPEATS, seed=BOOTSTRAP_SEED):
        self.repeats = repeats
        self.seed = seed
        self.draws = {}

    def describe(self, values, sites):
        values = np.asarray(values, dtype=float)
        sites = np.asarray(sites, dtype=str)
        if len(values) != len(sites) or len(set(sites)) != len(sites):
            raise ValueError("A summary must contain exactly one value per monitoring site")
        valid = np.isfinite(values)
        values, sites = values[valid], sites[valid]
        result = {k: np.nan for k in (
            "mean", "median", "q25", "q75", "IQR", "min", "max", "CI_low", "CI_high")}
        result["n_finite_sites"] = len(values)
        if not len(values):
            return result
        order = np.argsort(sites)
        values, sites = values[order], sites[order]
        key = tuple(sites.tolist())
        if key not in self.draws:
            self.draws[key] = np.random.Generator(np.random.PCG64(self.seed)).integers(
                0, len(values), size=(self.repeats, len(values)))
        lo, hi = np.percentile(values[self.draws[key]].mean(axis=1), [2.5, 97.5])
        q25, median, q75 = np.percentile(values, [25, 50, 75])
        result.update(mean=float(values.mean()), median=float(median),
                      q25=float(q25), q75=float(q75), IQR=float(q75-q25),
                      min=float(values.min()), max=float(values.max()),
                      CI_low=float(lo), CI_high=float(hi))
        return result


def bool_series(series):
    return series.map(lambda v: v if isinstance(v, (bool, np.bool_)) else
                      str(v).strip().lower() in ("true", "1", "1.0", "yes"))


def expected_ids(protocol, expected_assets):
    if expected_assets is not None:
        return {str(a.get("id", a.get("asset_id"))) if isinstance(a, dict) else str(a)
                for a in expected_assets}
    value = protocol.get("expected_asset_ids")
    if value is None:
        value = protocol.get("identity", {}).get("expected_asset_ids")
    if value is not None:
        return {str(v) for v in value}
    value = protocol.get("assets")
    if value is not None:
        return {str(a.get("id", a.get("asset_id"))) if isinstance(a, dict) else str(a)
                for a in value}
    return None


def collect_completed(root, protocol, expected_assets=None):
    root = Path(root)
    fingerprint = protocol["fingerprint"]
    expected = expected_ids(protocol, expected_assets)
    frames, completed, invalid, foreign = [], [], [], []
    for folder in sorted((root / "runs").glob("*")):
        if not folder.is_dir() or not (folder / "done.json").is_file():
            continue
        asset_id = folder.name
        if expected is not None and asset_id not in expected:
            foreign.append(asset_id)
            continue
        try:
            seal = read(folder / "done.json")
            if seal.get("status") != "complete" or seal.get("fingerprint") != fingerprint:
                raise ValueError("Completion seal or experiment fingerprint mismatch")
            hashes = seal.get("files", {})
            if "metrics.csv" not in hashes:
                raise ValueError("Completion seal has no metrics.csv hash")
            for name, digest in hashes.items():
                if Path(name).name != name:
                    raise ValueError("Completion seal file name leaves its asset directory")
                path = folder / name
                if not path.is_file() or sha(path) != digest:
                    raise ValueError("Missing or changed completed output: " + name)
            frame = pd.read_csv(folder / "metrics.csv", low_memory=False,
                                float_precision="round_trip")
            required = GROUP + ["asset_id", "model_seed", "sampling_seed", "test_nMAE",
                                "test_R2", "test_MAE", "test_RMSE", "actually_perturbed"]
            missing = sorted(set(required) - set(frame.columns))
            if missing:
                raise ValueError("Metrics columns missing: " + ", ".join(missing))
            if len(frame) != len(CONDITIONS) or set(frame.condition) != set(CONDITIONS):
                raise ValueError("Each completed asset must contain exactly the eight conditions")
            if not frame.asset_id.eq(asset_id).all():
                raise ValueError("Asset ID differs from its directory")
            for key in ["site", "source", "task_id", "model", "phase", "training_percent",
                        "model_seed", "sampling_seed"]:
                if frame[key].nunique(dropna=False) != 1:
                    raise ValueError("Model or repetition identity varies within one asset: " + key)
            if not frame.model.isin(MODELS).all() or not frame.phase.isin(["baseline", "budget"]).all():
                raise ValueError("Unknown model or phase")
            if not np.isfinite(frame[["test_nMAE", "test_MAE", "test_RMSE"]].to_numpy(float)).all():
                raise ValueError("Nonfinite primary error metric")
            if frame[["test_nMAE", "test_MAE", "test_RMSE"]].lt(0).any().any():
                raise ValueError("Negative absolute error metric")
            frame["actually_perturbed"] = bool_series(frame.actually_perturbed)
            if frame.loc[frame.condition.eq("none"), "actually_perturbed"].any():
                raise ValueError("Unmasked control marked as perturbed")
            if "normalization_denominator" in frame:
                den = frame.normalization_denominator.to_numpy(float)
                if not np.isfinite(den).all() or not (den > 0).all():
                    raise ValueError("Invalid historical normalization denominator")
                if not np.allclose(frame.test_nMAE, frame.test_MAE / den, rtol=1e-10, atol=1e-12):
                    raise ValueError("nMAE differs from MAE divided by historical standard deviation")
            # Verify the own-unmasked change; retain the runner values only after this check.
            base = frame[frame.condition.eq("none")].iloc[0]
            for metric in METRICS:
                col = "delta_vs_own_unmasked_" + metric
                delta = frame["test_"+metric] - base["test_"+metric]
                if col in frame and not np.allclose(frame[col], delta, rtol=1e-10,
                                                    atol=1e-12, equal_nan=True):
                    raise ValueError("Incorrect own-unmasked paired change: " + metric)
                frame[col] = delta
            audit=read(folder/'baseline_audit.json')
            expected_policy=protocol['identity']['protocol'].get('baseline_policy')
            if audit.get('baseline_policy')!=expected_policy or not audit.get('current_environment_control_valid') or audit.get('asset_id')!=asset_id:
                raise ValueError('Same-environment baseline control is missing or invalid')
            for metric in METRICS:
                current=base['test_'+metric];recorded=audit['metrics'][metric]
                if pd.isna(current) and recorded is None:
                    continue
                if pd.isna(current) or recorded is None:
                    raise ValueError('Current baseline metric missingness differs from audit: '+metric)
                if not np.isclose(current,recorded,rtol=1e-10,atol=1e-12,equal_nan=True):
                    raise ValueError('Current unmasked metrics differ from baseline audit: '+metric)
            frames.append(frame)
            completed.append(asset_id)
        except Exception as exc:
            invalid.append({"asset_id": asset_id, "error": f"{type(exc).__name__}: {exc}"})
    if not frames:
        return pd.DataFrame(), completed, invalid, foreign, expected
    raw = pd.concat(frames, ignore_index=True)
    repeat_key = ["site", "source", "model", "phase", "condition", "model_seed", "sampling_seed"]
    if raw.duplicated(repeat_key).any():
        raise ValueError("Duplicate model or sampling repetition across completed assets")
    return raw, completed, invalid, foreign, expected


def task_means(raw):
    rows = []
    for key, group in raw.groupby(GROUP, dropna=False, sort=True):
        row = dict(zip(GROUP, key))
        baseline = row["phase"] == "baseline"
        seeds = group.model_seed if baseline else group.sampling_seed
        numeric = pd.to_numeric(seeds, errors="coerce")
        got_seeds = set(numeric.dropna().astype(int))
        integral_seeds = numeric.notna().all() and np.equal(numeric, numeric.astype(int)).all()
        proper_model_seeds = integral_seeds and (got_seeds == SEEDS if baseline else
                              group.model_seed.eq(42).all() and got_seeds == SEEDS)
        expected_percent = 100 if baseline else 30
        complete = len(group) == 10 and proper_model_seeds and row["training_percent"] == expected_percent
        row.update(n_repeats=len(group), expected_repeats=10,
                   task_repeats_complete=bool(complete),
                   repetition_type="model_seeds_42_to_51" if baseline else "historical_sampling_seeds_42_to_51_model_seed_42",
                   n_affected_repeats=int(group.actually_perturbed.sum()),
                   actually_perturbed=bool(group.actually_perturbed.any()),
                   affected_in_all_repeats=bool(group.actually_perturbed.all()),
                   absolute_metric_unit="unverified_stored_scale")
        for col in ["n_test", "n_history_train_full", "n_train_used", "normalization_denominator"]:
            if col in group:
                if group[col].nunique(dropna=False) != 1:
                    raise ValueError("Fixed task property varies across repetitions: " + col)
                row[col] = group[col].iloc[0]
        for col in ["n_effective_species", "masked_cells", "affected_test_samples"]:
            if col in group:
                row[col+"_mean"] = group[col].mean()
                row[col+"_min"] = group[col].min()
                row[col+"_max"] = group[col].max()
        for metric in METRICS:
            row["test_"+metric] = group["test_"+metric].mean()
            row["delta_vs_own_unmasked_"+metric] = group["delta_vs_own_unmasked_"+metric].mean()
        rows.append(row)
    task = pd.DataFrame(rows)
    reference = task[task.phase.eq("baseline") & task.condition.eq("none") & task.task_repeats_complete]
    reference = reference.set_index(["site", "source", "model"])
    for idx, row in task.iterrows():
        key = (row.site, row.source, row.model)
        for metric in METRICS:
            full = reference.loc[key, "test_"+metric] if key in reference.index else np.nan
            task.loc[idx, "full_history_tenseed_"+metric] = full
            task.loc[idx, "delta_vs_full_history_tenseed_"+metric] = row["test_"+metric] - full
        task.loc[idx, "complete_full_history_reference"] = key in reference.index
    return task


def describe_groups(task, bootstrap, subset="all_sites"):
    data = task[task.task_repeats_complete].copy()
    if data.empty:
        return pd.DataFrame()
    rows = []
    for key, whole in data.groupby(["model", "phase", "training_percent", "condition"], sort=True):
        fixed = dict(zip(["model", "phase", "training_percent", "condition"], key))
        for source_name, group in [("ALL", whole)] + list(whole.groupby("source", sort=True)):
            eligible = group[group.actually_perturbed] if subset == "affected_any_repeat" else group
            metrics = ["test_"+m for m in METRICS]
            metrics += ["delta_vs_own_unmasked_"+m for m in METRICS]
            metrics += ["delta_vs_full_history_tenseed_"+m for m in METRICS]
            # For overall estimates, every remaining site receives equal weight.
            site_values = eligible.groupby("site", sort=True)[metrics].mean()
            row = {**fixed, "scope": "overall" if source_name == "ALL" else "source",
                   "source": source_name, "source_display": SOURCE_NAMES.get(source_name, source_name),
                   "subset": subset, "n_site_source_tasks": len(eligible),
                   "n_sites": len(site_values), "n_total_sites": group.site.nunique(),
                   "n_affected_sites": group[group.actually_perturbed].site.nunique(),
                   "n_affected_in_all_repeats_sites": group[group.affected_in_all_repeats].site.nunique(),
                   "n_complete_repeat_tasks_before_subset": len(group),
                   "aggregation": "equal sites after averaging available sources within site" if source_name == "ALL" else "equal monitoring sites with this source",
                   "absolute_metric_unit": "unverified_stored_scale"}
            for metric in metrics:
                row.update({metric+"_"+k: v for k, v in bootstrap.describe(
                    site_values[metric].to_numpy(float), site_values.index).items()})
            rows.append(row)
    return pd.DataFrame(rows, columns=None if rows else [
        "model", "phase", "training_percent", "condition", "scope", "source", "n_sites"])


def paired_model_differences(task, bootstrap):
    data = task[task.task_repeats_complete].copy()
    metrics = ["test_nMAE", "delta_vs_full_history_tenseed_nMAE", "delta_vs_own_unmasked_nMAE"]
    rows = []
    for (phase, pct, condition), group in data.groupby(["phase", "training_percent", "condition"]):
        left = group[group.model.eq("tabpfn")]
        for model in MODELS[1:]:
            right = group[group.model.eq(model)]
            joined = left.merge(right, on=["site", "source", "task_id"],
                                suffixes=("_left", "_right"), validate="one_to_one")
            if joined.empty:
                continue
            for source_name, paired in [("ALL", joined)] + list(joined.groupby("source", sort=True)):
                source_left = left if source_name == "ALL" else left[left.source.eq(source_name)]
                source_right = right if source_name == "ALL" else right[right.source.eq(source_name)]
                left_keys = set(zip(source_left.site, source_left.source))
                right_keys = set(zip(source_right.site, source_right.source))
                equal_coverage = left_keys == right_keys
                for metric in metrics:
                    pair = paired[["site", metric+"_left", metric+"_right"]].copy()
                    valid = np.isfinite(pair[metric+"_left"]) & np.isfinite(pair[metric+"_right"])
                    pair = pair[valid]
                    if pair.empty:
                        continue
                    pair["difference"] = pair[metric+"_left"] - pair[metric+"_right"]
                    values = pair.groupby("site", sort=True).difference.mean()
                    row = {"phase": phase, "training_percent": pct, "condition": condition,
                           "contrast": "TabPFN-3 minus "+model, "comparator_model": model,
                           "metric": metric, "scope": "overall" if source_name == "ALL" else "source",
                           "source": source_name, "n_sites": len(values),
                           "n_paired_site_source_tasks": len(pair),
                           "n_left_complete_tasks": len(source_left), "n_right_complete_tasks": len(source_right),
                           "model_task_sets_equal": equal_coverage,
                           "paired_task_selection": "intersection of tasks with all ten repetitions in both models",
                           "subset": "all common complete tasks"}
                    row.update(bootstrap.describe(values.to_numpy(float), values.index))
                    rows.append(row)
    return pd.DataFrame(rows, columns=None if rows else [
        "phase", "training_percent", "condition", "contrast", "comparator_model",
        "metric", "scope", "source", "n_sites", "mean", "CI_low", "CI_high"])


def joint_constraints(task, raw, bootstrap):
    complete = task[task.task_repeats_complete].copy()
    keys = ["site", "source", "task_id", "model"]
    full = complete[complete.phase.eq("baseline") & complete.condition.eq("none")].set_index(keys)
    label = complete[complete.phase.eq("budget") & complete.condition.eq("none")].set_index(keys)
    same_seed = raw[raw.phase.eq("baseline") & raw.condition.eq("none") & raw.model_seed.eq(42)].set_index(keys)
    rows = []
    for r in complete[complete.phase.eq("budget") & complete.condition.ne("none")].itertuples():
        key = (r.site, r.source, r.task_id, r.model)
        chemistry = complete[complete.phase.eq("baseline") & complete.condition.eq(r.condition)].set_index(keys)
        if key not in full.index or key not in label.index or key not in chemistry.index:
            continue
        row = dict(zip(keys, key))
        row.update(condition=r.condition, n_affected_repeats=r.n_affected_repeats,
                   actually_perturbed=bool(r.actually_perturbed),
                   full_reference_repetitions="10 model seeds 42–51",
                   reduced_label_repetitions="10 historical sampling seeds 42–51; model seed fixed at 42",
                   interaction_interpretation="descriptive difference of error increments; no causal attribution",
                   absolute_metric_unit="unverified_stored_scale")
        for metric in METRICS:
            a = float(full.loc[key, "test_"+metric])
            b = float(label.loc[key, "test_"+metric])
            c = float(chemistry.loc[key, "test_"+metric])
            e = float(getattr(r, "test_"+metric))
            row.update({"full_labels_full_chemistry_"+metric: a,
                        "label30_only_"+metric: b,
                        "chemical_only_"+metric: c,
                        "joint_constraints_"+metric: e,
                        "joint_minus_full_"+metric: e-a,
                        "joint_minus_label30_only_"+metric: e-b,
                        "joint_minus_chemical_only_"+metric: e-c,
                        "descriptive_interaction_"+metric: e-b-c+a,
                        "full_baseline_seed42_"+metric: float(same_seed.loc[key, "test_"+metric]) if key in same_seed.index else np.nan})
        rows.append(row)
    joint = pd.DataFrame(rows, columns=None if rows else keys + ["condition"])
    summaries = []
    if not joint.empty:
        metrics = [c for c in joint.columns if any(c.endswith("_"+m) for m in METRICS)]
        for (model, condition), whole in joint.groupby(["model", "condition"], sort=True):
            for source_name, group in [("ALL", whole)] + list(whole.groupby("source", sort=True)):
                site = group.groupby("site", sort=True)[metrics].mean()
                row = {"model": model, "condition": condition,
                       "scope": "overall" if source_name == "ALL" else "source", "source": source_name,
                       "n_sites": len(site), "n_site_source_tasks": len(group),
                       "n_affected_sites": group[group.actually_perturbed].site.nunique(),
                       "cohort_selection": "same complete site-source tasks in all four information conditions"}
                for metric in metrics:
                    row.update({metric+"_"+k: v for k, v in bootstrap.describe(
                        site[metric].to_numpy(float), site.index).items()})
                summaries.append(row)
    return joint, pd.DataFrame(summaries, columns=None if summaries else [
        "model", "condition", "scope", "source", "n_sites", "n_site_source_tasks"])


def summarize(root, expected_assets=None):
    root = Path(root).resolve()
    protocol = read(root / "protocol.json")
    if not protocol.get("fingerprint"):
        raise ValueError("Results have no experiment fingerprint")
    out = root / "summary"
    out.mkdir(parents=True, exist_ok=True)
    raw, completed, invalid, foreign, expected = collect_completed(root, protocol, expected_assets)
    scope = protocol.get("scope", protocol.get("identity", {}).get("scope", "unspecified"))
    bootstrap = SiteBootstrap()
    counts = {}
    complete_expected = expected is not None and set(completed) == expected
    formal_full = False
    if not raw.empty:
        raw = raw.sort_values(GROUP + ["model_seed", "sampling_seed"])
        task = task_means(raw)
        phase_counts = raw[raw.condition.eq("none")].groupby(["phase", "model"]).size()
        full_counts = all(phase_counts.get((phase, model), 0) == 860
                          for phase in ("baseline", "budget") for model in MODELS)
        all_repeats_complete = bool(task.task_repeats_complete.all())
        formal_full = (scope == "full" and complete_expected and len(completed) == 6880
                       and not invalid and full_counts and all_repeats_complete)
        all_sites = describe_groups(task, bootstrap, "all_sites")
        affected = describe_groups(task, bootstrap, "affected_any_repeat")
        paired = paired_model_differences(task, bootstrap)
        joint, joint_summary = joint_constraints(task, raw, bootstrap)
        frames = {"repeat_metrics.csv": raw, "task_metrics.csv": task,
                  "overall_and_source_summary.csv": all_sites,
                  "effective_subset_summary.csv": affected,
                  "model_paired_differences.csv": paired,
                  "joint_constraints_by_task.csv": joint,
                  "joint_constraints_summary.csv": joint_summary}
        for name, frame in frames.items():
            frame["control_reference"] = "current_environment_own_unmasked"
            frame["analysis_scope"] = scope
            frame["scientific_full_complete"] = formal_full
            write_csv(out / name, frame)
            counts[name] = len(frame)
        incomplete_groups = task[~task.task_repeats_complete]
        write_csv(out / "incomplete_repeat_groups.csv", incomplete_groups)
    else:
        full_counts = all_repeats_complete = False
        # Replace stale exports if every formerly complete asset has become invalid.
        for name, columns in {
            "repeat_metrics.csv": GROUP+["asset_id", "model_seed", "sampling_seed"],
            "task_metrics.csv": GROUP+["n_repeats", "task_repeats_complete"],
            "overall_and_source_summary.csv": ["model", "phase", "condition", "scope", "source", "n_sites"],
            "effective_subset_summary.csv": ["model", "phase", "condition", "scope", "source", "n_sites"],
            "model_paired_differences.csv": ["phase", "condition", "contrast", "scope", "source", "n_sites"],
            "joint_constraints_by_task.csv": ["site", "source", "task_id", "model", "condition"],
            "joint_constraints_summary.csv": ["model", "condition", "scope", "source", "n_sites"],
        }.items():
            write_csv(out / name, pd.DataFrame(columns=columns+["analysis_scope", "scientific_full_complete"]))
            counts[name] = 0
        write_csv(out / "incomplete_repeat_groups.csv", pd.DataFrame(columns=GROUP+["n_repeats", "expected_repeats"]))
    status = {
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "status": "invalid" if invalid else "complete" if formal_full else "partial",
        "scope": scope, "scientific_full_complete": formal_full,
        "selected_expected_assets_complete": complete_expected,
        "expected_assets": None if expected is None else len(expected),
        "completed_assets_included": len(completed),
        "missing_expected_assets": None if expected is None else len(expected-set(completed)),
        "invalid_completed_assets": invalid, "foreign_asset_directories_excluded": foreign,
        "summary_row_counts": counts,
        "all_task_repeat_groups_complete": all_repeats_complete,
        "models_retrained": 0,
        "definitions": {
            "repetitions": "baseline: ten model seeds 42–51; budget: ten historical sampling seeds 42–51 with model seed 42",
            "overall": "average source values within monitoring site, then give sites equal weight",
            "source": "equal weight to monitoring sites containing the source",
            "nMAE": "MAE divided by complete historical training-target population SD, ddof=0; denominator fixed across all information conditions",
            "median_IQR_range": "distribution of repetition-averaged site values; overall values are source means within site",
            "bootstrap": f"{bootstrap.repeats} paired cluster bootstrap draws with monitoring sites as resampling units; sorted site IDs; random seed {bootstrap.seed}; percentile 2.5 and 97.5 bounds for means",
            "uncertainty": "pointwise mean confidence intervals; no multiplicity adjustment; not individual prediction intervals",
            "effective_subset": "site-source tasks with an actual input change in at least one of their ten repetitions; n_affected_repeats and affected_in_all_repeats are reported separately",
            "partial_results": "task rows report incomplete groups, but means, paired contrasts and joint comparisons use only complete ten-repeat task groups; partial summaries are not the final 86-task result",
            "joint_constraints": "four information conditions compared on the same complete site-source task intersection; full reference averages ten model seeds, whereas reduced labels average ten historical sampling selections",
            "absolute_metric_unit": "unverified stored target scale; no conversion to a physical unit",
        },
    }
    audits=[read(root/'runs'/identifier/'baseline_audit.json') for identifier in completed]
    status['baseline_policy']=protocol['identity']['protocol'].get('baseline_policy')
    status['execution_environment']=protocol['identity'].get('execution_environment')
    status['same_environment_controls_checked']=len(audits)
    status['archived_reproduction_by_model']={model:{
        'assets':sum(a['model']==model for a in audits),
        'strict_prediction_matches':sum(a['model']==model and a['archive_prediction_match'] for a in audits),
        'strict_metric_matches':sum(a['model']==model and a['archive_metric_match'] for a in audits),
        'required_for_acceptance':model!='tabpfn'} for model in MODELS}
    status['definitions']['baseline_policy']='Changes are paired to current-environment unmasked controls; TabPFN archive drift is reported, not accepted as exact reproduction.'
    write_json(out / "summary_status.json", status)
    return status


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True, type=Path, help="Result root containing protocol.json and runs/")
    args = parser.parse_args()
    status = summarize(args.output)
    print(json.dumps(plain(status), ensure_ascii=False, indent=2, allow_nan=False))
    return 2 if status["status"] == "invalid" else 0


if __name__ == "__main__":
    raise SystemExit(main())
