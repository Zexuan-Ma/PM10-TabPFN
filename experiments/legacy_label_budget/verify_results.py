#!/usr/bin/env python3
"""Independent, read-only result audit; never imports or loads either model.

Only independent_verification.json is written. An absent condition remains
missing; 100% experiment-2 entries are checked references, never additional fits.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import json
import math
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
MODELS = ("xgboost", "tabpfn")


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8-sig"))


def sha(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def need(condition, message):
    if not condition:
        raise ValueError(message)


def close(actual, expected, label, rtol=1e-9, atol=1e-9):
    if expected is None:
        need(actual is None, f"{label}: expected undefined, found {actual}")
    else:
        need(actual is not None and np.isfinite(float(actual)) and
             np.isclose(float(actual), float(expected), rtol=rtol, atol=atol),
             f"{label}: saved={actual}, recomputed={expected}")


def select_ids(task, pct, seed):
    if pct == 100:
        return list(task["train_ids"])
    value = hashlib.sha256(f"learning|{task['site']}|{seed}".encode()).digest()
    rng = np.random.default_rng(int.from_bytes(value[:4], "little"))
    count = math.ceil(len(task["train_ids"]) * pct / 100)
    chosen = set(map(int, rng.permutation(task["train_ids"])[:count]))
    return [i for i in task["train_ids"] if i in chosen]


def independent_scores(y, prediction, denominator):
    y, prediction = np.asarray(y, float), np.asarray(prediction, float)
    need(y.shape == prediction.shape and np.isfinite(y).all() and
         np.isfinite(prediction).all(), "Nonfinite or mismatched prediction")
    error = y - prediction
    sst = float(np.square(y - y.mean()).sum())
    mae = float(np.abs(error).mean())
    return {"R2": 1 - float(np.square(error).sum()) / sst if len(y) > 1 and sst > 0 else None,
            "RMSE": float(np.sqrt(np.square(error).mean())), "MAE": mae,
            "nMAE": mae / denominator if denominator > 0 else None, "n": len(y)}


def baseline_folder(root, task, model):
    return root / "experiment_1_baseline" / "runs" / task["site"] / task["slug"] / model


def budget_folder(root, task, pct, seed, model):
    return (root / "experiment_2_label_efficiency" / "runs" / task["site"] /
            task["slug"] / f"p{pct:03}" / ("full" if pct == 100 else f"s{seed}") / model)


def check_seal(folder, fingerprint, required):
    done = read_json(folder / "done.json")
    need(done.get("status") == "complete", "done.json status is not complete")
    need(done.get("run_fingerprint") == fingerprint, "Run fingerprint changed")
    hashes = done.get("files", {})
    need(set(required) <= set(hashes), "Required result missing from integrity seal")
    for name, expected in hashes.items():
        path = folder / name
        need(Path(name).name == name and name not in (".", ".."), "Unsafe sealed filename")
        need(path.is_file() and sha(path) == expected, f"Missing/changed sealed file: {name}")


def check_cv(folder, ids, dates, candidates, metrics):
    """Reconstruct expanding windows independently, without sklearn/model imports."""
    splits = pd.read_csv(folder / "cv_splits.csv")
    need(set(splits.columns) >= {"Data Row Index", "Fold", "Role", "Date"}, "Missing CV columns")
    need(not splits.duplicated(["Data Row Index", "Fold", "Role"]).any(), "Duplicate CV membership")
    need(set(splits["Role"]) == {"train", "validation"}, "Unexpected CV role")
    need(set(splits["Fold"].astype(int)) == {1, 2, 3}, "Expected three CV folds")
    need(set(splits["Data Row Index"].astype(int)) == set(ids), "CV rows differ from selected training IDs")
    saved_days = pd.to_datetime(splits["Date"], format="mixed", errors="raise").dt.normalize()
    actual_days = dates.loc[splits["Data Row Index"].astype(int)].reset_index(drop=True)
    need(saved_days.reset_index(drop=True).equals(actual_days), "CV dates differ from input dates")
    unique = np.sort(dates.loc[ids].unique())
    width = len(unique) // 4
    need(width >= 1, "Not enough training dates for three-fold CV")
    first = len(unique) - 3 * width
    summary = read_json(folder / "cv_summary.json")
    need(summary.get("n_splits") == 3 and summary.get("budget_only") is True and
         summary.get("same_day_groups_preserved") is True, "CV summary protocol differs")
    details = {int(r["fold"]): r for r in summary["folds"]}
    need(set(details) == {1, 2, 3}, "CV summaries missing folds")
    for fold in (1, 2, 3):
        stop = first + (fold - 1) * width
        roles = {"train": unique[:stop], "validation": unique[stop:stop + width]}
        actual = {}
        for role, days in roles.items():
            expected = [i for i in ids if dates.loc[i] in days]
            observed = splits.loc[(splits.Fold == fold) & (splits.Role == role), "Data Row Index"].astype(int).tolist()
            need(observed == expected, f"CV fold {fold} {role} IDs differ from expanding window")
            actual[role] = observed
        tr, va = actual["train"], actual["validation"]
        need(set(tr).isdisjoint(va), "CV train/validation overlap")
        need(dates.loc[tr].max() < dates.loc[va].min(), "CV uses future dates or splits a day")
        need(details[fold]["n_train"] == len(tr) and details[fold]["n_validation"] == len(va), "CV fold count differs")
    tuning = pd.read_csv(folder / "tuning_results.csv")
    need(len(tuning) == 32 and set(tuning.candidate_id.astype(int)) == set(range(32)), "Tuning must contain 32 unique candidates")
    for row in tuning.to_dict("records"):
        candidate = candidates[int(row["candidate_id"])]
        for key, value in candidate.items():
            close(row[key], value, f"Candidate {row['candidate_id']} {key}", rtol=0, atol=1e-14)
        losses = [float(row[f"fold_{i}_RMSE"]) for i in (1, 2, 3)]
        need(np.isfinite(losses).all() and min(losses) >= 0, "Invalid CV losses")
        close(row["mean_RMSE"], np.mean(losses), "Mean fold RMSE")
    ranked = tuning.sort_values(["mean_RMSE", "candidate_id"], kind="stable")
    best = int(ranked.iloc[0].candidate_id)
    need(metrics["best_candidate_id"] == best and metrics["selected_params"] == candidates[best], "Selected candidate is not the lowest mean CV RMSE")
    close(metrics["best_cv_mean_RMSE"], ranked.iloc[0].mean_RMSE, "Selected CV RMSE")
    need(metrics.get("candidate_count") == 32 and metrics.get("cv_folds") == 3, "Saved tuning budget differs")


def check_condition(root, folder, task, model, pct, seed, cfg, data, dates, fingerprint, candidates):
    required = {"condition_inputs.json", "predictions.csv.gz", "metrics.json"}
    required |= ({"model.ubj", "tuning_results.csv", "cv_splits.csv", "cv_summary.json"}
                 if model == "xgboost" else {"model.tabpfn_fit"})
    check_seal(folder, fingerprint, required)
    a, m = read_json(folder / "condition_inputs.json"), read_json(folder / "metrics.json")
    ids = select_ids(task, pct, seed)
    expected_features = [f for f in task["features"] if data.loc[ids, f].notna().any()]
    denom = float(np.std(data.loc[task["train_ids"], task["target"]].to_numpy(float), ddof=0))
    for label, saved in (("assignment", a), ("metrics", m)):
        for key, expected in {"site": task["site"], "target": task["target"], "task_id": task["task_id"],
                              "nominal_train_percent": pct, "sampling_seed": seed, "features": expected_features}.items():
            need(saved.get(key) == expected, f"{label} {key} differs")
        close(saved.get("normalization_denominator"), denom, f"{label} fixed nMAE denominator")
    need(a.get("train_ids") == ids and a.get("test_ids") == task["test_ids"], "Saved selected/test IDs differ")
    need(a.get("normalization_ddof") == 0, "nMAE denominator ddof differs")
    need(a.get("excluded_all_missing_features") == [f for f in task["features"] if f not in expected_features], "Feature exclusion differs")
    need(m.get("model_key") == model and m.get("run_fingerprint") == fingerprint, "Model/fingerprint metadata differs")
    need(m.get("n_train") == len(ids) and m.get("n_train_pool") == len(task["train_ids"]) and
         m.get("n_test") == len(task["test_ids"]) and m.get("feature_count") == len(expected_features), "Saved sample/feature count differs")
    need(m.get("model_seed") == cfg["model_seed"], "Model seed changed")
    need(m.get("predictions_file") == str((folder / "predictions.csv.gz").relative_to(root)), "Prediction reference differs")
    pred = pd.read_csv(folder / "predictions.csv.gz", float_precision="round_trip")
    need(set(pred.columns) >= {"Data Row Index", "Site", "Source", "Split", "Date", "Observed", "Predicted", "Residual"}, "Prediction columns missing")
    need(set(pred.Split) == {"train", "test"} and len(pred) == len(ids) + len(task["test_ids"]), "Prediction split/count differs")
    need(pred.Site.eq(task["site"]).all() and pred.Source.eq(task["target"]).all(), "Prediction site/source differs")
    for split, selected in (("train", ids), ("test", task["test_ids"])):
        r = pred.loc[pred.Split.eq(split)].reset_index(drop=True)
        need(r["Data Row Index"].astype(int).tolist() == selected, f"{split} prediction IDs differ")
        saved_dates = pd.to_datetime(r.Date, format="mixed", errors="raise").dt.normalize()
        need(saved_dates.equals(dates.loc[selected].reset_index(drop=True)), f"{split} prediction dates differ")
        y = data.loc[selected, task["target"]].to_numpy(float)
        need(np.allclose(r.Observed.to_numpy(float), y, rtol=1e-12, atol=1e-9), f"{split} reference labels changed")
        prediction = r.Predicted.to_numpy(float)
        need(np.isfinite(prediction).all(), "Nonfinite prediction")
        need(np.allclose(r.Residual.to_numpy(float), y - prediction, rtol=1e-10, atol=1e-8), "Residual differs")
        for key, value in independent_scores(y, prediction, denom).items():
            close(m[split].get(key), value, f"{split} {key}")
    if model == "xgboost":
        check_cv(folder, ids, dates, candidates, m)
    else:
        need(m.get("checkpoint_sha256") == cfg["checkpoint_sha256"] and m.get("n_estimators") == 8, "TabPFN checkpoint/estimator count differs")
    return a


def verify(root: Path) -> dict:
    root = Path(root).resolve()
    report = {"audited_at_utc": datetime.now(timezone.utc).isoformat(), "output_root": str(root),
              "audit_type": "independent predictions, samples, dates, tuning and file-integrity audit; no model loading",
              "all_complete": False, "full_protocol_complete": False, "errors": [], "missing": [],
              "baseline_completed": 0, "partial_budget_completed": 0, "full_budget_references_completed": 0,
              "paired_conditions_checked": 0, "unique_fits_expected_full_protocol": 5658}
    try:
        protocol = read_json(root / "protocol.json")
        cfg, tasks = protocol["config"], protocol["tasks"]
        identity, fingerprint = protocol["identity"], protocol["run_fingerprint"]
        need(hashlib.sha256(json.dumps(identity, sort_keys=True).encode()).hexdigest() == fingerprint, "Protocol fingerprint cannot be reproduced")
        need(identity["config"] == cfg and identity["task_ids"] == [t["task_id"] for t in tasks], "Protocol identity differs")
        need(cfg == read_json(HERE / "config.json"), "Output configuration differs from packaged configuration")
        for name, expected in identity["manifest"]["files"].items():
            need(sha(HERE / name) == expected, f"Packaged input differs: {name}")
        canonical = {t["task_id"]: t for t in read_json(HERE / "data" / "tasks_69.json")}
        need(len(canonical) == 69 and len({t["site"] for t in canonical.values()}) == 12, "Packaged task universe differs")
        need(len({t["task_id"] for t in tasks}) == len(tasks), "Duplicate task")
        need(all(canonical.get(t["task_id"]) == t for t in tasks), "Output tasks differ from packaged whitelist")
        data = pd.read_csv(HERE / "data" / "chemistry_and_pmf_labels.csv").set_index("Data Row Index", drop=False)
        need(data.index.is_unique, "Duplicate input IDs")
        dates = pd.to_datetime(data.Date, format="mixed", errors="raise").dt.normalize()
        candidates = read_json(HERE / "data" / "xgboost_candidates_32.json")
        need(len(candidates) == 32, "Candidate count differs")
        scope = identity.get("scope", "full")
        fractions = [10, 100] if scope == "smoke" else cfg["fractions"]
        seeds = cfg["sampling_seeds"][:1] if scope == "smoke" else cfg["sampling_seeds"]
        partial = [p for p in fractions if p != 100]
        need(len(set(fractions)) == len(fractions) and 100 in fractions and len(set(seeds)) == len(seeds), "Duplicate/invalid protocol fractions or seeds")
        report.update(scope=scope, site_count=len({t["site"] for t in tasks}), task_count=len(tasks),
                      baseline_expected=len(tasks) * 2, partial_budget_expected=len(tasks) * len(partial) * len(seeds) * 2,
                      full_budget_references_expected=len(tasks) * 2)
        report["unique_fits_expected_in_scope"] = report["baseline_expected"] + report["partial_budget_expected"]
        checked = {}
        for task in tasks:
            group = data.loc[data.Site.eq(task["site"])].copy()
            group.index.name = None
            group["_day"] = dates.loc[group.index]
            group = group.sort_values(["_day", "Data Row Index"])
            boundary = group.iloc[len(group) - math.ceil(len(group) * .2)]["_day"]
            tr = group.index[group._day < boundary].astype(int).tolist()
            te = group.index[group._day >= boundary].astype(int).tolist()
            need((tr, te) == (task["train_ids"], task["test_ids"]), "Outer time split differs")
            need(set(tr).isdisjoint(te) and dates.loc[tr].max() < dates.loc[te].min(), "Invalid outer chronology")
            need(np.isfinite(data.loc[tr + te, task["target"]].to_numpy(float)).all(), "Unavailable source label was included")
            for pct in [100] + partial:
                for seed in ([None] if pct == 100 else seeds):
                    for model in MODELS:
                        folder = baseline_folder(root, task, model) if pct == 100 else budget_folder(root, task, pct, seed, model)
                        relative = str(folder.relative_to(root))
                        if not (folder / "done.json").is_file():
                            report["missing"].append(relative)
                            continue
                        try:
                            assignment = check_condition(root, folder, task, model, pct, seed, cfg, data, dates, fingerprint, candidates)
                            checked[(task["task_id"], pct, seed, model)] = assignment
                            name = "baseline_completed" if pct == 100 else "partial_budget_completed"
                            report[name] += 1
                        except Exception as exc:
                            report["errors"].append({"condition": relative, "error": f"{type(exc).__name__}: {exc}"})
            for model in MODELS:
                folder = budget_folder(root, task, 100, None, model)
                relative = str(folder.relative_to(root))
                if not (folder / "done.json").is_file():
                    report["missing"].append(relative)
                    continue
                try:
                    check_seal(folder, fingerprint, {"metrics.json", "baseline_reference.json"})
                    source = baseline_folder(root, task, model)
                    source_relative = str(source.relative_to(root))
                    reference, m = read_json(folder / "baseline_reference.json"), read_json(folder / "metrics.json")
                    need((task["task_id"], 100, None, model) in checked, "Referenced baseline did not pass audit")
                    need(reference.get("directory") == source_relative and reference.get("metrics_sha256") == sha(source / "metrics.json"), "Full-budget reference differs")
                    baseline = read_json(source / "metrics.json")
                    need(m.get("baseline_reference") == source_relative and m.get("shared_full_baseline") is True, "100% condition is not a shared baseline reference")
                    need({k: v for k, v in m.items() if k not in {"baseline_reference", "shared_full_baseline"}} == baseline, "100% reference metrics differ from baseline")
                    need(not (folder / "predictions.csv.gz").exists() and not (folder / "model.ubj").exists() and not (folder / "model.tabpfn_fit").exists(), "100% reference duplicates baseline artifacts")
                    report["full_budget_references_completed"] += 1
                except Exception as exc:
                    report["errors"].append({"condition": relative, "error": f"{type(exc).__name__}: {exc}"})
        for key in list(checked):
            task_id, pct, seed, model = key
            other = (task_id, pct, seed, "tabpfn")
            if model == "xgboost" and other in checked:
                a, b = checked[key], checked[other]
                need(a["train_ids"] == b["train_ids"] and a["test_ids"] == b["test_ids"] and a["features"] == b["features"], "Paired models use different samples/features")
                report["paired_conditions_checked"] += 1
        report["unique_fits_completed_and_verified"] = report["baseline_completed"] + report["partial_budget_completed"]
        report["missing_count"] = len(report["missing"])
        report["error_count"] = len(report["errors"])
        report["audit_passed_for_available_results"] = not report["errors"]
        report["all_complete"] = (not report["errors"] and not report["missing"] and
                                   report["unique_fits_completed_and_verified"] == report["unique_fits_expected_in_scope"])
        report["full_protocol_complete"] = (report["all_complete"] and scope == "full" and len(tasks) == 69 and
                                            report["unique_fits_completed_and_verified"] == 5658)
    except Exception as exc:
        report["errors"].append({"condition": "protocol_or_global_audit", "error": f"{type(exc).__name__}: {exc}"})
        report["error_count"] = len(report["errors"])
        report["audit_passed_for_available_results"] = False
    report["status"] = ("complete_verified" if report["all_complete"] else
                        "failed_verification" if report["errors"] else "incomplete_verified")
    if root.is_dir():
        destination = root / "independent_verification.json"
        temporary = destination.with_suffix(".json.tmp")
        temporary.write_text(json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8")
        temporary.replace(destination)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=HERE / "results")
    args = parser.parse_args()
    report = verify(args.output)
    print(json.dumps({k: v for k, v in report.items() if k not in {"errors", "missing"}}, ensure_ascii=False, indent=2))
    if report["errors"]:
        print(json.dumps(report["errors"][:10], ensure_ascii=False, indent=2))
    return 0 if report["all_complete"] else 2 if report["errors"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
