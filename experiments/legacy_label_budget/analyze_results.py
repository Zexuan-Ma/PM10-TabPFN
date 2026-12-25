"""Summarize saved PM10 experiments without fitting models.

The primary overall estimand first averages sampling repetitions within each
site-source task, then sources within each site, then gives sites equal weight.
Paired model differences use only exactly matched task/fraction/seed records.
Bootstrap units are sites, never the 69 site-source tasks or test samples.
"""
from __future__ import annotations

import argparse
from collections import Counter

import json
import math
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd


MODELS = {"tabpfn": "TabPFN-3", "xgboost": "Tuned XGBoost"}
METRICS = ("R2", "RMSE", "MAE", "nMAE")
SOURCES = ["Road traffic", "Biomass burning", "Crustal", "Industrial",
           "Secondary nitrate", "Secondary sulfate", "Heavy fuel oil", "Sea-salt"]
RUN_KEY = ["site", "target", "nominal_train_percent", "sampling_seed"]
DEFAULT_FRACTIONS = [10, 30, 50, 70, 100]
DEFAULT_SEEDS = list(range(42, 52))


def _plain(x: Any) -> Any:
    if isinstance(x, dict):
        return {str(k): _plain(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [_plain(v) for v in x]
    if isinstance(x, np.generic):
        return _plain(x.item())
    if isinstance(x, float) and not math.isfinite(x):
        return None
    return x


def _json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(_plain(value), ensure_ascii=False, indent=2,
                              allow_nan=False), encoding="utf-8")
    tmp.replace(path)


def _csv(frame: pd.DataFrame, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    frame.to_csv(tmp, index=False, encoding="utf-8-sig", float_format="%.17g")
    tmp.replace(path)


def _number(value: Any) -> float:
    try:
        number = float(value)
        return number if math.isfinite(number) else float("nan")
    except (ValueError, TypeError):
        return float("nan")


def _options(config: dict) -> tuple[list[int], list[int], int, int]:
    # Support the explicit shipped configuration and simple earlier manifests.
    fractions = config.get("fractions_percent", config.get("budgets_percent",
                    config.get("fractions", DEFAULT_FRACTIONS)))
    seeds = config.get("sampling_seeds", config.get("seeds", DEFAULT_SEEDS))
    if isinstance(config.get("experiment_2"), dict):
        fractions = config["experiment_2"].get("fractions_percent", fractions)
        seeds = config["experiment_2"].get("sampling_seeds", seeds)
    analysis = config.get("analysis", {})
    repetitions = int(analysis.get("bootstrap_repeats", 5000))
    seed = int(analysis.get("seed", analysis.get("bootstrap_seed", 42)))
    return sorted(set(map(int, fractions))), list(map(int, seeds)), repetitions, seed


def _interval(values: np.ndarray, repetitions: int, seed: int,
              statistic: str = "mean") -> tuple[float, float]:
    values = np.asarray(values, dtype=float)
    values = values[np.isfinite(values)]
    if len(values) < 2 or repetitions < 1:
        return float("nan"), float("nan")
    rng = np.random.default_rng(seed)
    indices = rng.integers(0, len(values), size=(repetitions, len(values)))
    samples = values[indices]
    estimates = np.mean(samples, axis=1) if statistic == "mean" else np.median(samples, axis=1)
    lo, hi = np.quantile(estimates, [0.025, 0.975])
    return float(lo), float(hi)


def _load(experiment: Path, tasks: list[dict], baseline: bool) -> tuple[pd.DataFrame, list[dict]]:
    permitted = {(t["site"], t["target"]) for t in tasks}
    records: list[dict] = []
    problems: list[dict] = []
    for path in sorted((experiment / "runs").glob("**/metrics.json")):
        if not path.with_name("done.json").is_file():
            continue
        try:
            value = json.loads(path.read_text(encoding="utf-8-sig"))
            if (value["site"], value["target"]) not in permitted:
                raise ValueError("Task is outside the locked task list")
            key = value.get("model_key")
            if key is None:
                key = next((k for k, v in MODELS.items() if value.get("model") == v), None)
            if key not in MODELS:
                raise ValueError("Unrecognized model")
            fraction = int(value.get("nominal_train_percent", 100))
            if baseline and fraction != 100:
                raise ValueError("Baseline artifact has a non-100% budget")
            seed = None if fraction == 100 else int(value["sampling_seed"])
            row = {"site": value["site"], "target": value["target"],
                   "task_id": value.get("task_id"), "model": MODELS[key], "model_key": key,
                   "nominal_train_percent": fraction, "sampling_seed": seed,
                   "n_train": value.get("n_train"), "n_train_pool": value.get("n_train_pool"),
                   "n_test": value.get("n_test"),
                   "normalization_denominator": _number(value.get("normalization_denominator")),
                   "run_fingerprint": value.get("run_fingerprint"),
                   "metrics_file": str(path),
                   "predictions_file": value.get("predictions_file", value.get("prediction_file", ""))}
            for split in ("train", "test"):
                for metric in METRICS:
                    row[f"{split}_{metric}"] = _number(value.get(split, {}).get(metric))
            records.append(row)
        except (KeyError, ValueError, TypeError, json.JSONDecodeError) as exc:
            problems.append({"metrics_file": str(path), "reason": str(exc)})
    columns = ["site", "target", "task_id", "model", "model_key", "nominal_train_percent",
               "sampling_seed", "n_train", "n_train_pool", "n_test", "normalization_denominator",
               "run_fingerprint", "metrics_file", "predictions_file"]
    columns += [f"{s}_{m}" for s in ("train", "test") for m in METRICS]
    frame = pd.DataFrame(records, columns=columns)
    frame["sampling_seed"] = pd.array(frame["sampling_seed"], dtype="Int64")
    duplicate = frame.duplicated(RUN_KEY + ["model_key"], keep=False)
    if duplicate.any():
        locations = frame.loc[duplicate, "metrics_file"].tolist()
        raise ValueError("Duplicate successful records for one run condition: " + repr(locations))
    return frame, problems


def _expected(tasks: list[dict], fractions: list[int], seeds: list[int]) -> set[tuple]:
    return {(t["site"], t["target"], model, fraction, seed)
            for t in tasks for model in MODELS for fraction in fractions
            for seed in ([None] if fraction == 100 else seeds)}


def _present(raw: pd.DataFrame) -> set[tuple]:
    return {(r.site, r.target, r.model_key, int(r.nominal_train_percent),
             None if pd.isna(r.sampling_seed) else int(r.sampling_seed))
            for r in raw.itertuples()}


def _paired(raw: pd.DataFrame) -> pd.DataFrame:
    left = raw.loc[raw.model_key.eq("tabpfn")]
    right = raw.loc[raw.model_key.eq("xgboost")]
    keep = RUN_KEY + ["n_train", "n_test", "metrics_file"] + [f"test_{m}" for m in METRICS]
    pair = left[keep].merge(right[keep], on=RUN_KEY, how="inner", suffixes=("_tabpfn", "_xgboost"),
                           validate="one_to_one")
    if not pair.empty:
        if not pair.n_train_tabpfn.eq(pair.n_train_xgboost).all():
            raise ValueError("Paired model records have different training sample counts")
        if not pair.n_test_tabpfn.eq(pair.n_test_xgboost).all():
            raise ValueError("Paired model records have different test sample counts")
    for metric in METRICS:
        pair[f"delta_{metric}_tabpfn_minus_xgboost"] = pair[f"test_{metric}_tabpfn"] - pair[f"test_{metric}_xgboost"]
    return pair


def _task_means(raw: pd.DataFrame) -> pd.DataFrame:
    keys = ["site", "target", "model", "model_key", "nominal_train_percent"]
    rows = []
    for values, part in raw.groupby(keys, sort=False, dropna=False):
        row = dict(zip(keys, values))
        row["sampling_repetitions_available"] = len(part)
        row["n_train_min"] = part.n_train.min()
        row["n_train_max"] = part.n_train.max()
        row["n_test"] = part.n_test.iloc[0]
        for metric in METRICS:
            number = part[f"test_{metric}"].dropna()
            row[f"test_{metric}_mean_over_repetitions"] = number.mean()
            row[f"test_{metric}_median_over_repetitions"] = number.median()
            row[f"test_{metric}_sampling_sd"] = number.std(ddof=1) if len(number) > 1 else (0.0 if int(values[-1]) == 100 and len(number) == 1 else np.nan)
            row[f"test_{metric}_defined_repetitions"] = len(number)
        rows.append(row)
    return pd.DataFrame(rows)


def _source_summaries(raw: pd.DataFrame, task_means: pd.DataFrame,
                      tasks: list[dict], seeds: list[int]) -> tuple[pd.DataFrame, pd.DataFrame]:
    expected = Counter(t["target"] for t in tasks)
    source_rows = []
    for (target, model, model_key, fraction), group in task_means.groupby(
            ["target", "model", "model_key", "nominal_train_percent"], sort=False):
        repeats = 1 if fraction == 100 else len(seeds)
        row = {"target": target, "model": model, "model_key": model_key,
               "nominal_train_percent": fraction, "n_sites_expected": expected[target],
               "n_sites_available": group.site.nunique(),
               "repetitions_expected_per_task": repeats,
               "n_tasks_with_all_repetitions": int(group.sampling_repetitions_available.eq(repeats).sum()),
               "source_coverage_complete": bool(group.site.nunique() == expected[target]
                                                and group.sampling_repetitions_available.eq(repeats).all())}
        for metric in METRICS:
            values = group[f"test_{metric}_mean_over_repetitions"]
            row[f"test_{metric}_site_mean"] = values.mean()
            row[f"test_{metric}_site_median"] = values.median()
            row[f"test_{metric}_across_site_sd"] = values.std(ddof=1)
            row[f"test_{metric}_mean_within_task_sampling_sd"] = group[f"test_{metric}_sampling_sd"].mean()
            row[f"test_{metric}_n_sites_defined"] = int(values.notna().sum())
        source_rows.append(row)
    repeat_rows = []
    keys = ["target", "model", "model_key", "nominal_train_percent", "sampling_seed"]
    for values, group in raw.groupby(keys, sort=False, dropna=False):
        row = dict(zip(keys, values))
        target = row["target"]
        row.update(n_sites_expected=expected[target], n_sites_available=group.site.nunique(),
                   source_repeat_complete=bool(group.site.nunique() == expected[target]))
        for metric in METRICS:
            series = group[f"test_{metric}"]
            row[f"test_{metric}_site_mean"] = series.mean()
            row[f"test_{metric}_n_sites_defined"] = int(series.notna().sum())
        repeat_rows.append(row)
    sources, repeat_summary = pd.DataFrame(source_rows), pd.DataFrame(repeat_rows)
    for index, row in sources.iterrows():
        repeat = repeat_summary.loc[repeat_summary.target.eq(row.target)
                                    & repeat_summary.model_key.eq(row.model_key)
                                    & repeat_summary.nominal_train_percent.eq(row.nominal_train_percent)
                                    & repeat_summary.source_repeat_complete]
        sources.loc[index, "n_complete_source_repetitions"] = len(repeat)
        for metric in METRICS:
            values = repeat.loc[repeat[f"test_{metric}_n_sites_defined"].eq(row.n_sites_expected),
                                f"test_{metric}_site_mean"].dropna()
            sources.loc[index, f"test_{metric}_source_mean_sampling_sd"] = (
                values.std(ddof=1) if len(values) > 1 else (0.0 if row.nominal_train_percent == 100 and len(values) == 1 else np.nan))
    return sources, repeat_summary


def _overall(task_means: pd.DataFrame, tasks: list[dict], repetitions: int,
             seed: int) -> tuple[pd.DataFrame, pd.DataFrame]:
    expected_sites = len({t["site"] for t in tasks})
    expected_tasks_by_site = Counter(t["site"] for t in tasks)
    site_rows, overall_rows = [], []
    for (site, model_key, fraction), part in task_means.groupby(
            ["site", "model_key", "nominal_train_percent"], sort=False):
        row = {"site": site, "model_key": model_key, "model": MODELS[model_key],
               "nominal_train_percent": fraction, "n_sources_expected": expected_tasks_by_site[site],
               "n_sources_available": part.target.nunique(),
               "site_source_coverage_complete": bool(part.target.nunique() == expected_tasks_by_site[site])}
        for metric in METRICS:
            values = part[f"test_{metric}_mean_over_repetitions"]
            row[f"test_{metric}_site_macro"] = values.mean()
            row[f"test_{metric}_n_sources_defined"] = int(values.notna().sum())
        site_rows.append(row)
    sites = pd.DataFrame(site_rows)
    for (model_key, fraction), part in sites.groupby(["model_key", "nominal_train_percent"], sort=False):
        group = task_means.loc[task_means.model_key.eq(model_key)
                               & task_means.nominal_train_percent.eq(fraction)]
        for metric in METRICS:
            values = part.sort_values("site")[f"test_{metric}_site_macro"].to_numpy(float)
            lo, hi = _interval(values, repetitions, seed)
            med_lo, med_hi = _interval(values, repetitions, seed, "median")
            task_values = group[f"test_{metric}_mean_over_repetitions"]
            overall_rows.append({"model_key": model_key, "model": MODELS[model_key],
                "nominal_train_percent": fraction, "metric": metric,
                "site_equal_mean": np.nanmean(values) if np.isfinite(values).any() else np.nan,
                "site_equal_mean_ci025": lo, "site_equal_mean_ci975": hi,
                "site_macro_median": np.nanmedian(values) if np.isfinite(values).any() else np.nan,
                "site_macro_median_ci025": med_lo, "site_macro_median_ci975": med_hi,
                "task_equal_mean_for_comparison": task_values.mean(),
                "task_median_for_comparison": task_values.median(),
                "n_sites_expected": expected_sites, "n_sites_available": len(part),
                "n_sites_metric_defined": int(np.isfinite(values).sum()),
                "n_tasks_expected": len(tasks), "n_tasks_available": len(group),
                "bootstrap_unit": "site", "bootstrap_repetitions": repetitions,
                "sampling_repetitions_averaged_within_task_first": True})
    return sites, pd.DataFrame(overall_rows)


def _paired_summaries(paired: pd.DataFrame, tasks: list[dict], repetitions: int,
                      seed: int) -> tuple[pd.DataFrame, pd.DataFrame]:
    if paired.empty:
        return pd.DataFrame(), pd.DataFrame()
    delta_columns = [f"delta_{m}_tabpfn_minus_xgboost" for m in METRICS]
    # A run pair is retained only where BOTH models have a defined score.
    task_means = paired.groupby(["site", "target", "nominal_train_percent"], as_index=False)[delta_columns].mean()
    task_counts = Counter(t["target"] for t in tasks)
    source_rows = []
    for (target, fraction), part in task_means.groupby(["target", "nominal_train_percent"], sort=False):
        for metric, column in zip(METRICS, delta_columns):
            values = part.sort_values("site")[column].dropna().to_numpy(float)
            lo, hi = _interval(values, repetitions, seed)
            source_rows.append({"target": target, "nominal_train_percent": fraction, "metric": metric,
                "mean_delta_tabpfn_minus_xgboost": np.mean(values) if len(values) else np.nan,
                "median_delta_tabpfn_minus_xgboost": np.median(values) if len(values) else np.nan,
                "mean_delta_ci025": lo, "mean_delta_ci975": hi,
                "n_sites_expected": task_counts[target], "n_sites_paired": part.site.nunique(),
                "n_sites_metric_defined": len(values), "bootstrap_unit": "site",
                "bootstrap_repetitions": repetitions})
    site_means = task_means.groupby(["site", "nominal_train_percent"], as_index=False)[delta_columns].mean()
    overall_rows = []
    for fraction, part in site_means.groupby("nominal_train_percent", sort=False):
        for metric, column in zip(METRICS, delta_columns):
            values = part.sort_values("site")[column].dropna().to_numpy(float)
            lo, hi = _interval(values, repetitions, seed)
            overall_rows.append({"nominal_train_percent": fraction, "metric": metric,
                "site_equal_mean_delta_tabpfn_minus_xgboost": np.mean(values) if len(values) else np.nan,
                "site_macro_median_delta_tabpfn_minus_xgboost": np.median(values) if len(values) else np.nan,
                "mean_delta_ci025": lo, "mean_delta_ci975": hi,
                "n_sites_expected": len({t["site"] for t in tasks}), "n_sites_paired": part.site.nunique(),
                "n_sites_metric_defined": len(values), "bootstrap_unit": "site",
                "bootstrap_repetitions": repetitions})
    return pd.DataFrame(source_rows), pd.DataFrame(overall_rows)


def _figures(summary: pd.DataFrame, destination: Path, complete: bool) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    destination.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 9,
                         "axes.spines.top": False, "axes.spines.right": False,
                         "pdf.fonttype": 42, "ps.fonttype": 42})
    colors = {"tabpfn": "#1674A5", "xgboost": "#E88732"}
    for metric in ("R2", "nMAE"):
        fig, axes = plt.subplots(2, 4, figsize=(13, 6.3), sharex=True)
        for i, (ax, source) in enumerate(zip(axes.flat, SOURCES)):
            part = summary.loc[summary.target.eq(source)]
            n_sites = int(part.n_sites_expected.iloc[0]) if len(part) else 0
            ax.set_title(f"{source} (n = {n_sites} sites)", fontsize=10)
            for model_key in MODELS:
                line = part.loc[part.model_key.eq(model_key)].sort_values("nominal_train_percent")
                if line.empty:
                    continue
                x = line.nominal_train_percent.to_numpy(float)
                y = line[f"test_{metric}_site_mean"].to_numpy(float)
                sd = line[f"test_{metric}_source_mean_sampling_sd"].to_numpy(float)
                ax.plot(x, y, "o-", lw=1.6, ms=3.8, color=colors[model_key], label=MODELS[model_key])
                good = (line.source_coverage_complete.to_numpy(bool)
                        & np.isfinite(y) & np.isfinite(sd))
                ax.fill_between(x, y - sd, y + sd, where=good, color=colors[model_key],
                                alpha=.14, interpolate=False, linewidth=0)
            ax.grid(axis="y", color="#E8ECF0", lw=.6)
            ax.set_xlim(5, 105)
            ax.set_xticks([10, 30, 50, 70, 100])
            if i >= 4:
                ax.set_xlabel("Historical training pool used (%)")
            if i % 4 == 0:
                ax.set_ylabel("Test $R^2$" if metric == "R2" else "Test nMAE")
        handles, labels = [], []
        for ax in axes.flat:
            handles, labels = ax.get_legend_handles_labels()
            if handles:
                break
        fig.legend(handles, labels, loc="lower center", ncol=2, frameon=False,
                   bbox_to_anchor=(.5, .018))
        note = ("Mean across sites after averaging repetitions within tasks. "
                "Shading: SD of complete source-level sampling repetitions; not a confidence interval.")
        if not complete:
            note = "INCOMPLETE RUN — available records only. " + note
        fig.text(.5, .003, note, ha="center", va="bottom", fontsize=7, color="#555555")
        fig.tight_layout(rect=(0, .07, 1, 1))
        for suffix in ("png", "pdf"):
            fig.savefig(destination / f"source_learning_curves_{metric}.{suffix}", dpi=300,
                        bbox_inches="tight")
        plt.close(fig)


def _experiment(experiment: Path, tasks: list[dict], config: dict, baseline: bool) -> dict:
    fractions, seeds, repetitions, seed = _options(config)
    fractions = [100] if baseline else fractions
    raw, problems = _load(experiment, tasks, baseline)
    expected, present = _expected(tasks, fractions, seeds), _present(raw)
    missing, unexpected = expected - present, present - expected
    complete = not missing and not unexpected and not problems
    summary_dir = experiment / "summary"
    summary_dir.mkdir(parents=True, exist_ok=True)
    _csv(raw, summary_dir / "raw_metrics.csv")
    columns = ["site", "target", "model_key", "nominal_train_percent", "sampling_seed"]
    _csv(pd.DataFrame(sorted(missing, key=lambda x: tuple(str(a) for a in x)), columns=columns),
         summary_dir / "missing_conditions.csv")
    paired = _paired(raw)
    _csv(paired, summary_dir / "paired_runs.csv")
    source_counts = Counter(t["target"] for t in tasks)
    _csv(pd.DataFrame([{"target": source, "n_sites_expected": source_counts[source]}
                       for source in SOURCES]), summary_dir / "source_site_coverage.csv")
    if not raw.empty:
        task_means = _task_means(raw)
        source_summary, source_repeats = _source_summaries(raw, task_means, tasks, seeds)
        site_summary, overall = _overall(task_means, tasks, repetitions, seed)
        paired_source, paired_overall = _paired_summaries(paired, tasks, repetitions, seed)
        for frame, name in [(task_means, "task_summary.csv"), (source_summary, "source_summary.csv"),
                            (source_repeats, "source_repeat_summary.csv"),
                            (site_summary, "site_macro_summary.csv"), (overall, "overall_summary.csv"),
                            (paired_source, "paired_source_summary.csv"),
                            (paired_overall, "paired_overall_summary.csv")]:
            _csv(frame, summary_dir / name)
        if not baseline:
            _figures(source_summary, experiment / "figures", complete)
    audit = {"experiment": experiment.name, "all_conditions_complete": complete,
             "n_tasks_expected": len(tasks), "n_sites_expected": len({t["site"] for t in tasks}),
             "n_model_conditions_expected": len(expected), "n_model_conditions_available": len(present & expected),
             "n_missing_conditions": len(missing), "n_paired_conditions_available": len(paired),
             "unexpected_conditions": sorted(unexpected, key=str), "invalid_artifacts": problems,
             "fractions_percent": fractions, "sampling_seeds": seeds,
             "full_budget_trained_once": True,
             "overall_estimand": "mean over repetitions per task, mean over available sources per site, equal mean over sites",
             "legacy_task_statistics": "task-equal mean and task median additionally retained for comparison",
             "paired_delta_direction": "TabPFN minus XGBoost; positive favors TabPFN for R2, negative for errors",
             "bootstrap": {"unit": "site", "repetitions": repetitions, "seed": seed,
                            "confidence_level": .95, "method": "percentile bootstrap after within-task repetition averaging",
                            "paired_comparison": "resample paired site-level differences; both models share all resampling indices"},
             "nMAE": "MAE / std(full historical training-pool target, ddof=0); fixed within each task and used only for evaluation",
             "sampling_sd": "separate from across-site variation and bootstrap uncertainty",
             "scope": "Chronological prediction against retrospective full-period PMF reference labels; no historical-only PMF refit",
             "partial_results": "incomplete summaries use only available records and may have unbalanced task/seed coverage"}
    _json(summary_dir / "analysis_audit.json", audit)
    return audit


def analyze(root: Path, tasks: list[dict], config: dict, allow_incomplete: bool = True) -> dict:
    """Write tables and plots using completed artifacts, returning coverage audits."""
    root = Path(root)
    audits = []
    for name, baseline in [("experiment_1_baseline", True), ("experiment_2_label_efficiency", False)]:
        audits.append(_experiment(root / name, tasks, config, baseline))
    all_complete = all(a["all_conditions_complete"] for a in audits)
    result = {"all_complete": all_complete, "all_experiments_complete": all_complete,
              "experiments": audits}
    _json(root / "analysis_summary.json", result)
    if not allow_incomplete and not result["all_experiments_complete"]:
        raise RuntimeError("Experiment results are incomplete; see analysis_summary.json and missing_conditions.csv")
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True, help="Experiment result root containing protocol.json")
    parser.add_argument("--require-complete", action="store_true")
    args = parser.parse_args()
    protocol = json.loads((args.output / "protocol.json").read_text(encoding="utf-8-sig"))
    result = analyze(args.output, protocol["tasks"], protocol["config"], not args.require_complete)
    print(json.dumps({"all_experiments_complete": result["all_experiments_complete"],
                      "summary_file": str(args.output / "analysis_summary.json")}, ensure_ascii=False))


if __name__ == "__main__":
    main()
