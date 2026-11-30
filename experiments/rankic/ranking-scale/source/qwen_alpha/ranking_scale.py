"""Measure Top-3 RankIC as the number of mature training dates increases."""
from __future__ import annotations

import argparse
from pathlib import Path
import platform
import time

import numpy as np

from .rankic import _code_revision, _digest, _read_json, _write_csv, _write_json
from .rankic_data import make_folds
from .ranking_models import contextual_features, fit_rankers
from .ranking_study import (
    CONTEXT, MEDIAN, METHODS, PAIRS, RIDGE, TOP_K, _historical_market,
    decision_eligibility, evaluate_fold, matched_days, pair_statistics,
)
from .reporting import _bootstrap, _interval, _segments


EARLY_START = "2021-01-01"
BUDGETS = {"quarter": 4, "half": 2, "original": 1, "extended": 1}


def _training_subsets(original, extended):
    for budget, stride in BUDGETS.items():
        history = extended if budget == "extended" else original
        for offset in range(stride):
            yield budget, offset, history[offset::stride]


def _average_trials(trials):
    averaged = {}
    for budget, count in BUDGETS.items():
        if count == 1:
            averaged[budget] = trials[budget, 0]
            continue
        runs = [trials[budget, offset] for offset in range(count)]
        averaged[budget] = []
        for rows in zip(*runs, strict=True):
            day = rows[0]
            if any((row["fold"], row["date"]) != (day["fold"], day["date"]) for row in rows):
                raise ValueError("Scale trials must share the same fold and evaluation dates")
            averaged[budget].append({"fold": day["fold"], "date": day["date"], "realized_rankic": {
                method: float(np.mean([row["realized_rankic"][method] for row in rows])) for method in METHODS
            }})
    return averaged


def _paired_effect(dates, lower, upper, settings):
    pairs = zip(lower, upper, strict=True)
    segments = _segments([(fold, day, values) for (fold, day), values in zip(dates, pairs, strict=True)])
    block = settings["block_length"]
    blocks = sum(len(segment) // block for segment in segments)
    simulated = _bootstrap(segments, block, settings["replicates"], settings["seed"], 1.0)
    return {"delta": float(np.mean(upper - lower)), "ci": _interval(simulated[1] - simulated[0]),
            "n_dates": len(dates), "equivalent_blocks": blocks,
            "inference_supported": blocks >= settings["min_blocks"] and all(len(segment) > block for segment in segments)}


def _summarize_scope(by_budget, settings):
    dates = [(row["fold"], row["date"]) for row in by_budget["original"]]
    scores = {}
    for budget, rows in by_budget.items():
        if [(row["fold"], row["date"]) for row in rows] != dates:
            raise ValueError("Training budgets must be compared on identical evaluation dates")
        scores[budget] = {method: np.array([row["realized_rankic"][method] for row in rows]) for method in METHODS}
    sizes = list(BUDGETS)
    contrasts = []
    for small, large in zip(sizes, sizes[1:]):
        before, after = scores[small], scores[large]
        contrasts.append({"smaller": small, "larger": large,
                          "context_rankic": _paired_effect(dates, before[CONTEXT], after[CONTEXT], settings),
                          "median_rankic": _paired_effect(dates, before[MEDIAN], after[MEDIAN], settings),
                          "context_minus_median": _paired_effect(dates, before[CONTEXT] - before[MEDIAN],
                                                                  after[CONTEXT] - after[MEDIAN], settings)})
    return {"n_dates": len(dates), "mean_rankic": {budget: {method: float(values.mean()) for method, values in metrics.items()}
                                                  for budget, metrics in scores.items()},
            "scale_contrasts": contrasts, "extended_comparisons": pair_statistics(by_budget["extended"], PAIRS, settings)}


def _check_expanded_source(data, prior, parent):
    for key in ("source", "assets", "descriptor_fields", "factor_inventory_sha256", "features", "ranks"):
        if data.manifest[key] != prior[key]:
            raise ValueError(f"Source or factor definition changed at {key}")
    mutable_calendar_fields = {"modeled_start", "panel_start", "source_start", "price_revision_records"}
    calendar = data.manifest["calendar"]
    if any(calendar[key] != value for key, value in prior["calendar"].items() if key not in mutable_calendar_fields):
        raise ValueError("The data expansion changed a fixed calendar field")
    if not calendar["modeled_start"] == EARLY_START < prior["calendar"]["modeled_start"]:
        raise ValueError("Expected an earlier training start")
    if (parent["top_k"], parent["ridge_penalty"], tuple(parent["methods"])) != (TOP_K, RIDGE, METHODS):
        raise ValueError("The parent and scale study must use identical methods, Top-K and ridge penalty")


def _passes_gate(overall, by_fold):
    return overall["inference_supported"] and overall["ci"][0] > 0 and all(delta > 0 for delta in by_fold)


def run(parent, prior, output, cache):
    import scipy

    started = time.perf_counter()
    config = parent["config"]
    original_start = np.datetime64(config["data"]["start"])
    settings = config["inference"]
    data = _historical_market(parent, cache, start=EARLY_START)
    _check_expanded_source(data, prior, parent)
    excluded = set(config["split"]["holdout_families"])
    candidate_count = sum(candidate.family not in excluded for candidate in data.candidates)
    eligibility = decision_eligibility(data, excluded)
    eligibility &= (eligibility.sum(axis=1) == candidate_count)[:, None]
    folds = make_folds(data, config, "validation")
    trials = {}
    coverage = {}
    fit_records = []
    label_records = []
    expected = [f"{fold.name}/{budget}/{offset}" for fold in folds for budget, count in BUDGETS.items()
                for offset in range(count)]
    recipe = {"phase": "validation", "claim_scope": "exploratory, reused validation periods",
              "parent_code_sha256": parent["code_sha256"], "parent_experiment_sha256": _digest(parent),
              "code_sha256": _code_revision(), "factor_inventory_sha256": data.manifest["factor_inventory_sha256"],
              "config": config, "earlier_training_start": EARLY_START, "top_k": TOP_K, "ridge_penalty": RIDGE,
              "methods": METHODS, "budget_strides": BUDGETS,
              "sampling": "Slice the same ordered original eligible training dates at strides four and two with all offsets. Average separate fits' realized Top-3 RankIC per date before comparing budgets. The original and extended budgets use all their eligible training dates.",
              "date_eligibility": "Every non-held-out candidate must have a complete nonconstant signal and a mature label on the full original asset universe.",
              "comparison_gate": "Both fold improvements above zero and pooled 95% paired-date-block CI lower bound above zero with adequate blocks.",
              "environment": {"python": platform.python_version(), "scipy": scipy.__version__,
                              "numpy": np.__version__, "device": "cpu"}}
    output.mkdir(parents=True, exist_ok=True)
    _write_json(output / "experiment.json", recipe)
    _write_json(output / "data_manifest.json", data.manifest)
    features, feature_names = contextual_features(data)
    samples = data.samples
    boundaries = [*config["split"]["validation_starts"], config["split"]["test_start"]]
    for fold, stop in zip(folds, boundaries[1:], strict=True):
        end_train = np.datetime64(fold.name)
        extended, train_audit = matched_days(data, fold.train, eligibility, np.datetime64(EARLY_START), end_train)
        original = [rows for rows in extended if data.dates[samples.day[rows[0]]] >= original_start]
        eval_days, eval_audit = matched_days(data, fold.evaluate["seen"], eligibility, end_train, np.datetime64(stop))
        if not original or len(extended) <= len(original):
            raise ValueError(f"{fold.name}: no eligible expansion of the original training history")
        coverage[fold.name] = {"train": train_audit, "validation": eval_audit, "original_train_dates": len(original),
                               "extended_train_dates": len(extended),
                               "first_eligible_train_date": str(data.dates[samples.day[extended[0][0]]])}
        eval_rows = np.concatenate(eval_days)
        print(f"[qwen-ranking] Fold {fold.name}: {len(original)} original and {len(extended)} extended train days, "
              f"{len(eval_days)} evaluation days", flush=True)
        label_records.extend({"fold": fold.name, "date": str(data.dates[samples.day[row]]),
                              "factor": data.candidates[samples.factor[row]].name,
                              "realized_rankic": float(samples.target[row]), "assets": int(samples.asset_count[row]),
                              "label_available": str(samples.label_available[row])} for row in eval_rows)
        trials[fold.name] = {}
        for budget, offset, train_days in _training_subsets(original, extended):
            scores, details = fit_rankers(data, train_days, eval_rows, features, feature_names, ridge=RIDGE)
            daily, _ = evaluate_fold(data, fold.name, eval_days, scores)
            trials[fold.name][budget, offset] = daily
            fit_records.append({"run": f"{fold.name}/{budget}/{offset}", "fold": fold.name, "budget": budget,
                                "offset": offset, **details})
            print(f"[qwen-ranking] Fitted {fold.name} {budget}/{offset} on {len(train_days)} days", flush=True)
    averaged = {fold: _average_trials(runs) for fold, runs in trials.items()}
    by_fold = {fold: _summarize_scope(by_budget, settings) for fold, by_budget in averaged.items()}
    pooled = _summarize_scope({budget: [row for fold in averaged.values() for row in fold[budget]]
                               for budget in BUDGETS}, settings)
    scale_effect = pooled["scale_contrasts"][-1]["context_rankic"]
    primary = pooled["extended_comparisons"][0]
    report = {"status": "complete", "phase": "validation", "experiment_sha256": _digest(recipe),
              "expected_runs": expected, "completed_runs": [fit["run"] for fit in fit_records],
              "coverage": coverage, "pooled": pooled, "by_fold": by_fold,
              "supports_history_expansion": _passes_gate(scale_effect, (
                  fold["scale_contrasts"][-1]["context_rankic"]["delta"] for fold in by_fold.values())),
              "supports_more_model_compute": _passes_gate(primary, (
                  fold["extended_comparisons"][0]["rankic_improvement"] for fold in by_fold.values())),
              "elapsed_seconds": time.perf_counter() - started}
    day_records = ({"fold": fold, "budget": budget, "offset": offset, "date": row["date"],
                    "method": method, "selected": "|".join(row["selected"][method]),
                    "mean_rankic": row["realized_rankic"][method]}
                   for fold, runs in trials.items() for (budget, offset), days in runs.items()
                   for row in days for method in METHODS)
    _write_csv(output / "candidate_labels.csv", label_records[0].keys(), label_records)
    _write_csv(output / "top3_by_date.csv", ("fold", "budget", "offset", "date", "method", "selected", "mean_rankic"),
               day_records)
    _write_json(output / "ranker_parameters.json", fit_records)
    _write_json(output / "report.json", report)
    print(f"[qwen-ranking] Complete: {len(fit_records)} fits across {pooled['n_dates']} paired dates", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--parent", type=Path, required=True)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--cache", type=Path, required=True)
    args = parser.parse_args()
    run(_read_json(args.parent), _read_json(args.manifest), args.output, args.cache)


if __name__ == "__main__":
    main()
