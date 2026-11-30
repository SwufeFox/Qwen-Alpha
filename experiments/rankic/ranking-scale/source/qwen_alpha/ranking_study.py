"""Forward daily RankIC ranking with a fixed candidate and selection budget."""
from __future__ import annotations

import argparse
from collections import defaultdict
from pathlib import Path
import platform
import time

import numpy as np

from .market import prepare_market
from .rankic import _code_revision, _digest, _read_json, _write_csv, _write_json
from .rankic_data import make_folds
from .ranking_catalog import extend_candidates
from .ranking_models import contextual_features, fit_rankers
from .reporting import _bootstrap, _interval, _segments


TOP_K = 3
RIDGE = 0.005
MEDIAN = "factor_train_median"
CONTEXT = "context_pairwise"
STATIC = "static_pairwise"
INTERCEPT = "context_intercept"
METHODS = (MEDIAN, STATIC, INTERCEPT, CONTEXT)
PAIRS = (
    ("context_vs_factor_median", MEDIAN, CONTEXT),
    ("static_pairwise_vs_factor_median", MEDIAN, STATIC),
    ("context_vs_static_pairwise", STATIC, CONTEXT),
    ("context_vs_own_intercept", INTERCEPT, CONTEXT),
)


def decision_eligibility(data, excluded_families):
    in_catalog = np.array([item.family not in excluded_families for item in data.candidates])
    complete = data.alpha_observed.all(axis=1)
    varies = np.ptp(data.alpha, axis=1) > 0
    return complete & varies & in_catalog


def matched_days(data, rows, eligibility, start, stop):
    """Evaluate full candidate sets decided with signals at t, then audit label support."""
    samples = data.samples
    indexed = defaultdict(dict)
    for row in rows:
        indexed[samples.day[row]][samples.factor[row]] = row
    window = np.flatnonzero((start <= data.dates) & (data.dates < stop))
    audit = {"first_calendar_date": str(start), "stop_calendar_date_exclusive": str(stop),
             "calendar_dates": len(window), "eligible_dates": 0, "complete_label_dates": 0,
             "insufficient_eligible_dates": 0, "full_labels_unavailable_dates": 0}
    days = []
    for day in window:
        factors = np.flatnonzero(eligibility[day])
        if len(factors) < TOP_K:
            audit["insufficient_eligible_dates"] += 1
            continue
        audit["eligible_dates"] += 1
        lookup = indexed[day]
        if not all(factor in lookup and samples.asset_count[lookup[factor]] == len(data.assets) for factor in factors):
            audit["full_labels_unavailable_dates"] += 1
            continue
        days.append(np.array([lookup[factor] for factor in factors], dtype=np.int64))
    audit["complete_label_dates"] = len(days)
    if not days:
        raise ValueError(f"No complete candidate days in [{start}, {stop})")
    return days, audit


def rank_order(scores, names):
    if not np.isfinite(scores).all():
        raise ValueError("Nonfinite ranking scores")
    return np.lexsort((names, -scores))


def evaluate_fold(data, fold_name, eval_days, scores):
    samples = data.samples
    candidates = data.candidates
    daily, rankings = [], []
    cursor = 0
    for rows in eval_days:
        block = slice(cursor, cursor + len(rows))
        cursor = block.stop
        date = str(data.dates[samples.day[rows[0]]])
        factors = samples.factor[rows]
        names = np.array([candidates[index].name for index in factors])
        target = samples.target[rows]
        oracle = target[rank_order(target, names)[:TOP_K]].mean(dtype=np.float64)
        selected = {}
        values = {}
        for method in METHODS:
            predictions = scores[method][block]
            order = rank_order(predictions, names)
            top = order[:TOP_K]
            selected[method] = tuple(names[top].tolist())
            values[method] = float(target[top].mean(dtype=np.float64))
            rankings.extend({"fold": fold_name, "date": date, "method": method, "factor": str(names[i]),
                             "family": candidates[factors[i]].family, "rank": rank, "score": float(predictions[i]),
                             "realized_rankic": float(target[i]), "selected": rank <= TOP_K,
                             "assets": int(samples.asset_count[rows[i]]),
                             "label_available": str(samples.label_available[rows[i]])}
                            for rank, i in enumerate(order, 1))
        daily.append({"fold": fold_name, "date": date, "candidates": len(rows), "oracle_rankic": float(oracle),
                      "selected": selected, "realized_rankic": values})
    if any(len(values) != cursor for values in scores.values()):
        raise ValueError("Scores do not match the evaluation candidate inventory")
    return daily, rankings


def pair_statistics(daily, comparisons, settings):
    result = []
    for name, baseline, candidate in comparisons:
        pairs = [(row["fold"], row["date"], (row["realized_rankic"][baseline], row["realized_rankic"][candidate]))
                 for row in daily]
        segments = _segments(pairs)
        block = settings["block_length"]
        blocks = sum(len(segment) // block for segment in segments)
        short = any(len(segment) <= block for segment in segments)
        means = np.asarray([pair[2] for pair in pairs]).mean(axis=0)
        intervals = _bootstrap(segments, block, settings["replicates"], settings["seed"], 1.0)
        ci = _interval(intervals[1] - intervals[0])
        overlap = np.array([len(set(row["selected"][baseline]).intersection(row["selected"][candidate]))
                            for row in daily])
        result.append({"name": name, "baseline": baseline, "candidate": candidate,
                       "n_dates": len(daily), "baseline_top3_rankic": float(means[0]),
                       "candidate_top3_rankic": float(means[1]), "rankic_improvement": float(means[1] - means[0]),
                       "ci": ci, "equivalent_blocks": blocks,
                       "inference_supported": not short and blocks >= settings["min_blocks"],
                       "changed_dates": int((overlap != TOP_K).sum()), "change_rate": float((overlap != TOP_K).mean()),
                       "mean_selected_overlap": float(overlap.mean() / TOP_K)})
    return result


def _historical_market(parent, cache, *, start=None):
    config = parent["config"]
    section = config["data"]
    if parent["phase"] != "validation" or section["data_csv"] is not None or section["universe_csv"] is not None:
        raise ValueError("Expected the public fixed-universe validation study")
    return prepare_market(cache=cache, data_csv=None, universe_csv=None, assets=section["assets"],
                          start=section["start"] if start is None else start, end=config["split"]["test_start"],
                          decision_hour=section["decision_hour"], snapshot_lag_hours=section["snapshot_lag_hours"],
                          min_assets=section["min_assets"], window=config["encoder"]["window"],
                          extend_candidates=extend_candidates)


def _check_source(data, prior):
    for key in ("source", "calendar", "assets"):
        if data.manifest[key] != prior[key]:
            raise ValueError(f"Source differs from the parent study at {key}")
    original = prior["factor_inventory"]
    expanded = data.manifest["factor_inventory"]
    if not 20 <= len(expanded) <= 30 or len(expanded) < len(original):
        raise ValueError("The expanded catalogue is outside the candidate budget")
    fields = prior["descriptor_fields"]
    if data.manifest["descriptor_fields"][:len(fields)] != fields:
        raise ValueError("Existing descriptor fields changed")
    direction = fields.index("direction")
    for before, after in zip(original, expanded):
        if (any(before[key] != after[key] for key in ("name", "family", "expression"))
                or before["descriptor"] != after["descriptor"][:len(fields)]
                or before["descriptor"][direction] != after["direction"]):
            raise ValueError(f"Existing factor definition changed: {before['name']}")
    old_stats = prior["labels"]["per_candidate"]
    if data.manifest["labels"]["per_candidate"][:len(old_stats)] != old_stats:
        raise ValueError("Existing-factor label eligibility changed")


def run(parent, prior, output, cache):
    import scipy

    started = time.perf_counter()
    output.mkdir(parents=True, exist_ok=True)
    config = parent["config"]
    split = config["split"]
    data = _historical_market(parent, cache)
    _check_source(data, prior)
    candidates = data.candidates
    families = {item.family for item in candidates}
    excluded = set(split["holdout_families"])
    eligibility = decision_eligibility(data, excluded)
    folds = make_folds(data, config, "validation")
    recipe = {"phase": "validation", "claim_scope": "exploratory, reused validation periods",
              "code_sha256": _code_revision(), "parent_code_sha256": parent["code_sha256"],
              "factor_inventory_sha256": data.manifest["factor_inventory_sha256"], "methods": METHODS,
              "environment": {"python": platform.python_version(), "numpy": np.__version__,
                              "scipy": scipy.__version__, "device": "cpu"},
              "config": config, "top_k": TOP_K, "ridge_penalty": RIDGE,
              "decision_eligibility": "A candidate needs a complete, nonconstant signal over the fixed universe at decision time. Drawdown-family candidates are reserved and excluded.",
              "label_coverage": "Score a date only when all decision-eligible candidates have mature forward IC targets on the full fixed universe. Report dropped dates by boundary and reason.",
              "rank_ties": "Sort by descending score and then by ascending candidate name. Skip exact target ties in pairwise training.",
              "comparison_gate": "Both fold improvements above zero and pooled 95% paired-date-block CI lower bound above zero with adequate blocks."}
    _write_json(output / "experiment.json", recipe)
    _write_json(output / "data_manifest.json", data.manifest)
    print(f"[qwen-ranking] Fixed {len(candidates)} candidates in {len(families)} families, {len(candidates) - sum(c.family in excluded for c in candidates)} evaluated", flush=True)
    features, feature_names = contextual_features(data)
    all_days, all_rankings = [], []
    coverage = {}
    fits = []
    boundaries = [*split["validation_starts"], split["test_start"]]
    for fold, stop in zip(folds, boundaries[1:], strict=True):
        train_days, train_audit = matched_days(data, fold.train, eligibility, np.datetime64(config["data"]["start"]),
                                               np.datetime64(fold.name))
        eval_days, eval_audit = matched_days(data, fold.evaluate["seen"], eligibility,
                                              np.datetime64(fold.name), np.datetime64(stop))
        coverage[fold.name] = {"train": train_audit, "validation": eval_audit}
        print(f"[qwen-ranking] Fold {fold.name}: {len(train_days)} train days, {len(eval_days)} evaluation days", flush=True)
        eval_rows = np.concatenate(eval_days)
        scores, details = fit_rankers(data, train_days, eval_rows, features, feature_names, ridge=RIDGE)
        fits.append({"fold": fold.name, **details})
        daily, rankings = evaluate_fold(data, fold.name, eval_days, scores)
        all_days.extend(daily)
        all_rankings.extend(rankings)
        print(f"[qwen-ranking] Scored {fold.name}: {len(eval_rows)} candidates across {len(daily)} dates", flush=True)
    settings = config["inference"]
    comparisons = pair_statistics(all_days, PAIRS, settings)
    by_fold = {fold.name: pair_statistics([row for row in all_days if row["fold"] == fold.name], PAIRS, settings)
               for fold in folds}
    primary = comparisons[0]
    supports = (primary["inference_supported"] and primary["ci"][0] > 0
                and all(rows[0]["rankic_improvement"] > 0 for rows in by_fold.values()))
    report = {"status": "complete", "phase": "validation", "experiment_sha256": _digest(recipe),
              "expected_runs": [fold.name for fold in folds], "completed_runs": [fold.name for fold in folds],
              "candidate_count": len(candidates), "catalog_family_count": len(families),
              "evaluated_candidates": sorted({row["factor"] for row in all_rankings}),
              "evaluated_families": sorted({row["family"] for row in all_rankings}),
              "n_dates": len(all_days), "top_k": TOP_K, "supports_more_model_compute": supports,
              "mean_top3_rankic": {method: float(np.mean([row["realized_rankic"][method] for row in all_days]))
                                   for method in METHODS},
              "oracle_top3_mean_rankic": float(np.mean([row["oracle_rankic"] for row in all_days])),
              "settings": settings, "comparisons": comparisons, "by_fold": by_fold,
              "coverage": coverage, "elapsed_seconds": time.perf_counter() - started}
    day_records = ({"fold": row["fold"], "date": row["date"], "candidates": row["candidates"],
                    "method": method, "selected": "|".join(row["selected"][method]),
                    "mean_rankic": row["realized_rankic"][method], "oracle_top3_rankic": row["oracle_rankic"]}
                   for row in all_days for method in METHODS)
    _write_csv(output / "rankings.csv", all_rankings[0].keys(), all_rankings)
    _write_csv(output / "top3_by_date.csv", ("fold", "date", "candidates", "method", "selected", "mean_rankic",
                                             "oracle_top3_rankic"), day_records)
    _write_json(output / "ranker_parameters.json", fits)
    _write_json(output / "report.json", report)
    print(f"[qwen-ranking] Complete: {len(all_days)} paired dates, {len(all_rankings)} scored rows", flush=True)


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
