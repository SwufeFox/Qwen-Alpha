"""Audit training-only signal redundancy and compare public candidate pools on validation."""
from __future__ import annotations

import argparse
from collections import Counter
from dataclasses import replace
from hashlib import sha256
from itertools import combinations
import json
from pathlib import Path
import platform
from tempfile import NamedTemporaryFile

import numpy as np
from numpy.lib.stride_tricks import sliding_window_view

from .market import FEATURES, MarketData, _candidate, _rank_channel, _ranks, prepare_market
from .rankic import _digest, _read_json, _write_csv, _write_json
from .rankic_data import _eligible_before, factor_medians, make_folds
from .ranking_catalog import _catalog_descriptor, _safe_divide, extend_candidates
from .ranking_models import contextual_features, fit_rankers
from .ranking_study import (
    CONTEXT, MEDIAN, PAIRS, RIDGE, TOP_K, decision_eligibility, evaluate_fold, matched_days,
    pair_statistics,
)
from .reporting import _bootstrap, _interval, _segments


_START = "2022-01-01"
_FOLDS = ("2023-01-01", "2024-01-01")
_VALIDATION_STOP = "2025-08-01"
_ORIGINAL_COUNT = 28
_RESERVED = frozenset({"drawdown"})
_MIN_ASSETS = 16
_DUPLICATE_RHO = 0.90
_DUPLICATE_DATES = 60
_INFERENCE = {"block_length": 20, "replicates": 2000, "seed": 1729, "min_blocks": 20}
_SOURCE_SHA256 = "91167743a683d87d7f50146ec64a9c38c5d144a8dca3098967d3f5b08dce8906"
_ORIGINAL_INVENTORY_SHA256 = "49613cdf080017c584bfce3e255ce878fee0b978e3bc7db08861eb7d043929c1"
_ORIGINAL_VALIDATION_LABELS_SHA256 = "57eba8a2d5552a16891ae9d1bb18e828bf01336fe2eaa933eab6f6c14632559e"


def _extend_public_controls(market, observed, membership, candidates, alpha, alpha_observed):
    candidates, alpha, alpha_observed = extend_candidates(
        market, observed, membership, candidates, alpha, alpha_observed,
    )
    extra = np.zeros((*membership.shape, 3), dtype=alpha.dtype)
    masks = np.zeros(extra.shape, dtype=bool)
    controls = []

    def history(channel):
        index = FEATURES.index(channel)
        values = np.pad(market[:, :, index].astype(np.float64), ((19, 0), (0, 0)))
        valid = np.pad(observed[:, :, index] & np.isfinite(market[:, :, index]), ((19, 0), (0, 0)))
        return sliding_window_view(values, 20, axis=0), sliding_window_view(valid, 20, axis=0)

    def add(name, family, formula, values, complete, numerator, *, denominator=None, direction=1, **fields):
        candidate = _candidate(name, family, f"rank_cs({formula})", numerator,
                               denominator=denominator, direction=direction)
        index = len(controls)
        controls.append(_catalog_descriptor(candidate, **fields))
        valid = membership & complete & np.isfinite(values)
        for day in np.flatnonzero(valid.any(axis=1)):
            _rank_channel(values[day], valid[day], extra[day, :, index], masks[day, :, index])

    r1, has_r1 = history("r1")
    short = r1[..., -10:]
    path, path_valid = _safe_divide(short.sum(axis=-1), np.abs(short).sum(axis=-1),
                                    has_r1[..., -10:].all(axis=-1))
    add("public_path_efficiency_10", "trend_shape", "sum(r1[t-9:t])/sum(abs(r1[t-9:t]))",
        path, path_valid, "r1", denominator="r1", window=10, operation_sum=1)

    gains = np.square(np.maximum(r1, 0)).sum(axis=-1)
    losses = np.square(np.minimum(r1, 0)).sum(axis=-1)
    asymmetry, asymmetry_valid = _safe_divide(gains - losses, gains + losses, has_r1.all(axis=-1))
    add("public_return_asymmetry_20", "return_shape", "(up_square_sum_20 - down_square_sum_20)/"
        "(up_square_sum_20 + down_square_sum_20)", asymmetry, asymmetry_valid, "r1",
        denominator="r1", window=20, moment_order=2)

    ranks, has_ranks = history("cross_section_rank_r1")
    reversal = ranks.mean(axis=-1) - ranks[..., -5:].mean(axis=-1)
    add("public_relative_rank_reversal_5_20", "rank_stability",
        "mean(cross_section_rank_r1[t-19:t]) - mean(cross_section_rank_r1[t-4:t])",
        reversal, has_ranks.all(axis=-1), "cross_section_rank_r1", direction=-1,
        window=20, short_window=5, operation_spread=1)
    return (*candidates, *controls), np.concatenate((alpha, extra), axis=-1), np.concatenate((alpha_observed, masks), axis=-1)


def _config(base, raw_end):
    data = base["data"]
    if (data["data_csv"] is not None or data["universe_csv"] is not None or data["decision_hour"] != 2
            or data["snapshot_lag_hours"] != 1 or data["min_assets"] != _MIN_ASSETS or base["encoder"]["window"] != 64):
        raise ValueError("Use the original public fixed-universe recipe for the candidate study")
    return {**base, "data": {**data, "start": _START, "end": raw_end},
            "split": {"validation_starts": list(_FOLDS), "test_start": raw_end,
                      "holdout_families": sorted(_RESERVED), "gap_days": 0,
                      "max_train_dates": None, "max_eval_dates": None},
            "inference": _INFERENCE}


def _prepare(config, cache) -> MarketData:
    section = config["data"]
    data = prepare_market(cache=cache, data_csv=None, universe_csv=None, assets=section["assets"],
                          start=section["start"], end=section["end"], decision_hour=section["decision_hour"],
                          snapshot_lag_hours=section["snapshot_lag_hours"], min_assets=_MIN_ASSETS,
                          window=config["encoder"]["window"], extend_candidates=_extend_public_controls)
    if _digest(data.manifest["source"]) != _SOURCE_SHA256:
        raise ValueError("Coin Metrics files, ordering or source policy differ from the published ranking study")
    inventory = data.manifest["factor_inventory"][:_ORIGINAL_COUNT]
    original_digest = sha256(json.dumps(inventory, sort_keys=True, separators=(",", ":")).encode("utf-8")).hexdigest()
    if original_digest != _ORIGINAL_INVENTORY_SHA256:
        raise ValueError("The published ranking inventory was modified")
    if section["end"] == _VALIDATION_STOP:
        labels = data.manifest["labels"]["per_candidate"][:_ORIGINAL_COUNT]
        if _digest(labels) != _ORIGINAL_VALIDATION_LABELS_SHA256:
            raise ValueError("Original candidate validation label coverage changed")
    return data


def _write_atomic_csv(path, rows):
    with NamedTemporaryFile(dir=path.parent, delete=False) as handle:
        temporary = Path(handle.name)
    try:
        _write_csv(temporary, rows[0].keys(), rows)
        temporary.replace(path)
    finally:
        temporary.unlink(missing_ok=True)


def _pair_audit(data, fold, dates, factors):
    view = np.ix_(dates, np.arange(len(data.assets)), factors)
    values = data.alpha[view]
    observed = data.alpha_observed[view]
    complete = observed.all(axis=(1, 2))
    full = values[complete].transpose(0, 2, 1)
    ranks = np.empty(full.shape, dtype=np.float64)
    for day, factor in np.ndindex(full.shape[:2]):
        ranks[day, factor] = _ranks(full[day, factor])
    ranks -= ranks.mean(axis=-1, keepdims=True)
    norms = np.linalg.norm(ranks, axis=-1, keepdims=True)
    normalized = np.divide(ranks, norms, out=np.full_like(ranks, np.nan), where=norms > 0)
    partial = np.flatnonzero(~complete)
    n_assets = len(data.assets)
    rows = []
    for left, right in combinations(range(len(factors)), 2):
        daily = np.clip(np.einsum("ij,ij->i", normalized[:, left], normalized[:, right]), -1.0, 1.0)
        daily = daily[np.isfinite(daily)].tolist()
        valid_asset_days = len(daily) * n_assets
        common_asset_days = int(complete.sum()) * n_assets
        for day in partial:
            use = observed[day, :, left] & observed[day, :, right]
            count = int(use.sum())
            common_asset_days += count
            if count < _MIN_ASSETS:
                continue
            x = _ranks(values[day, use, left])
            y = _ranks(values[day, use, right])
            x -= x.mean()
            y -= y.mean()
            norm = np.linalg.norm(x) * np.linalg.norm(y)
            if norm > 0:
                daily.append(float(np.clip(np.dot(x, y) / norm, -1.0, 1.0)))
                valid_asset_days += count
        a, b = (data.candidates[factors[i]] for i in (left, right))
        mean_abs = float(np.abs(daily).mean()) if daily else None
        rows.append({"fold": fold, "left": a.name, "right": b.name,
                     "left_family": a.family, "right_family": b.family,
                     "includes_public_control": any(factors[i] >= _ORIGINAL_COUNT for i in (left, right)),
                     "training_dates": int(dates.size), "matched_dates": len(daily),
                     "common_asset_days": common_asset_days, "matched_asset_days": valid_asset_days,
                     "mean_signed_spearman": float(np.mean(daily)) if daily else None,
                     "mean_absolute_spearman": mean_abs,
                     "close_duplicate": len(daily) >= _DUPLICATE_DATES and mean_abs >= _DUPLICATE_RHO})
    return rows


def _audit(data, config, recipe, output):
    factors = np.array([i for i, item in enumerate(data.candidates) if item.family not in _RESERVED])
    samples = data.samples
    folds, pair_rows = {}, []
    for fold in _FOLDS:
        train = _eligible_before(data, fold, config["data"]["decision_hour"], 0)
        train = train[np.isin(samples.factor[train], factors)]
        dates = np.unique(samples.day[train])
        rows = _pair_audit(data, fold, dates, factors)
        pair_rows.extend(rows)
        full = train[samples.asset_count[train] == len(data.assets)]
        medians = factor_medians(samples.target[full], samples.factor[full], len(data.candidates))
        counts = np.bincount(samples.factor[full], minlength=len(data.candidates))
        folds[fold] = {"first_training_date": str(data.dates[dates[0]]),
                       "last_training_date": str(data.dates[dates[-1]]), "training_dates": int(dates.size),
                       "factor_training_medians": [
                           {"factor": data.candidates[i].name, "family": data.candidates[i].family,
                            "rankic": float(medians[i]) if counts[i] else None, "matched_rows": int(counts[i])}
                           for i in factors
                       ],
                       "close_duplicates": [row for row in rows if row["close_duplicate"]]}
    _write_atomic_csv(output / "signal_pairs.csv", pair_rows)
    _write_json(output / "report.json", {"status": "complete", "phase": "validation",
                "claim_scope": recipe["claim_scope"], "experiment_sha256": _digest(recipe),
                "expected_runs": list(_FOLDS), "completed_runs": list(folds),
                "original_inventory": _family_counts(data.candidates[:_ORIGINAL_COUNT]),
                "original_evaluated": _family_counts(tuple(data.candidates[i] for i in factors if i < _ORIGINAL_COUNT)),
                "expanded_evaluated": _family_counts(tuple(data.candidates[i] for i in factors)),
                "close_duplicate_threshold": {"mean_absolute_spearman": _DUPLICATE_RHO,
                                              "matched_dates": _DUPLICATE_DATES}, "folds": folds})


def _family_counts(candidates):
    return dict(sorted(Counter(item.family for item in candidates).items()))


def _common_days(original, expanded, original_days, expanded_days, original_to_expanded):
    left = {original.samples.day[rows[0]]: rows for rows in original_days}
    right = {expanded.samples.day[rows[0]]: rows for rows in expanded_days}
    days = sorted(left.keys() & right.keys())
    if not days:
        raise ValueError("The candidate pools have no common mature days")
    for day in days:
        raw_rows = right[day]
        overlap = raw_rows[expanded.samples.factor[raw_rows] < _ORIGINAL_COUNT]
        if not np.array_equal(original_to_expanded[left[day]], overlap):
            raise ValueError("Original candidate rows differ across pools on a matched date")
    return [left[day] for day in days], [right[day] for day in days]


def _gain_rows(original, expanded):
    rows = []
    for before, after in zip(original, expanded, strict=True):
        if (before["fold"], before["date"]) != (after["fold"], after["date"]):
            raise ValueError("Original and expanded Top-3 output does not align on dates")
        old, new = before["realized_rankic"], after["realized_rankic"]
        rows.append({"fold": before["fold"], "date": before["date"],
                     "original_candidates": before["candidates"], "expanded_candidates": after["candidates"],
                     "original_gain": old[CONTEXT] - old[MEDIAN], "expanded_gain": new[CONTEXT] - new[MEDIAN]})
    return rows


def _difference_in_gain(rows):
    pairs = [(row["fold"], row["date"], (row["original_gain"], row["expanded_gain"])) for row in rows]
    segments = _segments(pairs)
    block = _INFERENCE["block_length"]
    blocks = sum(len(segment) // block for segment in segments)
    draws = _bootstrap(segments, block, _INFERENCE["replicates"], _INFERENCE["seed"], 1.0)
    gains = {fold: float(np.mean([p[2][1] - p[2][0] for p in pairs if p[0] == fold])) for fold in _FOLDS}
    ci = _interval(draws[1] - draws[0])
    supported = blocks >= _INFERENCE["min_blocks"] and all(len(segment) > block for segment in segments)
    return {"n_dates": len(rows), "expanded_minus_original_within_pool_gain": float(np.mean([
                right - left for _, _, (left, right) in pairs])), "by_fold": gains,
            "ci": ci, "equivalent_blocks": blocks, "inference_supported": supported,
            "gate_passed": supported and ci[0] > 0 and all(gain > 0 for gain in gains.values())}


def _compare(expanded, config, recipe, output):
    samples = expanded.samples
    original_mask = samples.factor < _ORIGINAL_COUNT
    original_to_expanded = np.flatnonzero(original_mask)
    original_samples = replace(samples, **{name: getattr(samples, name)[original_mask] for name in (
        "day", "factor", "target", "asset_count", "label_end", "label_available",
    )})
    original = replace(expanded, samples=original_samples, candidates=expanded.candidates[:_ORIGINAL_COUNT],
                       alpha=expanded.alpha[..., :_ORIGINAL_COUNT],
                       alpha_observed=expanded.alpha_observed[..., :_ORIGINAL_COUNT])
    if _family_counts(original.candidates).keys() != _family_counts(expanded.candidates).keys():
        raise ValueError("Public controls must use existing contextual feature families")
    markets = {"original": original, "expanded": expanded}
    folds = {name: make_folds(data, config, "validation") for name, data in markets.items()}
    eligibility = {name: decision_eligibility(data, _RESERVED) for name, data in markets.items()}
    full_features, feature_names = contextual_features(expanded)
    features = {"original": full_features[original_mask], "expanded": full_features}
    daily = {name: [] for name in markets}
    coverage = {}
    for index, (fold_name, stop) in enumerate(zip(_FOLDS, (*_FOLDS[1:], _VALIDATION_STOP), strict=True)):
        windows = {"train": (np.datetime64(_START), np.datetime64(fold_name)),
                   "validation": (np.datetime64(fold_name), np.datetime64(stop))}
        matched = {}
        coverage[fold_name] = {}
        for scope, (start, end) in windows.items():
            per_pool = {}
            pre_match = {}
            for name, data in markets.items():
                fold = folds[name][index]
                indices = fold.train if scope == "train" else fold.evaluate["seen"]
                per_pool[name], pre_match[name] = matched_days(data, indices, eligibility[name], start, end)
            old_days, new_days = _common_days(original, expanded, per_pool["original"], per_pool["expanded"],
                                              original_to_expanded)
            matched[scope] = {"original": old_days, "expanded": new_days}
            coverage[fold_name][scope] = {"n_common_dates": len(old_days), "per_pool_before_matching": pre_match,
                                          "rows": {name: sum(map(len, days)) for name, days in matched[scope].items()}}
        for name, data in markets.items():
            evaluate = matched["validation"][name]
            scores, _ = fit_rankers(data, matched["train"][name], np.concatenate(evaluate), features[name],
                                    feature_names, ridge=RIDGE)
            days, _ = evaluate_fold(data, fold_name, evaluate, scores)
            daily[name].extend(days)
    results = {}
    for name, days in daily.items():
        combined = pair_statistics(days, PAIRS, _INFERENCE)
        by_fold = {fold: pair_statistics([row for row in days if row["fold"] == fold], PAIRS, _INFERENCE)
                   for fold in _FOLDS}
        primary = combined[0]
        results[name] = {"candidate_count": sum(c.family not in _RESERVED for c in markets[name].candidates),
                         "paired_top3": combined, "by_fold": by_fold,
                         "gate_passed": primary["inference_supported"] and primary["ci"][0] > 0
                         and all(stats[0]["rankic_improvement"] > 0 for stats in by_fold.values())}
    gains = _gain_rows(daily["original"], daily["expanded"])
    _write_atomic_csv(output / "paired_gains_by_date.csv", gains)
    _write_json(output / "report.json", {"status": "complete", "phase": "validation",
                "claim_scope": recipe["claim_scope"], "experiment_sha256": _digest(recipe),
                "expected_runs": list(_FOLDS), "completed_runs": list(coverage), "coverage": coverage,
                "pools": results, "difference_in_gain": _difference_in_gain(gains)})


def run(spec: dict, output: Path, batch_root: Path) -> None:
    """Run the frozen CPU stage using the batch's pinned market cache."""
    stage = spec["stage"]
    if stage not in ("audit", "compare") or spec["device"] != "cpu":
        raise ValueError("Use stage audit or compare on CPU")
    raw_end = _FOLDS[-1] if stage == "audit" else _VALIDATION_STOP
    config = _config(spec["base_config"], raw_end)
    recipe = {"task_id": spec["task_id"], "stage": stage, "device": "cpu", "phase": "validation",
              "claim_scope": "探索性，复用既有验证窗口", "raw_end_exclusive": raw_end,
              "modeled_start": _START, "folds": list(_FOLDS), "source_sha256": _SOURCE_SHA256,
              "original_inventory_sha256": _ORIGINAL_INVENTORY_SHA256,
              "module_sha256": sha256(Path(__file__).read_bytes()).hexdigest(),
              "python": platform.python_version(), "numpy": np.__version__, "min_assets": _MIN_ASSETS,
              "reserved_families": sorted(_RESERVED)}
    if stage == "audit":
        recipe["protocol"] = {"min_mean_daily_absolute_spearman": _DUPLICATE_RHO,
                              "min_valid_dates": _DUPLICATE_DATES,
                              "scope": "逐折绑定成熟训练日期，逐日按共同可观测资产重排秩。"}
    else:
        import scipy

        recipe.update({"scipy": scipy.__version__, "inference": _INFERENCE, "top_k": TOP_K, "ridge": RIDGE,
                       "primary": "扩展池的条件配对排名相对本池中位数在两折均提升，合并区间下限大于零。",
                       "secondary": "扩展池的池内增益相对原始池在两折均提升，合并区间下限大于零。"})
    output.mkdir(parents=True, exist_ok=True)
    recipe_path = output / "experiment.json"
    if recipe_path.exists() and _read_json(recipe_path) != recipe:
        raise ValueError("The output directory already contains a different candidate experiment")
    _write_json(recipe_path, recipe)
    data = _prepare(config, batch_root / "cache")
    _write_json(output / "data_manifest.json", data.manifest)
    if stage == "audit":
        _audit(data, config, recipe, output)
    else:
        _compare(data, config, recipe, output)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--spec", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--batch-root", type=Path, required=True)
    args = parser.parse_args()
    run(_read_json(args.spec), args.output, args.batch_root)


if __name__ == "__main__":
    main()
