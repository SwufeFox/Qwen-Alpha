"""Audit and test first-edition H.10 dollar changes on the frozen development folds."""
from __future__ import annotations

import argparse
from pathlib import Path
import platform
import time

import numpy as np

from .market import FEATURES, MarketData, _log_return
from .rankic import PREDICTION_FIELDS, _digest, _inventory, _market, _prediction_records, _read_json, _write_csv, _write_json
from .rankic_data import Fold, factor_medians, make_folds
from .reporting import _segments, evaluate_predictions
from .research_diagnostics import _DEVELOPMENT_END, _experiment, _publish
from .research_rankic import BASELINE, _top3


_PRICE = "price_ridge"
_H10 = "price_h10_ridge"
_SEED = 11
_FEATURES = ("r5_mean", "r5_std", "aligned_crypto_return", "h10_dollar_return")
_WIDTHS = {_PRICE: 3, _H10: 4}
_COMPARISONS = (
    ("h10_vs_price", _PRICE, _H10),
    ("h10_vs_history", BASELINE, _H10),
    ("price_vs_history", BASELINE, _PRICE),
)
_LABEL_FIELDS = ("fold", "date", "factor", "family", "target", "assets", "label_end", "label_available")


def _daily_features(data: MarketData, releases: list[dict], min_assets: int, max_age: int):
    if data.close is None:
        raise ValueError("H.10 alignment needs the frozen reference close panel")
    available = np.array([row["available_at_utc"] for row in releases], dtype="datetime64[s]")
    observed = np.array([row["observation"] for row in releases], dtype="datetime64[D]")
    weeks = np.array([row["week_start"] for row in releases], dtype="datetime64[D]")
    if (len(releases) < 2 or np.isnat(available).any() or np.isnat(weeks).any()
            or np.any(available[1:] <= available[:-1]) or np.any(weeks[1:] <= weeks[:-1])
            or np.any(observed >= available)):
        raise ValueError("Use consecutive, chronological first-edition H.10 release records")
    levels = np.array([row["value"] for row in releases], dtype=np.float64)
    latest = np.searchsorted(available, data.decision_time, side="right") - 1
    matrix = np.full((len(data.dates), len(_FEATURES)), np.nan)
    price_counts = np.zeros((len(data.dates), 2), dtype=np.int64)
    reasons = {}
    r5_column = FEATURES.index("r5")
    for day, current in enumerate(latest):
        if current < 1 or data.decision_time[day] - available[current] > np.timedelta64(max_age, "D"):
            reasons[day] = "no_fresh_release_pair"
            continue
        previous = current - 1
        if (weeks[current] - weeks[previous] != np.timedelta64(7, "D")
                or not (np.isfinite(levels[previous:current + 1]) & (levels[previous:current + 1] > 0)).all()):
            reasons[day] = "unavailable_or_nonadjacent_release"
            continue
        dates = observed[previous:current + 1]
        ends = np.searchsorted(data.dates, dates)
        if np.any(ends > day) or not np.array_equal(data.dates[ends], dates):
            reasons[day] = "missing_price_window"
            continue
        closes = data.close[ends]
        paired = np.isfinite(closes).all(axis=0) & (closes > 0).all(axis=0)
        r5 = data.market[day, :, r5_column]
        r5 = r5[data.observed[day, :, r5_column] & np.isfinite(r5)]
        price_counts[day] = len(r5), np.count_nonzero(paired)
        if min(price_counts[day]) < min_assets:
            reasons[day] = "insufficient_price_assets"
            continue
        crypto = _log_return(closes[1, paired], closes[0, paired])
        matrix[day] = (r5.mean(dtype=np.float64), r5.std(dtype=np.float64), crypto.mean(),
                       np.log(levels[current] / levels[previous]))
    return matrix, latest, price_counts, reasons


def _common_rows(data, rows, reasons, factor_count):
    days, counts = np.unique(data.samples.day[rows], return_counts=True)
    excluded = {}
    selected = []
    for day, count in zip(days, counts, strict=True):
        reason = reasons.get(day) if count == factor_count else "incomplete_mature_labels"
        if reason is None:
            selected.append(day)
        else:
            excluded.setdefault(reason, []).append(str(data.dates[day]))
    return np.asarray(selected, dtype=np.int64), excluded


def prepare_inputs(spec: dict, cache: Path):
    """Rebuild the approved sample inventory and audit coverage without fitting."""
    config = spec["config"]
    section, split = config["data"], config["split"]
    if (spec["device"] != "cpu" or section["data_csv"] is not None or section["universe_csv"] is not None
            or not section["end"] == split["test_start"] == _DEVELOPMENT_END):
        raise ValueError("Use the pinned development-only panel on CPU")
    data = _market(config, cache, "validation", include_close=True)
    if _digest(data.manifest) != spec["dataset_sha256"]:
        raise ValueError("Market manifest differs from the frozen future RankIC study")
    original = make_folds(data, config, "validation")
    expected = [(row["fold"], row["evaluate"]) for row in spec["expected_development_folds"]]
    if [(row["fold"], row["evaluate"]) for row in _inventory(original, data)] != expected:
        raise ValueError("Evaluation labels differ from the frozen development fold coverage")
    factor_count = sum(candidate.family not in split["holdout_families"] for candidate in data.candidates)
    releases = spec["releases"]
    matrix, latest, price_counts, reasons = _daily_features(data, releases, section["min_assets"], spec["max_release_age_days"])
    folds, coverage, entries = [], {}, []
    selected_days = set()
    for fold, (_, counts) in zip(original, expected, strict=True):
        train_days, train_gaps = _common_rows(data, fold.train, reasons, factor_count)
        eval_days, eval_gaps = _common_rows(data, fold.evaluate["seen"], reasons, factor_count)
        train_days = train_days[-spec["train_dates"]:]
        train = fold.train[np.isin(data.samples.day[fold.train], train_days)]
        eval_rows = fold.evaluate["seen"]
        evaluate = eval_rows[np.isin(data.samples.day[eval_rows], eval_days)]
        train_dates, eval_dates = data.dates[train_days].astype(str).tolist(), data.dates[eval_days].astype(str).tolist()
        observed_train_releases = len(np.unique(latest[train_days]))
        eval_total = counts["seen"]["dates"]
        coverage[fold.name] = {"train_dates": train_dates, "evaluation_dates": eval_dates,
                               "train_releases": observed_train_releases, "eligible_evaluation_dates": eval_total,
                               "train_gaps": train_gaps, "evaluation_gaps": eval_gaps,
                               "coverage_passed": (len(train_days) == spec["train_dates"]
                                                   and observed_train_releases >= spec["min_training_releases"]
                                                   and len(eval_days) >= eval_total * spec["min_evaluation_fraction"])}
        selected_days.update(train_days)
        selected_days.update(eval_days)
        entries.extend((fold.name, day, None) for day in eval_dates)
        folds.append(Fold(fold.name, train, {"seen": evaluate}))
    block = config["inference"]["block_length"]
    segments = _segments(entries)
    blocks = sum(len(segment) // block for segment in segments)
    fixed_dates = sum(len(segment) for segment in segments if len(segment) <= block)
    passed = all(row["coverage_passed"] for row in coverage.values()) and blocks >= config["inference"]["min_blocks"] and not fixed_dates
    daily = {}
    for day in sorted(selected_days):
        current = latest[day]
        daily[str(data.dates[day])] = {"published": releases[current]["published"],
                                       "previous_published": releases[current - 1]["published"],
                                       "r5_assets": int(price_counts[day, 0]), "aligned_assets": int(price_counts[day, 1])}
    boundaries = {}
    for release in releases:
        if release["published"] not in {"2024-01-16", "2024-03-11"}:
            continue
        time_utc = np.datetime64(release["available_at_utc"], "s")
        first = int(np.searchsorted(data.decision_time, time_utc))
        boundaries[release["published"]] = {
            "available_at_utc": str(time_utc),
            "decisions": [{"cutoff": str(data.decision_time[day]), "latest_release": releases[latest[day]]["published"],
                           "eligible": day not in reasons} for day in (first - 1, first)],
        }
    audit = {"schema_version": 1, "phase": "coverage_only", "status": "pass" if passed else "inconclusive",
             "price_manifest_sha256": spec["dataset_sha256"], "h10_source_manifest_sha256": spec["h10_source_manifest_sha256"],
             "factors_per_date": factor_count, "folds": coverage, "selected_days": daily, "publication_examples": boundaries,
             "equivalent_blocks": blocks, "fixed_dates": fixed_dates,
             "segments": [{"fold": segment[0][0], "start": segment[0][1], "end": segment[-1][1], "days": len(segment)}
                          for segment in segments]}
    return data, matrix, folds, audit


def _fit_fold(data: MarketData, matrix: np.ndarray, fold: Fold, penalty: float):
    samples = data.samples
    train, evaluate = fold.train, fold.evaluate["seen"]
    train_factors, eval_factors = samples.factor[train], samples.factor[evaluate]
    medians = factor_medians(samples.target[train], train_factors, len(data.candidates))
    distinct = matrix[np.unique(samples.day[train])]
    mean, scale = distinct.mean(axis=0), distinct.std(axis=0)
    constant = np.ptp(distinct, axis=0) == 0
    scale[constant] = 1.0
    fit = (matrix[samples.day[train]] - mean) / scale
    forward = (matrix[samples.day[evaluate]] - mean) / scale
    fit[:, constant] = forward[:, constant] = 0.0
    residual = samples.target[train].astype(np.float64) - medians[train_factors]
    base = medians[eval_factors]
    scores, coefficients = {BASELINE: base}, {}
    for method, width in _WIDTHS.items():
        forecast = base.astype(np.float64)
        weights = {}
        for factor in np.unique(train_factors):
            train_mask, eval_mask = train_factors == factor, eval_factors == factor
            x = fit[train_mask, :width]
            coef = np.linalg.solve(x.T @ x + penalty * np.eye(width), x.T @ residual[train_mask])
            forecast[eval_mask] += forward[eval_mask, :width] @ coef
            weights[data.candidates[factor].name] = coef.tolist()
        if not np.isfinite(forecast).all():
            raise FloatingPointError(f"Nonfinite forecast for {fold.name}/{method}")
        scores[method] = np.clip(forecast, -1.0, 1.0)
        coefficients[method] = weights
    return scores, {"mean": mean.tolist(), "scale": scale.tolist(), "constant": constant.tolist(),
                    "coefficients": coefficients,
                    "factor_medians": {data.candidates[factor].name: float(medians[factor]) for factor in np.unique(train_factors)}}


def evaluate(rows: list[dict], settings: dict) -> dict:
    """Recompute paired MAE, realized Top-3 and the predeclared continuation gate."""
    comparisons = [(name, base, "joint", arm, "joint") for name, base, arm in _COMPARISONS]

    def score(values):
        metrics = evaluate_predictions(values, comparisons=comparisons, **settings)
        metrics["comparisons"] = [pair for pair in metrics["comparisons"] if pair["scope"] == "seen"]
        return metrics

    partitions = {fold: [row for row in rows if row["fold"] == fold] for fold in sorted({row["fold"] for row in rows})}
    by_fold = {fold: score(values)["comparisons"] for fold, values in partitions.items()}
    pooled = score(rows)
    incremental, history, _ = pooled["comparisons"]
    positive_folds = all(all((pair["relative_improvement"] or 0) > 0 for pair in pairs[:2]) for pairs in by_fold.values())
    interval = incremental["ci"]
    supports = (positive_folds and history["status"] == "engineering_support" and interval is not None
                and interval[0] > 0 and not incremental["fixed_dates"]
                and incremental["equivalent_blocks"] >= settings["min_blocks"])
    return {**pooled, "by_fold": by_fold, "secondary_top3_by_seed": _top3(rows, _COMPARISONS, settings),
            "secondary_top3_by_fold": {fold: _top3(values, _COMPARISONS, settings)[str(_SEED)]
                                       for fold, values in partitions.items()}, "supports_development_followup": supports}


def run(spec: dict, output: Path, batch: Path) -> None:
    began = time.perf_counter()
    frozen = spec["coverage_sha256"]
    penalty = spec["ridge_penalty"]
    if not np.isfinite(penalty) or penalty <= 0:
        raise ValueError("Use a positive finite ridge penalty")
    data, matrix, folds, audit = prepare_inputs(spec, batch / "cache/coinmetrics")
    if audit["status"] != "pass" or _digest(audit) != frozen:
        raise ValueError("Colab input coverage differs from the approved local H.10 audit")
    config = spec["config"]
    report = {"schema_version": 1, "task_id": spec["task_id"], "stage": spec["stage"], "phase": "validation",
              "claim_scope": "exploratory, reused validation periods", "status": "running", "config": config,
              "environment": {"device": "cpu", "python": platform.python_version(), "numpy": np.__version__},
              "primary_comparison": _COMPARISONS[0][0], "expected_runs": [f"{fold.name}/{method}" for fold in folds for method in _WIDTHS],
              "completed_runs": []}
    protocol = {"claim_scope": report["claim_scope"], "dataset_sha256": spec["dataset_sha256"], "coverage_sha256": frozen,
                "h10_source_manifest_sha256": spec["h10_source_manifest_sha256"], "parent_experiment": spec["parent_experiment"],
                "feature_names": _FEATURES, "model_feature_counts": _WIDTHS, "ridge_penalty": penalty, "seed": _SEED,
                "folds": _inventory(folds, data), "primary_comparison": _COMPARISONS[0][0]}
    output.mkdir(parents=True, exist_ok=True)
    _experiment(output, report, protocol)
    _write_json(output / "data_manifest.json", data.manifest)
    _write_json(output / "coverage_audit.json", audit)
    feature_rows = ({"date": day, **provenance, **dict(zip(_FEATURES, matrix[np.searchsorted(data.dates, np.datetime64(day, "D"))], strict=True))}
                    for day, provenance in audit["selected_days"].items())
    _write_csv(output / "daily_features.csv", ("date", "published", "previous_published", "r5_assets", "aligned_assets", *_FEATURES), feature_rows)
    predictions, training, fits = [], [], {}
    for fold in folds:
        print(f"[qwen-research] H.10 fit {fold.name}: {len(fold.train)} training, {len(fold.evaluate['seen'])} evaluation rows", flush=True)
        scores, fits[fold.name] = _fit_fold(data, matrix, fold, penalty)
        for method, values in scores.items():
            predictions.extend(_prediction_records(data, fold, (method, "joint"), _SEED, {"seen": values}))
        train = Fold(fold.name, fold.train, {"train": fold.train})
        training.extend(_prediction_records(data, train, (BASELINE, "joint"), _SEED, {"train": data.samples.target[fold.train]}))
        report["completed_runs"].extend(f"{fold.name}/{method}" for method in _WIDTHS)
    _write_json(output / "fit_details.json", fits)
    _write_csv(output / "training_labels.csv", _LABEL_FIELDS, training)
    report.update(evaluate(predictions, config["inference"]))
    report.update(status="complete", elapsed_seconds=time.perf_counter() - began)
    _publish(output, report, PREDICTION_FIELDS, predictions)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--spec", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--batch-root", type=Path, required=True)
    args = parser.parse_args()
    run(_read_json(args.spec), args.output, args.batch_root)


if __name__ == "__main__":
    main()
