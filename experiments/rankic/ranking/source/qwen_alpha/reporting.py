"""Date-balanced RankIC error and paired time-block inference."""

from collections import defaultdict
from dataclasses import dataclass, field
from datetime import date
from math import isclose, isfinite
from operator import index
from statistics import stdev

import numpy as np


_SCOPES = ("seen", "unseen")
_VIEWS = ("joint", "market", "alpha")
_THRESHOLD = 0.05
_CONFIDENCE = 0.95


@dataclass(frozen=True, slots=True)
class _Prediction:
    target: float
    loss: float
    family: str
    assets: int


@dataclass(slots=True)
class _Inventory:
    rows: dict[tuple[str, str, int], _Prediction] = field(default_factory=dict)
    n_rows: int = 0

    @property
    def duplicates(self):
        return self.n_rows - len(self.rows)


def _number(value):
    try:
        return float(value)
    except (TypeError, ValueError, OverflowError):
        return float("nan")


def _mean(values):
    # Incremental means avoid overflowing the sum of finite nonnegative losses.
    mean = 0.0
    for count, value in enumerate(values, 1):
        mean += (value - mean) / count
    return mean


def _metrics(rows, n_rows):
    dates = set()
    by_seed = defaultdict(lambda: defaultdict(list))
    for (day, _, seed), prediction in sorted(rows.items()):
        dates.add(day)
        by_seed[seed][day].append(prediction.loss)
    result = {
        "n_rows": n_rows,
        "n_dates": len(dates),
        "n_seeds": len(by_seed),
        "status": "ok",
        "reason": None,
        "mae": None,
        "per_seed": [],
        "seed_mae_sd": None,
    }
    if n_rows != len(rows):
        result.update(status="invalid_results", reason=f"{n_rows - len(rows)} duplicate prediction keys")
        return result
    if any(not isfinite(prediction.loss) for prediction in rows.values()):
        result.update(status="invalid_results", reason="Non-finite targets, predictions or absolute errors")
        return result

    daily_means = defaultdict(list)
    for seed, seed_days in sorted(by_seed.items()):
        seed_daily_means = {}
        for day, losses in seed_days.items():
            seed_daily_means[day] = _mean(losses)
            daily_means[day].append(seed_daily_means[day])
        result["per_seed"].append({
            "seed": seed,
            "mae": _mean(seed_daily_means.values()),
            "n_dates": len(seed_days),
            "n_rows": sum(map(len, seed_days.values())),
        })
    result["mae"] = _mean(_mean(daily_means[day]) for day in sorted(daily_means))
    if len(by_seed) > 1:
        result["seed_mae_sd"] = stdev(entry["mae"] for entry in result["per_seed"])
    return result


def _paired_daily_losses(baseline, candidate):
    seeds = set()
    daily = defaultdict(lambda: defaultdict(dict))
    targets = {}
    fold_by_day = {}
    for fold, inventory in sorted(baseline.items()):
        for (day, factor, seed), base in sorted(inventory.rows.items()):
            other = candidate[fold].rows[day, factor, seed]
            if not isfinite(base.loss) or not isfinite(other.loss):
                return None, "invalid_results", f"Non-finite result for {(fold, day, factor, seed)!r}"
            key = fold, day, factor
            target = base.target, base.family, base.assets
            if target != (other.target, other.family, other.assets) or target != targets.setdefault(key, target):
                return None, "unpaired", f"Target, family or asset count disagrees for {key!r}"
            if fold != fold_by_day.setdefault(day, fold):
                return None, "unpaired", f"Date {day} appears in multiple folds"
            seeds.add(seed)
            daily[fold, day][seed][factor] = base.loss, other.loss

    losses = []
    for (fold, day), by_seed in daily.items():
        if by_seed.keys() != seeds:
            return None, "unpaired", f"Incomplete seed inventory on {day} in fold {fold!r}"
        factor_inventory = next(iter(by_seed.values())).keys()
        if any(by_factor.keys() != factor_inventory for by_factor in by_seed.values()):
            return None, "unpaired", f"Factor inventories differ across seeds on {day} in fold {fold!r}"
        seed_means = [tuple(_mean(values) for values in zip(*by_factor.values())) for by_factor in by_seed.values()]
        losses.append((fold, day, tuple(_mean(values) for values in zip(*seed_means))))
    return losses, None, None


def _segments(daily_losses):
    segments = []
    for fold, day, loss in daily_losses:
        ordinal = date.fromisoformat(day).toordinal()
        if not segments or fold != previous_fold or ordinal != previous_ordinal + 1:
            segments.append([])
        segments[-1].append((fold, day, loss))
        previous_fold = fold
        previous_ordinal = ordinal
    return segments


def _interval(samples):
    tail = (1 - _CONFIDENCE) / 2
    return np.quantile(samples, [tail, 1 - tail]).tolist()


def _bootstrap(segments, block_length, replicates, seed, scale):
    rng = np.random.default_rng(seed)
    maees = np.zeros((replicates, 2))
    total_dates = sum(map(len, segments))
    for segment in segments:
        losses = np.asarray([entry[2] for entry in segment]) / scale
        n_dates = len(segment)
        if n_dates <= block_length:
            maees += losses.sum(axis=0) / total_dates
            continue
        n_blocks, remainder = divmod(n_dates, block_length)
        n_starts = n_dates - block_length + 1
        windows = np.lib.stride_tricks.sliding_window_view(losses, block_length, axis=0)
        block_sums = windows.sum(axis=-1) / total_dates
        starts = rng.integers(n_starts, size=(replicates, n_blocks))
        maees += block_sums[starts].sum(axis=1)
        if remainder:
            partial_sums = windows[:, :, :remainder].sum(axis=-1) / total_dates
            maees += partial_sums[rng.integers(n_starts, size=replicates)]
    return maees.T


def _comparison(name, scope, base_method, other_method, baseline, candidate, settings):
    result = {
        "name": name,
        "scope": scope,
        "baseline_model": base_method[0],
        "baseline_view": base_method[1],
        "candidate_model": other_method[0],
        "candidate_view": other_method[1],
        "status": "inconclusive",
        "reason": None,
        "baseline_rows": sum(inventory.n_rows for inventory in baseline.values()),
        "candidate_rows": sum(inventory.n_rows for inventory in candidate.values()),
        "baseline_only_keys": None,
        "candidate_only_keys": None,
        "n_pairs": 0,
        "n_dates": 0,
        "folds": [],
        "segments": [],
        "equivalent_blocks": 0,
        "fixed_dates": 0,
        "baseline_mae": None,
        "candidate_mae": None,
        "absolute_improvement": None,
        "relative_improvement": None,
        "absolute_ci": None,
        "ci": None,
        "undefined_relative_replicates": None,
        "supports_at_least_five_percent": False,
    }
    if not baseline or not candidate:
        missing = [label for label, inventory in (("baseline", baseline), ("candidate", candidate)) if not inventory]
        return dict(result, status="missing_method", reason=f"No predictions for {' or '.join(missing)}")
    duplicate_keys = sum(inventory.duplicates for groups in (baseline, candidate) for inventory in groups.values())
    if duplicate_keys:
        return dict(result, status="invalid_results", reason=f"{duplicate_keys} duplicate prediction keys")

    baseline_only = candidate_only = 0
    for fold in baseline.keys() | candidate.keys():
        base = baseline[fold].rows.keys() if fold in baseline else set()
        other = candidate[fold].rows.keys() if fold in candidate else set()
        baseline_only += len(base - other)
        candidate_only += len(other - base)
    result.update(baseline_only_keys=baseline_only, candidate_only_keys=candidate_only)
    if baseline_only or candidate_only:
        return dict(result, status="unpaired", reason="Prediction key inventories differ across methods")

    daily_losses, status, reason = _paired_daily_losses(baseline, candidate)
    if status:
        return dict(result, status=status, reason=reason)

    block_length = settings["block_length"]
    replicates = settings["replicates"]
    segments = _segments(daily_losses)
    base_mae, other_mae = (_mean(values) for values in zip(*(entry[2] for entry in daily_losses)))
    absolute = base_mae - other_mae
    relative = absolute / base_mae if base_mae > 0 else None
    if relative is not None and not isfinite(relative):
        relative = None
    fixed_dates = sum(len(segment) for segment in segments if len(segment) <= block_length)
    equivalents = sum(len(segment) // block_length for segment in segments)
    result.update(
        n_pairs=result["baseline_rows"],
        n_dates=len(daily_losses),
        folds=sorted(baseline),
        segments=[{
            "fold": segment[0][0],
            "start": segment[0][1],
            "end": segment[-1][1],
            "n_dates": len(segment),
        } for segment in segments],
        equivalent_blocks=equivalents,
        fixed_dates=fixed_dates,
        baseline_mae=base_mae,
        candidate_mae=other_mae,
        absolute_improvement=absolute,
        relative_improvement=relative,
    )

    if replicates >= 2 and fixed_dates < len(daily_losses):
        scale = max(1.0, max(max(losses) for _, _, losses in daily_losses))
        base_sample, other_sample = _bootstrap(segments, block_length, replicates, settings["seed"], scale)
        absolute_samples = base_sample - other_sample
        with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
            relative_samples = absolute_samples / base_sample
        undefined = int(np.count_nonzero(~np.isfinite(relative_samples)))
        result["absolute_ci"] = (np.clip(_interval(absolute_samples), -1.0, 1.0) * scale).tolist()
        result["ci"] = _interval(relative_samples) if not undefined else None
        result["undefined_relative_replicates"] = undefined

    reasons = []
    if equivalents < settings["min_blocks"]:
        reasons.append(f"{equivalents} nonoverlapping blocks, need at least {settings['min_blocks']}")
    if fixed_dates:
        reasons.append(f"{fixed_dates} dates in segments with no movable full block")
    if replicates < 2:
        reasons.append("At least two bootstrap replicates are required")
    if relative is None:
        reasons.append("Relative improvement undefined for the observed baseline MAE")
    elif result["undefined_relative_replicates"]:
        reasons.append("Relative improvement undefined in one or more bootstrap replicates")
    if reasons:
        return dict(result, reason=". ".join(reasons))

    lower, upper = result["ci"]
    # Roundoff in loss ratios should not turn equality into a strict claim.
    at_threshold = isclose(relative, _THRESHOLD, rel_tol=1e-13)
    lower_exceeds_threshold = lower > _THRESHOLD and not isclose(lower, _THRESHOLD, rel_tol=1e-13)
    if (relative >= _THRESHOLD or at_threshold) and lower > 0:
        return dict(result, status="engineering_support", supports_at_least_five_percent=lower_exceeds_threshold)
    if upper < _THRESHOLD and not isclose(upper, _THRESHOLD, rel_tol=1e-13):
        return dict(result, status="not_worth_continuing_under_budget")
    return dict(result, reason="Interval and point estimate do not meet either decision rule")


def evaluate_predictions(rows, *, comparisons, block_length: int, replicates: int, seed: int, min_blocks: int = 20) -> dict:
    """Summarize one evaluation stage with disjoint dates across temporal folds.

    The caller must retain the frozen run and factor inventories separately. A
    prediction-only report cannot identify observations omitted from all methods
    when the remaining rows provide no evidence of the missing observations.
    ISO calendar gaps and fold changes break bootstrap segments. Resampling
    preserves each segment's observed date weight and conditions on the trained
    seeds. Short segments stay fixed for diagnostics and preclude a decision at
    the configured block length.
    """
    block_length, replicates, seed, min_blocks = map(index, (block_length, replicates, seed, min_blocks))
    if block_length < 1 or min_blocks < 1 or replicates < 0 or seed < 0:
        raise ValueError("block_length and min_blocks must be positive; replicates and seed must be nonnegative")
    settings = {
        "block_length": block_length,
        "replicates": replicates,
        "seed": seed,
        "min_blocks": min_blocks,
        "confidence_level": _CONFIDENCE,
        "practical_threshold": _THRESHOLD,
        "segment_rule": "consecutive_calendar_days_within_fold",
    }

    groups = defaultdict(lambda: defaultdict(_Inventory))
    valid_dates = set()
    for row in rows:
        fold, scope, day = row["fold"], row["scope"], row["date"]
        model, view = row["model"], row["view"]
        if scope not in _SCOPES or view not in _VIEWS:
            raise ValueError(f"Invalid prediction scope or view: {scope!r}, {view!r}")
        if day not in valid_dates:
            if date.fromisoformat(day).isoformat() != day:
                raise ValueError(f"Expected YYYY-MM-DD prediction date, got {day!r}")
            valid_dates.add(day)
        inventory = groups[scope, model, view][fold]
        inventory.n_rows += 1
        key = day, row["factor"], int(row["seed"])
        target, prediction = _number(row.get("target")), _number(row.get("prediction"))
        inventory.rows[key] = _Prediction(target, abs(prediction - target), row["family"], int(row["assets"]))

    metrics = []
    family_metrics = []
    for (scope, model, view), folds in sorted(groups.items()):
        for fold, inventory in sorted(folds.items()):
            identity = dict(fold=fold, scope=scope, model=model, view=view)
            metrics.append({**identity, **_metrics(inventory.rows, inventory.n_rows)})
            if inventory.duplicates:
                continue
            families = defaultdict(dict)
            for key, prediction in inventory.rows.items():
                families[prediction.family][key] = prediction
            for family, entries in sorted(families.items()):
                family_metrics.append({**identity, "family": family, **_metrics(entries, len(entries))})

    evaluated = []
    for name, base_model, base_view, other_model, other_view in comparisons:
        for scope in _SCOPES:
            evaluated.append(_comparison(
                name, scope, (base_model, base_view), (other_model, other_view),
                groups.get((scope, base_model, base_view), {}),
                groups.get((scope, other_model, other_view), {}), settings,
            ))
    return dict(settings=settings, metrics=metrics, family_metrics=family_metrics, comparisons=evaluated)
