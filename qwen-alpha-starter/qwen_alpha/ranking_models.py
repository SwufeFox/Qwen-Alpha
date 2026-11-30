"""Causal price-panel features and training-only same-day pairwise rankers."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

import numpy as np

from .market import FEATURES, MarketData, _ranks
from .rankic_data import factor_medians


_MARKET_CHANNELS = ("r1", "r5", "r20", "vol20", "drawdown20")
_MARKET_INDICES = tuple(FEATURES.index(name) for name in _MARKET_CHANNELS)
_LAGS = (1, 5)
_SIGNAL_COLUMNS = (
    "signal_rank_std", "signal_tied_pair_share", "signal_assets",
    *(name for lag in _LAGS for name in (f"rank_change_{lag}", f"rank_change_{lag}_assets")),
    *(name for channel in _MARKET_CHANNELS
      for name in (f"rank_cov_{channel}", f"rank_cov_{channel}_assets")),
)
_REGIME_CHANNELS = ("r1", "r20", "vol20", "drawdown20")
_REGIME_COLUMNS = (
    *(name for channel in _REGIME_CHANNELS
      for name in (f"market_mean_{channel}", f"market_{channel}_assets")),
    "market_std_r1",
)


def _market_regime(market: np.ndarray, observed: np.ndarray) -> np.ndarray:
    summary = np.zeros(len(_REGIME_COLUMNS), dtype=np.float64)
    for i, channel in enumerate(_REGIME_CHANNELS):
        index = FEATURES.index(channel)
        values = market[observed[:, index], index].astype(np.float64)
        summary[2 * i + 1] = values.size
        if values.size:
            summary[2 * i] = values.mean()
            if channel == "r1":
                summary[-1] = values.std()
    return summary


def _percentile_ranks(values: np.ndarray) -> np.ndarray:
    return (_ranks(values) - 1.0) / (values.size - 1)


def contextual_features(data: MarketData) -> tuple[np.ndarray, tuple[str, ...]]:
    """Return float64 features in sample-row order using the frozen panels through t."""
    families = tuple(dict.fromkeys(candidate.family for candidate in data.candidates))
    family_starts = {family: len(_SIGNAL_COLUMNS) + i * len(_REGIME_COLUMNS)
                     for i, family in enumerate(families)}
    names = _SIGNAL_COLUMNS + tuple(f"{family}:{name}" for family in families for name in _REGIME_COLUMNS)
    samples = data.samples
    features = np.zeros((len(samples.day), len(names)), dtype=np.float64)
    regime = {day: _market_regime(data.market[day], data.observed[day])
              for day in np.unique(samples.day)}
    for row, (day, factor) in enumerate(zip(samples.day, samples.factor)):
        values = data.alpha[day, :, factor]
        observed = data.alpha_observed[day, :, factor]
        signal = values[observed]
        features[row, 2] = signal.size
        if signal.size >= 2:
            counts = np.unique(signal, return_counts=True)[1]
            features[row, 0] = signal.std(dtype=np.float64)
            features[row, 1] = (counts @ (counts - 1)) / (signal.size * (signal.size - 1))

        for offset, lag in enumerate(_LAGS, start=0):
            if day < lag:
                continue
            shared = observed & data.alpha_observed[day - lag, :, factor]
            count = np.count_nonzero(shared)
            col = 3 + 2 * offset
            features[row, col + 1] = count
            if count >= 2:
                now = _percentile_ranks(values[shared])
                before = _percentile_ranks(data.alpha[day - lag, shared, factor])
                features[row, col] = np.abs(now - before).mean()

        for offset, channel in enumerate(_MARKET_INDICES, start=len(_LAGS)):
            shared = observed & data.observed[day, :, channel]
            count = np.count_nonzero(shared)
            col = 3 + 2 * offset
            features[row, col + 1] = count
            if count >= 2:
                signal_rank = _percentile_ranks(values[shared])
                market_rank = _percentile_ranks(data.market[day, shared, channel])
                features[row, col] = (signal_rank - 0.5) @ (market_rank - 0.5) / count

        start = family_starts[data.candidates[factor].family]
        features[row, start:start + len(_REGIME_COLUMNS)] = regime[day]
    return features, names


@dataclass(frozen=True)
class _Pairs:
    rows: np.ndarray
    day_indices: list[int]
    candidate_counts: list[int]
    pair_counts: list[int]
    winner: np.ndarray
    loser: np.ndarray
    weight: np.ndarray


def _row_indices(rows: np.ndarray, size: int, name: str) -> np.ndarray:
    rows = np.asarray(rows)
    if rows.ndim != 1 or rows.dtype.kind not in "iu" or np.any((rows < 0) | (rows >= size)):
        raise ValueError(f"{name} must contain one-dimensional sample-row IDs in [0, {size})")
    return rows


def _training_pairs(samples, train_days: Sequence[np.ndarray]) -> _Pairs:
    row_groups, winners, losers = [], [], []
    day_indices, candidate_counts, pair_counts = [], [], []
    seen = set()
    triangular = {}
    start = 0
    for group in train_days:
        rows = _row_indices(group, len(samples.day), "Each training day")
        if not rows.size:
            raise ValueError("Each training day must contain at least one sample row")
        day = int(samples.day[rows[0]])
        if day in seen or np.any(samples.day[rows] != day):
            raise ValueError("Training groups must each contain rows from one distinct date")
        if np.unique(samples.factor[rows]).size != rows.size:
            raise ValueError("Training candidates must be unique within each date")
        target = samples.target[rows]
        if not np.isfinite(target).all():
            raise ValueError("Training RankIC targets must be finite")
        seen.add(day)
        row_groups.append(rows)
        day_indices.append(day)
        candidate_counts.append(rows.size)
        if rows.size not in triangular:
            triangular[rows.size] = np.triu_indices(rows.size, k=1)
        left, right = triangular[rows.size]
        difference = target[left] - target[right]
        informative = difference != 0
        left, right = left[informative], right[informative]
        left_wins = difference[informative] > 0
        winners.append(np.where(left_wins, left, right) + start)
        losers.append(np.where(left_wins, right, left) + start)
        pair_counts.append(left.size)
        start += rows.size
    if not row_groups:
        raise ValueError("Pairwise ranking requires training days")
    counts = np.asarray(pair_counts, dtype=np.int64)
    counts = counts[counts > 0]
    weights = np.repeat(1.0 / (counts * len(counts)), counts)
    return _Pairs(np.concatenate(row_groups), day_indices, candidate_counts, pair_counts,
                  np.concatenate(winners), np.concatenate(losers), weights)


def _pairwise_objective(params, factors, context, pairs: _Pairs, ridge: float):
    """Logistic loss and gradient via differences of signed winner/loser scores."""
    from scipy.special import expit

    factor_count = params.size - context.shape[1]
    scores = params[factors] + context @ params[factor_count:]
    margins = scores[pairs.winner] - scores[pairs.loser]
    loss = pairs.weight @ np.logaddexp(0.0, -margins) + 0.5 * ridge * (params @ params)
    margins = expit(-margins) * pairs.weight
    row_gradient = np.bincount(pairs.loser, weights=margins, minlength=scores.size)
    row_gradient -= np.bincount(pairs.winner, weights=margins, minlength=scores.size)
    gradient = ridge * params
    gradient[:factor_count] += np.bincount(factors, weights=row_gradient, minlength=factor_count)
    gradient[factor_count:] += context.T @ row_gradient
    return loss, gradient


def _fit_pairwise(name, factor_count, factors, context, pairs: _Pairs, ridge: float):
    from scipy.optimize import minimize

    result = minimize(
        _pairwise_objective, np.zeros(factor_count + context.shape[1]),
        args=(factors, context, pairs, ridge), method="L-BFGS-B", jac=True,
        options={"ftol": 1e-12, "gtol": 1e-8, "maxiter": 1_000},
    )
    finite = np.isfinite(result.fun) and np.isfinite(result.x).all() and np.isfinite(result.jac).all()
    if not result.success or not finite:
        reason = "nonfinite optimizer output" if not finite else "optimizer did not converge"
        raise RuntimeError(f"{name} {reason} (L-BFGS-B status {result.status}: {result.message})")
    intercepts, slopes = result.x[:factor_count], result.x[factor_count:]
    return intercepts, slopes, {
        "factor_intercepts": intercepts.tolist(),
        "feature_weights": slopes.tolist(),
        "success": bool(result.success),
        "status": int(result.status),
        "message": str(result.message),
        "iterations": int(result.nit),
        "function_evaluations": int(result.nfev),
        "objective": float(result.fun),
        "gradient_max_abs": float(np.max(np.abs(result.jac))),
    }


def _calibrate(train, train_factors, eval_context, eval_factors, factor_count):
    """Center within each training factor and scale by the pooled centered RMS."""
    center = np.full((factor_count, train.shape[1]), np.nan)
    for factor in np.unique(train_factors):
        rows = train_factors == factor
        values = train[rows]
        reference = values[0].copy()
        values -= reference
        center[factor] = reference + values.mean(axis=0)
        train[rows] -= center[factor]
    scale = np.sqrt(np.einsum("ij,ij->j", train, train) / len(train))
    constant = scale == 0
    scale[constant] = 1.0
    train /= scale
    eval_context -= center[eval_factors]
    eval_context /= scale
    if not np.isfinite(train).all() or not np.isfinite(eval_context).all() or not np.isfinite(scale).all():
        raise ValueError("Contextual feature calibration produced nonfinite values")
    return center, scale, constant


def fit_rankers(
    data: MarketData, train_days: Sequence[np.ndarray], eval_rows: np.ndarray,
    features: np.ndarray, feature_names: Sequence[str], *, ridge: float = 0.005,
) -> tuple[dict[str, np.ndarray], dict]:
    """Fit on matched, mature train days and return scores aligned to eval_rows."""
    if not np.isfinite(ridge) or ridge <= 0:
        raise ValueError("Pairwise ranking ridge must be finite and positive")
    samples = data.samples
    features = np.asarray(features, dtype=np.float64)
    if features.shape != (len(samples.day), len(feature_names)):
        raise ValueError("Contextual features must align with all sample rows and feature names")
    eval_rows = _row_indices(eval_rows, len(samples.day), "Evaluation rows")
    pairs = _training_pairs(samples, train_days)
    train_factors, eval_factors = samples.factor[pairs.rows], samples.factor[eval_rows]
    factor_names = [candidate.name for candidate in data.candidates]
    factor_count = len(factor_names)
    train_counts = np.bincount(train_factors, minlength=factor_count)
    missing = np.unique(eval_factors[train_counts[eval_factors] == 0])
    if missing.size:
        names = ", ".join(factor_names[index] for index in missing)
        raise ValueError(f"Evaluation candidates lack training history: {names}")
    if not pairs.weight.size:
        raise ValueError("Pairwise ranking requires at least one training date with unequal targets")

    medians = factor_medians(samples.target[pairs.rows], train_factors, factor_count)
    train, evaluate = features[pairs.rows], features[eval_rows]
    if not np.isfinite(train).all() or not np.isfinite(evaluate).all():
        raise ValueError("Training and evaluation contextual features must be finite")
    center, scale, constant = _calibrate(train, train_factors, evaluate, eval_factors, factor_count)
    static, _, static_fit = _fit_pairwise("static_pairwise", factor_count, train_factors, train[:, :0], pairs, ridge)
    joint, slopes, context_fit = _fit_pairwise("context_pairwise", factor_count, train_factors, train, pairs, ridge)
    intercept_only = joint[eval_factors]
    context_score = intercept_only + evaluate @ slopes
    if not np.isfinite(context_score).all():
        raise ValueError("Contextual ranking scores must be finite")
    scores = {
        "factor_train_median": medians[eval_factors].astype(np.float64),
        "static_pairwise": static[eval_factors],
        "context_pairwise": context_score,
        "context_intercept": intercept_only,
    }
    details = {
        "factor_names": factor_names,
        "factor_train_medians": [float(median) if count else None for median, count in zip(medians, train_counts)],
        "factor_train_counts": train_counts.tolist(),
        "feature_names": list(feature_names),
        "feature_center_by_factor": [row.tolist() if count else None for row, count in zip(center, train_counts)],
        "feature_scale": scale.tolist(),
        "constant_training_features": [name for name, is_constant in zip(feature_names, constant) if is_constant],
        "ridge": float(ridge),
        "train_days": len(pairs.day_indices),
        "pair_days": sum(count > 0 for count in pairs.pair_counts),
        "train_pairs": int(pairs.weight.size),
        "pair_counts_by_date": [
            {"date": str(data.dates[day]), "candidates": total, "pairs": count,
             "tied_pairs": total * (total - 1) // 2 - count}
            for day, total, count in zip(pairs.day_indices, pairs.candidate_counts, pairs.pair_counts)
        ],
        "fits": {"static_pairwise": static_fit, "context_pairwise": context_fit},
    }
    return scores, details
