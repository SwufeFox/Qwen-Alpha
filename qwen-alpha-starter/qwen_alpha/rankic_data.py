"""Maturity-purged forward folds and training-only market preprocessing."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .data import eligible_train_indices
from .market import FEATURES, MarketData


@dataclass(frozen=True)
class Fold:
    name: str
    train: np.ndarray
    evaluate: dict[str, np.ndarray]


def _eligible_before(data: MarketData, boundary: str, decision_hour: int, gap_days: int):
    samples = data.samples
    start = np.datetime64(boundary, "s") + np.timedelta64(decision_hour, "h")
    # Purge endpoints on or after the boundary's UTC calendar date. Only the
    # maturity check uses the decision hour at the validation boundary.
    gap_seconds = 86400 * gap_days + 3600 * decision_hour
    return eligible_train_indices(
        data.decision_time[samples.day], samples.label_end, start,
        gap=gap_seconds, label_available_time=samples.label_available,
    )


def make_folds(data: MarketData, config: dict, phase: str) -> list[Fold]:
    split = config["split"]
    hour = config["data"]["decision_hour"]
    test = split["test_start"]
    samples = data.samples
    held_families = set(split["holdout_families"])
    if missing := held_families.difference(candidate.family for candidate in data.candidates):
        raise ValueError(f"Unknown held-out factor families: {', '.join(sorted(missing))}")
    unseen = np.isin(samples.factor, [i for i, factor in enumerate(data.candidates) if factor.family in held_families])
    if phase == "validation":
        boundaries = [*split["validation_starts"], test]
    else:
        boundaries = [test, config["data"]["end"]]
    folds = []
    for start, stop in zip(boundaries, boundaries[1:]):
        train = _eligible_before(data, start, hour, split["gap_days"])
        train = train[~unseen[train]]
        evaluate = _eligible_before(data, stop, hour, 0)
        evaluate = evaluate[data.dates[samples.day[evaluate]] >= np.datetime64(start, "D")]
        if cap := split["max_train_dates"]:
            dates = np.unique(samples.day[train])[-cap:]
            train = train[np.isin(samples.day[train], dates)]
        if phase == "validation" and (cap := split["max_eval_dates"]):
            dates = np.unique(samples.day[evaluate])[:cap]
            evaluate = evaluate[np.isin(samples.day[evaluate], dates)]
        cohorts = {"seen": evaluate[~unseen[evaluate]]}
        if held_families and phase == "test":
            cohorts["unseen"] = evaluate[unseen[evaluate]]
        if not len(train) or any(not len(rows) for rows in cohorts.values()):
            counts = {scope: len(rows) for scope, rows in cohorts.items()}
            raise ValueError(f"{start}: no samples for one or more requested cohorts (train={len(train)}, eval={counts})")
        folds.append(Fold(start, train, cohorts))
    return folds


def factor_medians(values, factors, n_factors):
    medians = np.full(n_factors, np.nan, dtype=np.float32)
    for factor in np.unique(factors):
        medians[factor] = np.median(values[factors == factor])
    return medians


class FoldInputs:
    def __init__(self, data: MarketData, fold: Fold, *, features: tuple[str, ...] = FEATURES):
        self.data = data
        self.offsets = np.arange(1 - data.window, 1)
        # Count each observed market cell once even though training windows overlap
        # and each date can contribute several candidate signals.
        endpoints = np.unique(data.samples.day[fold.train])
        fit_rows = np.unique(endpoints[:, None] + self.offsets)
        observed = data.observed[fit_rows]
        values = data.market[fit_rows]
        count = np.maximum(observed.sum(axis=(0, 1)), 1)
        mean = values.sum(axis=(0, 1), dtype=np.float64) / count
        squared_error = np.where(observed, np.square(values - mean), 0.0)
        scale = np.sqrt(squared_error.sum(axis=(0, 1)) / count)
        scale = np.where(scale > 1e-8, scale, 1.0)
        if len(features) != values.shape[-1]:
            raise ValueError("Feature names do not match the market panel width")
        self.normalization = {"features": features, "mean": mean.tolist(), "std": scale.tolist()}
        self.market = np.where(data.observed, (data.market - mean) / scale, 0.0).astype(np.float32)
        self.descriptors = np.stack([factor.descriptor for factor in data.candidates]).astype(np.float32)

    def batch(self, rows, view, *, small_window=None, small_assets=None, decimals=None):
        data = self.data
        factors = data.samples.factor[rows]
        offsets = self.offsets if small_window is None else self.offsets[-small_window:]
        days = data.samples.day[rows, None] + offsets
        assets = slice(None, small_assets)
        market = self.market[days, assets, :]
        alpha = data.alpha[days, assets, factors[:, None]]
        observed = data.observed[days, assets, :]
        alpha_observed = data.alpha_observed[days, assets, factors[:, None]]
        if view == "market":
            alpha = np.zeros_like(alpha)
            alpha_observed = np.zeros_like(alpha_observed)
        elif view == "alpha":
            market = np.zeros_like(market)
            observed = np.zeros_like(observed)
        candidate = self.descriptors[factors]
        if decimals is not None:
            market = np.round(market, decimals)
            alpha = np.round(alpha, decimals)
            candidate = np.round(candidate, decimals)
        return {"market": market, "observed": observed, "alpha": alpha,
                "alpha_observed": alpha_observed, "candidate": candidate}


def date_weights(days):
    _, inverse, count = np.unique(days, return_inverse=True, return_counts=True)
    return 1.0 / count[inverse]
