"""Predeclared price-only factors for the exploratory ranking study."""
from __future__ import annotations

from dataclasses import replace

import numpy as np
from numpy.lib.stride_tricks import sliding_window_view

from .market import FEATURES, Candidate, _DESCRIPTOR_FIELDS, _DIVISION_FLOOR, _candidate, _rank_channel


_WINDOW = 20
_TAIL_COUNT = 4
_DRAWDOWN_THRESHOLD = -0.05
_CATALOG_FIELDS = (
    *_DESCRIPTOR_FIELDS,
    *(f"ranking_catalog.{field}" for field in (
        "window", "short_window", "tail_count", "moment_order", "breach_threshold",
        *(f"secondary_{channel}" for channel in FEATURES),
        *(f"operation_{operation}" for operation in (
            "sum", "spread", "positive_fraction", "std", "downside_rms", "minimum",
            "lower_tail_mean", "beta", "correlation", "standardized_moment", "mean",
            "lag_difference", "breach_fraction", "lag_one_correlation",
        )),
    )),
)


def _catalog_descriptor(candidate, **fields):
    descriptor = np.zeros(len(_CATALOG_FIELDS), dtype=np.float32)
    descriptor[:len(_DESCRIPTOR_FIELDS)] = candidate.descriptor
    for name, value in fields.items():
        descriptor[_CATALOG_FIELDS.index(f"ranking_catalog.{name}")] = value
    descriptor.setflags(write=False)
    return replace(candidate, descriptor=descriptor, descriptor_fields=_CATALOG_FIELDS)


def _safe_divide(numerator, denominator, valid):
    valid = valid & np.isfinite(denominator) & (np.abs(denominator) >= _DIVISION_FLOOR)
    return np.divide(numerator, denominator, out=np.zeros_like(numerator), where=valid), valid


def _center(values):
    return values - values.mean(axis=-1, keepdims=True)


def _covariance(left_centered, right_centered):
    return np.mean(left_centered * right_centered, axis=-1)


def extend_candidates(
    market: np.ndarray, observed: np.ndarray, membership: np.ndarray,
    candidates: tuple[Candidate, ...], alpha: np.ndarray, alpha_observed: np.ndarray,
) -> tuple[tuple[Candidate, ...], np.ndarray, np.ndarray]:
    """Append signals ranked within current membership, using only frozen panel rows.

    In expressions, ``X[t-a:t]`` includes both endpoints. ``mean``, ``std``, ``var``
    and ``cov`` reduce a trailing window for one asset, using population moments.
    """
    valid = observed & np.isfinite(market)
    padding = _WINDOW - 1
    padded = np.zeros((len(market) + padding, *market.shape[1:]), dtype=np.float64)
    np.copyto(padded[padding:], market, where=valid)
    history = sliding_window_view(padded, _WINDOW, axis=0)
    observed_history = sliding_window_view(np.pad(valid, ((padding, 0), (0, 0), (0, 0))),
                                           _WINDOW, axis=0)

    def channel(name, window=_WINDOW):
        index = FEATURES.index(name)
        values = history[:, :, index, -window:]
        complete = observed_history[:, :, index, -window:].all(axis=-1)
        return values, complete

    catalogue = [_catalog_descriptor(candidate) for candidate in candidates]
    ranks = [alpha]
    masks = [alpha_observed]

    def add(name, family, expression, values, complete, numerator, *, direction=1,
            denominator=None, absolute=False, operation=None, **fields):
        base = _candidate(name, family, f"rank_cs({expression})", numerator,
                          direction=direction, denominator=denominator, absolute=absolute)
        if operation is not None:
            fields[f"operation_{operation}"] = 1
        catalogue.append(_catalog_descriptor(base, **fields))

        rank = np.zeros((*membership.shape, 1), dtype=alpha.dtype)
        mask = np.zeros(rank.shape, dtype=bool)
        use = complete & membership & np.isfinite(values)
        scores = values if direction == 1 else -values
        for day in range(len(market)):
            _rank_channel(scores[day], use[day], rank[day, :, 0], mask[day, :, 0])
        ranks.append(rank)
        masks.append(mask)

    r1, has_r1 = channel("r1", 1)
    r1_5, has_r1_5 = channel("r1", 5)
    r1_10, has_r1_10 = channel("r1", 10)
    r1_20, has_r1_20 = channel("r1")
    r5, has_r5 = channel("r5", 1)
    r20, has_r20 = channel("r20", 1)
    add("daily_reversal", "momentum", "-r1[t]", r1[..., 0], has_r1, "r1", direction=-1)
    add("momentum_10", "momentum", "sum(r1[t-9:t])", r1_10.sum(axis=-1), has_r1_10,
        "r1", window=10, operation="sum")
    add("trend_acceleration_5_20", "trend_shape", "r5[t] - r20[t]/4",
        r5[..., 0] - r20[..., 0] / 4, has_r5 & has_r20, "r5",
        secondary_r20=1, operation="spread")
    add("positive_days_20", "trend_shape", "mean(r1[t-19:t] > 0)",
        (r1_20 > 0).mean(axis=-1), has_r1_20, "r1", window=20, operation="positive_fraction")

    std5 = r1_5.std(axis=-1)
    add("low_volatility_5", "realized_volatility", "-std(r1[t-4:t])", std5, has_r1_5,
        "r1", direction=-1, window=5, operation="std")
    add("low_volatility_10", "realized_volatility", "-std(r1[t-9:t])", r1_10.std(axis=-1),
        has_r1_10, "r1", direction=-1, window=10, operation="std")
    vol20, has_vol20 = channel("vol20", 1)
    easing, has_easing = _safe_divide(std5, vol20[..., 0], has_r1_5 & has_vol20)
    add("volatility_easing_5_20", "realized_volatility", "-std(r1[t-4:t])/vol20[t]",
        easing, has_easing, "r1", denominator="vol20", direction=-1, window=5, operation="std")

    downside_rms = np.sqrt(np.mean(np.minimum(r1_20, 0)**2, axis=-1))
    add("low_downside_deviation_20", "downside_risk", "-sqrt(mean(min(r1[t-19:t], 0)^2))",
        downside_rms, has_r1_20, "r1", direction=-1, window=20, operation="downside_rms")
    add("mild_worst_day_20", "downside_risk", "min(r1[t-19:t])", r1_20.min(axis=-1),
        has_r1_20, "r1", window=20, operation="minimum")
    lower_tail = np.partition(r1_20, _TAIL_COUNT - 1, axis=-1)[..., :_TAIL_COUNT].mean(axis=-1)
    add("mild_tail_loss_20", "downside_risk", f"mean(lowest_{_TAIL_COUNT}(r1[t-19:t]))",
        lower_tail, has_r1_20, "r1", window=20, tail_count=_TAIL_COUNT, operation="lower_tail_mean")

    relative, has_relative = channel("relative_r1")
    add("low_relative_volatility_20", "market_exposure", "-std(relative_r1[t-19:t])",
        relative.std(axis=-1), has_relative, "relative_r1", direction=-1, window=20, operation="std")
    market_r1, has_market_r1 = channel("market_r1")
    centered_r1 = _center(r1_20)
    centered_market = _center(market_r1)
    r1_var = _covariance(centered_r1, centered_r1)
    market_var = _covariance(centered_market, centered_market)
    cov = _covariance(centered_r1, centered_market)
    complete = has_r1_20 & has_market_r1
    beta, has_beta = _safe_divide(cov, market_var, complete)
    add("low_market_beta_20", "market_exposure",
        "-cov(r1[t-19:t], market_r1[t-19:t])/var(market_r1[t-19:t])",
        beta, has_beta, "r1", denominator="market_r1", direction=-1, window=20, operation="beta")
    correlation, has_correlation = _safe_divide(cov, np.sqrt(r1_var * market_var), complete)
    add("low_market_correlation_20", "market_exposure",
        "-corr(r1[t-19:t], market_r1[t-19:t])",
        correlation, has_correlation, "r1", denominator="market_r1", direction=-1,
        window=20, operation="correlation")

    z, has_z = _safe_divide(centered_r1, np.sqrt(r1_var)[..., None], has_r1_20[..., None])
    add("positive_skew_20", "return_shape", "mean(zscore_pop(r1[t-19:t])^3)",
        np.mean(z**3, axis=-1), has_z[..., 0], "r1", denominator="r1", window=20,
        moment_order=3, operation="standardized_moment")
    add("low_kurtosis_20", "return_shape", "-mean(zscore_pop(r1[t-19:t])^4)",
        np.mean(z**4, axis=-1), has_z[..., 0], "r1", denominator="r1", direction=-1,
        window=20, moment_order=4, operation="standardized_moment")

    rank_r1, has_rank_r1 = channel("cross_section_rank_r1")
    add("low_rank_variability_20", "rank_stability", "-std(cross_section_rank_r1[t-19:t])",
        rank_r1.std(axis=-1), has_rank_r1, "cross_section_rank_r1", direction=-1,
        window=20, operation="std")
    add("rank_acceleration_5_20", "rank_stability",
        "mean(cross_section_rank_r1[t-4:t]) - mean(cross_section_rank_r1[t-19:t])",
        rank_r1[..., -5:].mean(axis=-1) - rank_r1.mean(axis=-1), has_rank_r1,
        "cross_section_rank_r1", window=20, short_window=5, operation="spread")
    relative5, has_relative5 = channel("relative_r1", 5)
    add("near_market_5", "market_deviation", "-mean(abs(relative_r1[t-4:t]))",
        np.abs(relative5).mean(axis=-1), has_relative5, "relative_r1", direction=-1,
        absolute=True, window=5, operation="mean")
    add("near_market_20", "market_deviation", "-mean(abs(relative_r1[t-19:t]))",
        np.abs(relative).mean(axis=-1), has_relative, "relative_r1", direction=-1,
        absolute=True, window=20, operation="mean")

    drawdown6, has_drawdown6 = channel("drawdown20", 6)
    drawdown20, has_drawdown20 = channel("drawdown20")
    add("drawdown_recovery_5", "drawdown", "last(drawdown20[t-5:t]) - first(drawdown20[t-5:t])",
        drawdown6[..., -1] - drawdown6[..., 0], has_drawdown6, "drawdown20",
        window=6, operation="lag_difference")
    add("drawdown_persistence_20", "drawdown",
        f"-mean(drawdown20[t-19:t] < {_DRAWDOWN_THRESHOLD})",
        (drawdown20 < _DRAWDOWN_THRESHOLD).mean(axis=-1), has_drawdown20, "drawdown20",
        direction=-1, window=20, breach_threshold=_DRAWDOWN_THRESHOLD, operation="breach_fraction")

    previous, current = _center(r1_20[..., :-1]), _center(r1_20[..., 1:])
    lagged, has_lagged = _safe_divide(
        _covariance(previous, current),
        np.sqrt(_covariance(previous, previous) * _covariance(current, current)),
        has_r1_20,
    )
    add("return_reversal_20", "serial_dependence", "-corr(r1[t-19:t-1], r1[t-18:t])",
        lagged, has_lagged, "r1", denominator="r1", direction=-1,
        window=20, operation="lag_one_correlation")

    return tuple(catalogue), np.concatenate(ranks, axis=-1), np.concatenate(masks, axis=-1)
