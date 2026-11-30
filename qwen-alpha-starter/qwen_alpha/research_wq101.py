"""Close-only formulas from Kakushadze, 101 Formulaic Alphas, arXiv:1601.00991v3.

Appendix A (pp. 8–16) uses daily closes and arithmetic close-to-close returns.
The study supplies a frozen USD reference close for each UTC day and asset.
Of the 101 formulas, ten use only these inputs. Alpha 48 also requires
subindustry data, and Alpha 56 requires market cap. The other excluded formulas
use one or more of open, high, low, volume, average dollar volume, and VWAP,
in some cases with industry or sector classifications as well.

Cross-sectional rank is ascending. Each exact tie receives the group's
smallest one-based rank, divided by the day's finite asset count.
Time-series rank is the ascending zero-based rank of the newest value, with
the smallest rank for ties. Argmax uses the oldest position on a tie. Standard
deviation uses the sample convention (ddof=1). Scale divides by the day's
sum of absolute finite values. A zero divisor produces NaN.

Trailing windows include their end day and require every observation in the
window. Delay takes the value at the specified lag. Conditionals require a
known condition and only require data from the branch they select. Alpha 19
needs 251 closes, and Alpha 24 needs 200 consecutive closes. Alpha 1 needs up
to 25 closes for its negative-return branches to have complete history.
"""
from __future__ import annotations

from collections.abc import Callable

import numpy as np
from numpy.lib.stride_tricks import sliding_window_view

SOURCE = "https://arxiv.org/pdf/1601.00991v3"
OPERATOR_REFERENCE = "https://docs.dolphindb.com/en/Tutorials/src/wq101alpha.dos"
FORMULA_IDS = (1, 9, 10, 19, 24, 29, 34, 46, 49, 51)


def _delay(values: np.ndarray, days: int) -> np.ndarray:
    result = np.full_like(values, np.nan)
    result[days:] = values[:-days]
    return result


def _delta(values: np.ndarray, days: int) -> np.ndarray:
    return values - _delay(values, days)


def _ratio(numerator: np.ndarray, denominator: np.ndarray) -> np.ndarray:
    result = np.full_like(numerator, np.nan)
    valid = np.isfinite(numerator) & np.isfinite(denominator) & (denominator != 0)
    with np.errstate(over="ignore"):
        np.divide(numerator, denominator, out=result, where=valid)
    result[~np.isfinite(result)] = np.nan
    return result


def _rolling(values: np.ndarray, days: int, reduce: Callable, **kwargs) -> np.ndarray:
    result = np.full_like(values, np.nan)
    if len(values) >= days:
        windows = sliding_window_view(values, days, axis=0)
        with np.errstate(over="ignore", invalid="ignore"):
            result[days - 1:] = reduce(windows, axis=-1, **kwargs)
    return result


def _rank(values: np.ndarray) -> np.ndarray:
    result = np.full_like(values, np.nan)
    for row, out in zip(values, result, strict=True):
        finite = np.isfinite(row)
        _, inverse, counts = np.unique(row[finite], return_inverse=True, return_counts=True)
        first_rank = np.cumsum(counts) - counts + 1
        out[finite] = first_rank[inverse] / inverse.size
    return result


def _argmax(windows: np.ndarray, *, axis: int) -> np.ndarray:
    available = np.isfinite(windows).all(axis=axis)
    return np.where(available, np.argmax(windows, axis=axis), np.nan)


def _last_rank(windows: np.ndarray, *, axis: int) -> np.ndarray:
    available = np.isfinite(windows).all(axis=axis)
    rank = np.count_nonzero(windows < windows[..., -1:], axis=axis)
    return np.where(available, rank, np.nan)


def _trend_reversal(delta: np.ndarray, days: int) -> np.ndarray:
    low = _rolling(delta, days, np.min)
    high = _rolling(delta, days, np.max)
    return np.where(np.isfinite(low), np.where((low > 0) | (high < 0), delta, -delta), np.nan)


def _alpha29(close: np.ndarray, returns: np.ndarray) -> np.ndarray:
    # Appendix A defines min(x, d) as a time-series minimum. The printed outer
    # min therefore spans five days, and the singleton sum and product are
    # identities. DolphinDB's WQAlpha29 corroborates this nesting. Repeated
    # cross-sectional ranks preserve the same order and tie groups.
    ranks = _rank(-_delta(close - 1, 5))
    logged = np.log(_rolling(ranks, 2, np.min))
    norm = np.sum(np.abs(logged), axis=1, keepdims=True, where=np.isfinite(logged))
    price_term = _rolling(_rank(_ratio(logged, norm)), 5, np.min)
    return price_term + _rolling(_delay(-returns, 6), 5, _last_rank)


def worldquant101_close(close: np.ndarray) -> dict[str, np.ndarray]:
    """Return the Appendix A alphas as [UTC day, asset] arrays in formula order.

    Each input cell is a finite positive reference price available at its own
    decision cutoff or NaN. An output uses only current and preceding rows.
    """
    close = np.asarray(close, dtype=np.float64)
    returns = _ratio(close, _delay(close, 1)) - 1
    change = _delta(close, 1)
    vol20 = _rolling(returns, 20, np.std, ddof=1)

    # Alpha 1's square preserves the argmax of these nonnegative inputs.
    price_or_vol = np.where(returns < 0, vol20, close)
    price_or_vol[~np.isfinite(returns)] = np.nan
    alpha1 = _rank(_rolling(price_or_vol, 5, _argmax)) - 0.5

    # Both price terms inside Alpha 19's sign are the same seven-day delta.
    alpha19 = -np.sign(_delta(close, 7)) * (1 + _rank(1 + _rolling(returns, 250, np.sum)))
    mean100 = _rolling(close, 100, np.mean)
    trend = _ratio(_delta(mean100, 100), _delay(close, 100))
    alpha24 = np.where(trend <= 0.05, _rolling(close, 100, np.min) - close, -_delta(close, 3))
    alpha24[~np.isfinite(trend)] = np.nan

    vol2 = _rolling(returns, 2, np.std, ddof=1)
    vol5 = _rolling(returns, 5, np.std, ddof=1)
    alpha34 = _rank((1 - _rank(_ratio(vol2, vol5))) + (1 - _rank(change)))

    lag10 = _delay(close, 10)
    curvature = (_delay(close, 20) - lag10) / 10 - (lag10 - close) / 10
    have_curvature = np.isfinite(curvature)
    alpha46 = np.where(curvature > 0.25, -1, np.where(curvature < 0, 1, -change))

    return {
        "wq101_001": alpha1,
        "wq101_009": _trend_reversal(change, 5),
        "wq101_010": _rank(_trend_reversal(change, 4)),
        "wq101_019": alpha19,
        "wq101_024": alpha24,
        "wq101_029": _alpha29(close, returns),
        "wq101_034": alpha34,
        "wq101_046": np.where(have_curvature, alpha46, np.nan),
        "wq101_049": np.where(have_curvature, np.where(curvature < -0.1, 1, -change), np.nan),
        "wq101_051": np.where(have_curvature, np.where(curvature < -0.05, 1, -change), np.nan),
    }
