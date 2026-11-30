"""Close-only features from Microsoft Qlib v0.9.7 loaders.

Rolling operators require complete trailing windows, including the extra close
needed for each window of daily comparisons or changes. Ref expressions only
require their referenced endpoints. No Qlib data processors are applied.
"""
from __future__ import annotations

import numpy as np
from numpy.lib.stride_tricks import sliding_window_view


SOURCE_REVISION = "da920b7f954f48ab1bb64117c976710de198373e"
SOURCE_URL = f"https://github.com/microsoft/qlib/blob/{SOURCE_REVISION}"
README_URL = f"{SOURCE_URL}/README.md"
LOADER_URL = f"{SOURCE_URL}/qlib/contrib/data/loader.py"
OPERATORS_URL = f"{SOURCE_URL}/qlib/data/ops.py"
REGRESSION_URL = f"{SOURCE_URL}/qlib/data/_libs/rolling.pyx"

ALPHA158_WINDOWS = (5, 10, 20, 30, 60)
ALPHA158_FORMULAS = (
    "ROC", "MA", "STD", "BETA", "RSQR", "RESI", "QTLU", "QTLD", "RANK",
    "CNTP", "CNTN", "CNTD", "SUMP", "SUMN", "SUMD",
)
ALPHA360_LAGS = tuple(range(59, -1, -1))


def qlib_close(close: np.ndarray) -> dict[str, np.ndarray]:
    """Return raw close-only loader features on a daily [day, asset] panel."""
    close = np.where(np.isfinite(close) & (close > 0), close, np.nan)
    features = {
        f"qlib158_{formula}{window}": np.full(close.shape, np.nan)
        for formula in ALPHA158_FORMULAS
        for window in ALPHA158_WINDOWS
    }
    features.update({f"qlib360_CLOSE{lag}": np.full(close.shape, np.nan) for lag in ALPHA360_LAGS})

    with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
        for lag in ALPHA360_LAGS:
            if lag < len(close):
                features[f"qlib360_CLOSE{lag}"][lag:] = close[: len(close) - lag] / close[lag:]
        for window in ALPHA158_WINDOWS:
            if window < len(close):
                features[f"qlib158_ROC{window}"][window:] = close[:-window] / close[window:]
            if window <= len(close):
                _rolling_close(close, window, features)
            if window < len(close):
                _rolling_changes(close, window, features)

    for values in features.values():
        values[~np.isfinite(values)] = np.nan
    return features


def _rolling_close(close: np.ndarray, window: int, features: dict[str, np.ndarray]) -> None:
    prices = sliding_window_view(close, window, axis=0)
    latest = prices[..., -1]
    complete = np.isfinite(prices).all(axis=-1)

    # Center around the latest price before the OLS fit to reduce cancellation.
    # The regressor is the equally spaced day index and includes an intercept.
    relative = prices - latest[..., None]
    mean_relative = relative.mean(axis=-1)
    centered = relative - mean_relative[..., None]
    time = np.arange(window) - (window - 1) / 2
    time_ss = time @ time
    price_ss = np.einsum("...i,...i->...", centered, centered)
    cross = centered @ time
    slope = cross / time_ss
    std = np.sqrt(price_ss / (window - 1))
    residual = -mean_relative - slope * time[-1]
    # Qlib masks rolling R-square when the sample Std is close to zero.
    rsquare = np.where(std > 2e-5, (cross / np.sqrt(time_ss) / np.sqrt(price_ss)) ** 2, np.nan)

    upper, lower = np.quantile(prices, (0.8, 0.2), axis=-1)
    below = (prices < latest[..., None]).sum(axis=-1)
    equal = (prices == latest[..., None]).sum(axis=-1)
    # Qlib uses pandas' one-based average rank for ties, divided by window size.
    rank = (below + (equal + 1) / 2) / window
    for formula, values in (
        ("MA", prices.mean(axis=-1) / latest),
        ("STD", std / latest),
        ("BETA", slope / latest),
        ("RSQR", rsquare),
        ("RESI", residual / latest),
        ("QTLU", upper / latest),
        ("QTLD", lower / latest),
        ("RANK", rank),
    ):
        features[f"qlib158_{formula}{window}"][window - 1 :] = np.where(complete, values, np.nan)


def _rolling_changes(close: np.ndarray, window: int, features: dict[str, np.ndarray]) -> None:
    moves = sliding_window_view(np.diff(close, axis=0), window, axis=0)
    complete = np.isfinite(moves).all(axis=-1)
    up = (moves > 0).mean(axis=-1)
    down = (moves < 0).mean(axis=-1)
    gains = np.maximum(moves, 0).sum(axis=-1)
    losses = np.maximum(-moves, 0).sum(axis=-1)
    # The loader's RSI-like features use raw close changes and no 100x scaling.
    total = np.abs(moves).sum(axis=-1) + 1e-12
    for formula, values in (
        ("CNTP", up),
        ("CNTN", down),
        ("CNTD", up - down),
        ("SUMP", gains / total),
        ("SUMN", losses / total),
        ("SUMD", (gains - losses) / total),
    ):
        features[f"qlib158_{formula}{window}"][window:] = np.where(complete, values, np.nan)
