"""The operator set: ~18 pure functions over (date x security) panels.

Every operator is `(*DataFrame | scalar) -> DataFrame`, vectorised across the
whole panel -- no Python loop over tickers or dates. Cross-sectional operators
reduce/normalise across columns (axis=1, i.e. within a day); time-series
operators roll along the index (axis=0, i.e. within a security's own history).
Mixing the two axes up is the classic way to leak the cross-section into what
should be a per-security calculation, so the split below is deliberate and
tested.

Nothing here does neutralisation, truncation, decay or delay -- those are
backtest CONFIG axes (Phase 2), applied to the signal this grammar produces,
not part of the grammar itself.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

Panel = pd.DataFrame


# ---------------------------------------------------------------- cross-sectional
def rank(x: Panel) -> Panel:
    """Percentile rank within each day, in [0, 1]. NaN stays NaN."""
    return x.rank(axis=1, pct=True)


def zscore(x: Panel) -> Panel:
    """Cross-sectional z-score within each day."""
    mu = x.mean(axis=1)
    sd = x.std(axis=1).replace(0, np.nan)
    return x.sub(mu, axis=0).div(sd, axis=0)


def scale(x: Panel, booksize: float = 1.0) -> Panel:
    """Rescale each day so the gross book (sum of |position|) equals `booksize`."""
    gross = x.abs().sum(axis=1).replace(0, np.nan)
    return x.div(gross, axis=0) * booksize


def winsorize(x: Panel, mad: float = 4.0) -> Panel:
    """Clip each day at +-`mad` median-absolute-deviations from the median."""
    med = x.median(axis=1)
    dev = x.sub(med, axis=0).abs().median(axis=1).replace(0, np.nan)
    lo = med - mad * dev
    hi = med + mad * dev
    return x.clip(lower=lo, upper=hi, axis=0)


# ---------------------------------------------------------------- time-series
def ts_mean(x: Panel, w: int) -> Panel:
    return x.rolling(w, min_periods=w).mean()


def ts_std(x: Panel, w: int) -> Panel:
    return x.rolling(w, min_periods=w).std()


def ts_sum(x: Panel, w: int) -> Panel:
    return x.rolling(w, min_periods=w).sum()


def ts_min(x: Panel, w: int) -> Panel:
    return x.rolling(w, min_periods=w).min()


def ts_max(x: Panel, w: int) -> Panel:
    return x.rolling(w, min_periods=w).max()


def ts_delta(x: Panel, w: int) -> Panel:
    return x - x.shift(w)


def ts_delay(x: Panel, w: int) -> Panel:
    return x.shift(w)


def ts_rank(x: Panel, w: int) -> Panel:
    """Percentile rank of the window's LAST value within its own trailing window."""
    return x.rolling(w, min_periods=w).rank(pct=True)


def ts_zscore(x: Panel, w: int) -> Panel:
    mu = ts_mean(x, w)
    sd = ts_std(x, w).replace(0, np.nan)
    return (x - mu) / sd


def ts_corr(x: Panel, y: Panel, w: int) -> Panel:
    """Rolling Pearson correlation between two panels, per security."""
    return x.rolling(w, min_periods=w).corr(y)


# ---------------------------------------------------------------- arithmetic
def add(x, y):
    return x + y


def sub(x, y):
    return x - y


def mul(x, y):
    return x * y


def div(x, y):
    if isinstance(y, pd.DataFrame):
        y = y.replace(0, np.nan)
    return x / y


def neg(x: Panel) -> Panel:
    return -x


def abs_(x: Panel) -> Panel:
    return x.abs()


# ---------------------------------------------------------------- conditional
def trade_when(cond: Panel, x: Panel) -> Panel:
    """Take position `x` where `cond > 0`, else flat. NaN in cond means flat."""
    return x.where(cond > 0, 0.0)


REGISTRY = {
    "rank": rank, "zscore": zscore, "scale": scale, "winsorize": winsorize,
    "ts_mean": ts_mean, "ts_std": ts_std, "ts_sum": ts_sum,
    "ts_min": ts_min, "ts_max": ts_max, "ts_delta": ts_delta,
    "ts_delay": ts_delay, "ts_rank": ts_rank, "ts_zscore": ts_zscore,
    "ts_corr": ts_corr,
    "add": add, "sub": sub, "mul": mul, "div": div, "neg": neg, "abs": abs_,
    "trade_when": trade_when,
}
