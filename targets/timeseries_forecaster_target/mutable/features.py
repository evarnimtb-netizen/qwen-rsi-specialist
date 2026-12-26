"""Causal feature engineering for multi-horizon time-series load forecasting.

Part of Target #3 (`targets/timeseries_forecaster_target/`) — a realistic
multi-file Python repository (>500 total lines across features.py, forecaster.py,
and pipeline.py) using pure stdlib Python so it executes in <0.25s on Colab L4
and offline CI.

All feature extractors MUST be strictly causal: when constructing features for
target index `t`, only observations from `series[:t]` may ever be inspected.
"""

from __future__ import annotations

import math
from typing import Sequence

# Tunable starter feature switches (deliberately conservative baseline)
USE_SEASONAL_LAGS: bool = False
USE_EWMA_TREND: bool = False
USE_CALENDAR_HARMONICS: bool = False
USE_ROBUST_CLIPPING: bool = False

SEASONAL_PERIOD_PRIMARY: int = 7
SEASONAL_PERIOD_SECONDARY: int = 14
EWMA_FAST_ALPHA: float = 0.35
EWMA_SLOW_ALPHA: float = 0.12
ROBUST_MAD_MULTIPLIER: float = 4.5
MIN_HISTORY_LEN: int = 14


def _safe_mean(values: Sequence[float]) -> float:
    """Compute arithmetic mean with empty-sequence guard."""
    if not values:
        return 0.0
    return sum(values) / float(len(values))


def _safe_std(values: Sequence[float], mean_val: float | None = None) -> float:
    """Compute population standard deviation with small floor."""
    n = len(values)
    if n <= 1:
        return 0.0
    mu = _safe_mean(values) if mean_val is None else mean_val
    var = sum((x - mu) ** 2 for x in values) / float(n)
    return math.sqrt(max(0.0, var))


def _safe_median(values: Sequence[float]) -> float:
    """Compute exact median of a non-empty sequence."""
    if not values:
        return 0.0
    ordered = sorted(values)
    mid = len(ordered) // 2
    if len(ordered) % 2 == 1:
        return float(ordered[mid])
    return 0.5 * (float(ordered[mid - 1]) + float(ordered[mid]))


def clip_outliers_causal(history: Sequence[float]) -> list[float]:
    """Optionally winsorize extreme historical spikes using strictly past MAD bounds.

    When `USE_ROBUST_CLIPPING` is False, returns a clean float copy unchanged.
    Never inspects any observation at or after `len(history)`.
    """
    clean = [float(v) for v in history]
    if not USE_ROBUST_CLIPPING or len(clean) < 8:
        return clean

    out: list[float] = []
    for idx, val in enumerate(clean):
        if idx < 7:
            out.append(val)
            continue
        window = clean[max(0, idx - 21) : idx]
        med = _safe_median(window)
        abs_devs = [abs(x - med) for x in window]
        mad = _safe_median(abs_devs)
        scale = max(1e-3, 1.4826 * mad)
        lo = med - ROBUST_MAD_MULTIPLIER * scale
        hi = med + ROBUST_MAD_MULTIPLIER * scale
        out.append(min(hi, max(lo, val)))
    return out


def compute_rolling_stats(history: Sequence[float]) -> list[float]:
    """Compute strictly causal short-horizon lag and rolling window features.

    Given `history = series[:t]` (length >= 1), returns:
      - lag_1, lag_2, lag_3
      - short_diff_1 (lag_1 - lag_2)
      - rolling_mean_3, rolling_mean_7, rolling_std_7
    """
    n = len(history)
    if n == 0:
        return [0.0] * 7

    lag1 = float(history[-1])
    lag2 = float(history[-2]) if n >= 2 else lag1
    lag3 = float(history[-3]) if n >= 3 else lag2
    diff1 = lag1 - lag2

    win3 = history[-3:] if n >= 3 else history
    win7 = history[-7:] if n >= 7 else history
    mean3 = _safe_mean(win3)
    mean7 = _safe_mean(win7)
    std7 = _safe_std(win7, mean7)

    return [lag1, lag2, lag3, diff1, mean3, mean7, std7]


def compute_seasonal_lags(history: Sequence[float]) -> list[float]:
    """Compute strictly causal seasonal lag features at primary & secondary periods.

    Returns 4 features:
      - lag_primary (t - 7)
      - lag_secondary (t - 14)
      - seasonal_avg (0.65 * lag_7 + 0.35 * lag_14)
      - seasonal_momentum (lag_1 - lag_8)
    """
    n = len(history)
    if n == 0:
        return [0.0, 0.0, 0.0, 0.0]

    lag1 = float(history[-1])
    p1 = max(1, int(SEASONAL_PERIOD_PRIMARY))
    p2 = max(p1 + 1, int(SEASONAL_PERIOD_SECONDARY))

    lag_p1 = float(history[-p1]) if n >= p1 else lag1
    lag_p2 = float(history[-p2]) if n >= p2 else lag_p1
    lag_p1_plus_1 = float(history[-(p1 + 1)]) if n >= (p1 + 1) else lag_p1
    seasonal_avg = 0.65 * lag_p1 + 0.35 * lag_p2
    seasonal_momentum = lag1 - lag_p1_plus_1

    return [lag_p1, lag_p2, seasonal_avg, seasonal_momentum]


def compute_ewma_features(history: Sequence[float]) -> list[float]:
    """Compute strictly causal fast/slow EWMA levels and local trend velocity."""
    n = len(history)
    if n == 0:
        return [0.0, 0.0, 0.0, 0.0]

    a_fast = min(0.95, max(0.02, float(EWMA_FAST_ALPHA)))
    a_slow = min(0.90, max(0.01, float(EWMA_SLOW_ALPHA)))

    ewma_fast = float(history[0])
    ewma_slow = float(history[0])
    prev_fast = ewma_fast
    for val in history[1:]:
        v = float(val)
        prev_fast = ewma_fast
        ewma_fast = a_fast * v + (1.0 - a_fast) * ewma_fast
        ewma_slow = a_slow * v + (1.0 - a_slow) * ewma_slow

    trend_gap = ewma_fast - ewma_slow
    fast_slope = ewma_fast - prev_fast
    return [ewma_fast, ewma_slow, trend_gap, fast_slope]


def compute_calendar_harmonics(step_idx: int) -> list[float]:
    """Compute deterministic Fourier seasonal basis + normalized time trend for step `t`."""
    t = float(step_idx)
    p1 = float(max(2, SEASONAL_PERIOD_PRIMARY))
    p2 = float(max(3, SEASONAL_PERIOD_SECONDARY))
    w1 = 2.0 * math.pi * t / p1
    w2 = 2.0 * math.pi * t / p2
    return [
        math.sin(w1),
        math.cos(w1),
        math.sin(2.0 * w1),
        math.cos(2.0 * w1),
        math.sin(w2),
        math.cos(w2),
        t / 100.0,
    ]


def build_feature_row(history: Sequence[float], step_idx: int) -> list[float]:
    """Build a single strictly causal feature vector predicting `series[step_idx]`.

    Only uses `history` (which represents observations strictly before `step_idx`)
    and the deterministic calendar index `step_idx`.
    """
    cleaned = clip_outliers_causal(history)
    row: list[float] = [1.0]  # explicit intercept bias term
    row.extend(compute_rolling_stats(cleaned))

    if USE_SEASONAL_LAGS:
        row.extend(compute_seasonal_lags(cleaned))
    if USE_EWMA_TREND:
        row.extend(compute_ewma_features(cleaned))
    if USE_CALENDAR_HARMONICS:
        row.extend(compute_calendar_harmonics(step_idx))

    return row


def build_design_matrix(
    series: Sequence[float],
    min_history: int = MIN_HISTORY_LEN,
) -> tuple[list[list[float]], list[float]]:
    """Convert a historical training slice into strictly causal `(X, y)` supervised pairs.

    For each target index `t` from `min_history` to `len(series) - 1`, builds
    features strictly from `series[:t]` to predict `series[t]`.
    """
    n = len(series)
    start = max(2, int(min_history))
    if n <= start:
        return [], []

    x_rows: list[list[float]] = []
    y_vals: list[float] = []
    for t in range(start, n):
        hist = series[:t]
        x_rows.append(build_feature_row(hist, t))
        y_vals.append(float(series[t]))
    return x_rows, y_vals
