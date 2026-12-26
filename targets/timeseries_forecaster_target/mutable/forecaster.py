"""Pure-Python time-series forecasting models (persistence, seasonal EWMA, ridge, ensemble).

Part of Target #3 (`targets/timeseries_forecaster_target/`).
All models implement a uniform `fit(history, x_rows, y_vals)` / `predict(history, x_row)`
interface using strictly causal historical training data.
"""

from __future__ import annotations

import math
from typing import Sequence

# Tunable starter model hyperparameters (deliberately naive persistence baseline)
MODEL_MODE: str = "persistence"  # "persistence" | "seasonal_ewma" | "ridge" | "ensemble"
RIDGE_LAMBDA: float = 10.0
EWMA_ALPHA: float = 0.25
SEASONAL_PERIOD: int = 7
SEASONAL_BLEND: float = 0.0
ENSEMBLE_RIDGE_WEIGHT: float = 0.70
USE_FEATURE_SCALING: bool = False
RECENCY_DECAY: float = 1.0  # 1.0 = uniform weights; <1.0 emphasizes recent steps


def _solve_linear_system(matrix: list[list[float]], rhs: list[float]) -> list[float]:
    """Solve `A w = b` via Gaussian elimination with partial pivoting (pure Python)."""
    n = len(rhs)
    if n == 0:
        return []
    aug = [list(matrix[i]) + [float(rhs[i])] for i in range(n)]

    for col in range(n):
        pivot_row = col
        best_abs = abs(aug[col][col])
        for row in range(col + 1, n):
            cand = abs(aug[row][col])
            if cand > best_abs:
                best_abs = cand
                pivot_row = row

        if best_abs < 1e-12:
            aug[col][col] += 1e-6
        elif pivot_row != col:
            aug[col], aug[pivot_row] = aug[pivot_row], aug[col]

        pivot_val = aug[col][col]
        if not math.isfinite(pivot_val) or abs(pivot_val) < 1e-12:
            return [0.0] * n

        inv_p = 1.0 / pivot_val
        for j in range(col, n + 1):
            aug[col][j] *= inv_p

        for row in range(n):
            if row == col:
                continue
            factor = aug[row][col]
            if factor == 0.0:
                continue
            for j in range(col, n + 1):
                aug[row][j] -= factor * aug[col][j]

    sol = [aug[i][n] for i in range(n)]
    if any(not math.isfinite(v) for v in sol):
        return [0.0] * n
    return sol


class PersistenceForecaster:
    """Naive lag-1 persistence baseline (predicts the last observed value)."""

    def __init__(self, seasonal_period: int = SEASONAL_PERIOD, seasonal_blend: float = SEASONAL_BLEND) -> None:
        self.seasonal_period = max(1, int(seasonal_period))
        self.seasonal_blend = min(1.0, max(0.0, float(seasonal_blend)))
        self._fallback_mean: float = 0.0

    def fit(
        self,
        history: Sequence[float],
        x_rows: Sequence[Sequence[float]] | None = None,
        y_vals: Sequence[float] | None = None,
    ) -> "PersistenceForecaster":
        if history:
            self._fallback_mean = sum(history) / float(len(history))
        return self

    def predict(self, history: Sequence[float], x_row: Sequence[float] | None = None) -> float:
        if not history:
            return self._fallback_mean
        lag1 = float(history[-1])
        if self.seasonal_blend > 0.0 and len(history) >= self.seasonal_period:
            lag_s = float(history[-self.seasonal_period])
            return (1.0 - self.seasonal_blend) * lag1 + self.seasonal_blend * lag_s
        return lag1


class SeasonalEWMAForecaster:
    """Additive seasonal profile + EWMA residual level forecaster (strictly causal)."""

    def __init__(
        self,
        seasonal_period: int = SEASONAL_PERIOD,
        alpha: float = EWMA_ALPHA,
    ) -> None:
        self.seasonal_period = max(2, int(seasonal_period))
        self.alpha = min(0.95, max(0.02, float(alpha)))
        self.seasonal_offsets: list[float] = [0.0] * self.seasonal_period
        self.level: float = 0.0
        self.trend: float = 0.0

    def fit(
        self,
        history: Sequence[float],
        x_rows: Sequence[Sequence[float]] | None = None,
        y_vals: Sequence[float] | None = None,
    ) -> "SeasonalEWMAForecaster":
        n = len(history)
        if n == 0:
            return self

        p = self.seasonal_period
        vals = [float(v) for v in history]
        overall = sum(vals) / float(n)

        # Estimate per-phase seasonal offsets using detrended past observations
        slope = 0.0
        if n >= 2 * p:
            first_mean = sum(vals[:p]) / float(p)
            last_mean = sum(vals[-p:]) / float(p)
            slope = (last_mean - first_mean) / float(max(1, n - p))
        self.trend = slope

        phase_sums = [0.0] * p
        phase_counts = [0] * p
        mid_idx = 0.5 * float(n - 1)
        for idx, v in enumerate(vals):
            detrended = v - (overall + slope * (float(idx) - mid_idx))
            phase = idx % p
            phase_sums[phase] += detrended
            phase_counts[phase] += 1

        offsets = [
            (phase_sums[k] / float(phase_counts[k])) if phase_counts[k] > 0 else 0.0
            for k in range(p)
        ]
        off_mean = sum(offsets) / float(p)
        self.seasonal_offsets = [o - off_mean for o in offsets]

        # Track EWMA of deseasonalized level across history
        lvl = vals[0] - self.seasonal_offsets[0]
        for idx, v in enumerate(vals[1:], start=1):
            deseason = v - self.seasonal_offsets[idx % p]
            lvl = self.alpha * deseason + (1.0 - self.alpha) * (lvl + self.trend)
        self.level = lvl
        return self

    def predict(self, history: Sequence[float], x_row: Sequence[float] | None = None) -> float:
        next_idx = len(history)
        phase = next_idx % self.seasonal_period
        pred = self.level + self.trend + self.seasonal_offsets[phase]
        if not math.isfinite(pred):
            return float(history[-1]) if history else 0.0
        return float(pred)


class RidgeLinearForecaster:
    """Closed-form L2-regularized linear forecaster with optional causal standardization."""

    def __init__(
        self,
        ridge_lambda: float = RIDGE_LAMBDA,
        use_scaling: bool = USE_FEATURE_SCALING,
        recency_decay: float = RECENCY_DECAY,
    ) -> None:
        self.ridge_lambda = max(1e-6, float(ridge_lambda))
        self.use_scaling = bool(use_scaling)
        self.recency_decay = min(1.0, max(0.80, float(recency_decay)))
        self.weights: list[float] = []
        self.feat_means: list[float] = []
        self.feat_stds: list[float] = []
        self._fallback: float = 0.0

    def _transform_row(self, row: Sequence[float]) -> list[float]:
        if not self.use_scaling or not self.feat_means:
            return [float(v) for v in row]
        out = [float(row[0])]  # keep intercept column unscaled
        for j in range(1, len(row)):
            out.append((float(row[j]) - self.feat_means[j]) / self.feat_stds[j])
        return out

    def fit(
        self,
        history: Sequence[float],
        x_rows: Sequence[Sequence[float]] | None = None,
        y_vals: Sequence[float] | None = None,
    ) -> "RidgeLinearForecaster":
        if history:
            self._fallback = float(history[-1])
        if not x_rows or not y_vals or len(x_rows) != len(y_vals):
            self.weights = []
            return self

        n = len(x_rows)
        dim = len(x_rows[0])
        if dim == 0 or n < 3:
            self.weights = []
            return self

        if self.use_scaling:
            means = [0.0] * dim
            stds = [1.0] * dim
            for j in range(1, dim):
                col_vals = [float(r[j]) for r in x_rows]
                mu = sum(col_vals) / float(n)
                var = sum((v - mu) ** 2 for v in col_vals) / float(n)
                means[j] = mu
                stds[j] = math.sqrt(var) if var > 1e-12 else 1.0
            self.feat_means = means
            self.feat_stds = stds
        else:
            self.feat_means = []
            self.feat_stds = []

        scaled_x = [self._transform_row(r) for r in x_rows]

        # Build weighted normal equations: (X^T W X + lambda * I_no_bias) w = X^T W y
        xtx = [[0.0] * dim for _ in range(dim)]
        xty = [0.0] * dim
        for i in range(n):
            age = (n - 1) - i
            sample_w = self.recency_decay ** age if self.recency_decay < 1.0 else 1.0
            row = scaled_x[i]
            yi = float(y_vals[i])
            for a in range(dim):
                wa = sample_w * row[a]
                xty[a] += wa * yi
                for b in range(a, dim):
                    xtx[a][b] += wa * row[b]

        for a in range(dim):
            for b in range(a):
                xtx[a][b] = xtx[b][a]
            if a > 0:
                xtx[a][a] += self.ridge_lambda
            else:
                xtx[a][a] += 1e-6

        self.weights = _solve_linear_system(xtx, xty)
        return self

    def predict(self, history: Sequence[float], x_row: Sequence[float] | None = None) -> float:
        if not self.weights or x_row is None or len(x_row) != len(self.weights):
            return float(history[-1]) if history else self._fallback
        scaled = self._transform_row(x_row)
        pred = sum(w * x for w, x in zip(self.weights, scaled))
        if not math.isfinite(pred):
            return float(history[-1]) if history else self._fallback
        return float(pred)


class EnsembleForecaster:
    """Convex combination of RidgeLinearForecaster and SeasonalEWMAForecaster."""

    def __init__(
        self,
        ridge_weight: float = ENSEMBLE_RIDGE_WEIGHT,
        ridge_lambda: float = RIDGE_LAMBDA,
        use_scaling: bool = USE_FEATURE_SCALING,
        recency_decay: float = RECENCY_DECAY,
        seasonal_period: int = SEASONAL_PERIOD,
        ewma_alpha: float = EWMA_ALPHA,
    ) -> None:
        self.ridge_weight = min(1.0, max(0.0, float(ridge_weight)))
        self.ridge = RidgeLinearForecaster(
            ridge_lambda=ridge_lambda,
            use_scaling=use_scaling,
            recency_decay=recency_decay,
        )
        self.seasonal = SeasonalEWMAForecaster(
            seasonal_period=seasonal_period,
            alpha=ewma_alpha,
        )

    def fit(
        self,
        history: Sequence[float],
        x_rows: Sequence[Sequence[float]] | None = None,
        y_vals: Sequence[float] | None = None,
    ) -> "EnsembleForecaster":
        self.ridge.fit(history, x_rows, y_vals)
        self.seasonal.fit(history, x_rows, y_vals)
        return self

    def predict(self, history: Sequence[float], x_row: Sequence[float] | None = None) -> float:
        p_ridge = self.ridge.predict(history, x_row)
        p_seas = self.seasonal.predict(history, x_row)
        return self.ridge_weight * p_ridge + (1.0 - self.ridge_weight) * p_seas


def create_forecaster(
    mode: str | None = None,
) -> PersistenceForecaster | SeasonalEWMAForecaster | RidgeLinearForecaster | EnsembleForecaster:
    """Instantiate the configured forecaster from module-level hyperparameters."""
    selected = (mode or MODEL_MODE).strip().lower()
    if selected == "seasonal_ewma":
        return SeasonalEWMAForecaster(
            seasonal_period=SEASONAL_PERIOD,
            alpha=EWMA_ALPHA,
        )
    if selected == "ridge":
        return RidgeLinearForecaster(
            ridge_lambda=RIDGE_LAMBDA,
            use_scaling=USE_FEATURE_SCALING,
            recency_decay=RECENCY_DECAY,
        )
    if selected == "ensemble":
        return EnsembleForecaster(
            ridge_weight=ENSEMBLE_RIDGE_WEIGHT,
            ridge_lambda=RIDGE_LAMBDA,
            use_scaling=USE_FEATURE_SCALING,
            recency_decay=RECENCY_DECAY,
            seasonal_period=SEASONAL_PERIOD,
            ewma_alpha=EWMA_ALPHA,
        )
    return PersistenceForecaster(
        seasonal_period=SEASONAL_PERIOD,
        seasonal_blend=SEASONAL_BLEND,
    )
