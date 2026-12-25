"""Mutable micro-optimization target for Gear 2 autoresearch trajectory harvesting.

Pure Python (zero third-party dependencies) so it runs identically on Colab CPU,
Colab L4/A100, and offline CI tests in <0.1s per iteration.

Objective: minimize validation MSE on a deterministic synthetic regression task
evaluated by eval_immutable/check_solver.py (read-only).
"""

from __future__ import annotations

import math
from typing import Sequence

# Tunable starter hyperparameters (deliberately suboptimal baseline)
LEARNING_RATE = 0.02
L2_REG = 0.0
N_EPOCHS = 25
MOMENTUM = 0.0
NORMALIZE_FEATURES = False


def _dot(a: Sequence[float], b: Sequence[float]) -> float:
    return sum(x * y for x, y in zip(a, b))


def _featurize(row: Sequence[float]) -> list[float]:
    """Expand raw 3D input vector into polynomial features + bias."""
    x0, x1, x2 = float(row[0]), float(row[1]), float(row[2])
    return [1.0, x0, x1, x2, x0 * x0, x1 * x1, x0 * x1]


class MicroRegressor:
    """Simple linear-in-features gradient-descent regressor."""

    def __init__(self) -> None:
        self.weights: list[float] = []
        self.means: list[float] = []
        self.stds: list[float] = []

    def _fit_scaler(self, feats: list[list[float]]) -> None:
        dim = len(feats[0])
        n = len(feats)
        self.means = [0.0] * dim
        self.stds = [1.0] * dim
        if not NORMALIZE_FEATURES:
            return
        for j in range(1, dim):
            mean = sum(row[j] for row in feats) / n
            var = sum((row[j] - mean) ** 2 for row in feats) / n
            std = math.sqrt(var) if var > 1e-12 else 1.0
            self.means[j] = mean
            self.stds[j] = std

    def _transform(self, feats: list[list[float]]) -> list[list[float]]:
        if not NORMALIZE_FEATURES:
            return feats
        out: list[list[float]] = []
        for row in feats:
            scaled = [row[0]] + [
                (row[j] - self.means[j]) / self.stds[j] for j in range(1, len(row))
            ]
            out.append(scaled)
        return out

    def fit(self, x_train: list[list[float]], y_train: list[float]) -> "MicroRegressor":
        raw_feats = [_featurize(r) for r in x_train]
        self._fit_scaler(raw_feats)
        feats = self._transform(raw_feats)
        n = len(feats)
        dim = len(feats[0])
        self.weights = [0.0] * dim
        vel = [0.0] * dim

        for _ in range(N_EPOCHS):
            grads = [0.0] * dim
            for row, target in zip(feats, y_train):
                pred = _dot(self.weights, row)
                err = pred - target
                for j in range(dim):
                    grads[j] += (2.0 / n) * err * row[j]

            for j in range(dim):
                reg = L2_REG * self.weights[j] if j > 0 else 0.0
                g = grads[j] + reg
                if not math.isfinite(g) or abs(g) > 1e9:
                    raise FloatingPointError(f"Divergent gradient at dim={j}: {g}")
                vel[j] = MOMENTUM * vel[j] + g
                self.weights[j] -= LEARNING_RATE * vel[j]
        return self

    def predict(self, x_rows: list[list[float]]) -> list[float]:
        feats = self._transform([_featurize(r) for r in x_rows])
        preds = [_dot(self.weights, row) for row in feats]
        if any(not math.isfinite(p) for p in preds):
            raise FloatingPointError("Non-finite prediction generated")
        return preds


def train_and_predict(
    x_train: list[list[float]],
    y_train: list[float],
    x_eval: list[list[float]],
) -> list[float]:
    """Entry point invoked by eval_immutable/check_solver.py."""
    model = MicroRegressor().fit(x_train, y_train)
    return model.predict(x_eval)


if __name__ == "__main__":
    # Quick self-smoke check (never trusted by orchestrator for scoring)
    sample_x = [[0.5, -0.5, 1.0], [1.0, 0.2, -0.3], [-0.4, 0.8, 0.1]]
    sample_y = [1.2, 2.3, 0.4]
    preds = train_and_predict(sample_x, sample_y, sample_x)
    print(f"smoke_ok preds={[round(p, 4) for p in preds]}")
