"""End-to-end strictly causal rolling-origin forecasting pipeline (Target #3 entrypoint).

Connects `mutable/features.py` and `mutable/forecaster.py` into a walk-forward
evaluation pipeline scored out-of-process by `eval_immutable/check_forecaster.py`
(`val_mae`, direction="minimize").
"""

from __future__ import annotations

import math
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Sequence

_THIS_DIR = Path(__file__).resolve().parent
if str(_THIS_DIR) not in sys.path:
    sys.path.insert(0, str(_THIS_DIR))

import features as feat_mod  # noqa: E402
import forecaster as model_mod  # noqa: E402

# Pipeline-level tunable controls
TRAINING_WINDOW_MAX: int = 120
REFIT_EVERY_STEPS: int = 1
RESIDUAL_CLIP_BOUND: float = 500.0
MIN_TRAIN_SAMPLES: int = 20


@dataclass(frozen=True)
class ForecastConfig:
    """Immutable snapshot of pipeline execution settings."""

    training_window_max: int = TRAINING_WINDOW_MAX
    refit_every_steps: int = REFIT_EVERY_STEPS
    residual_clip_bound: float = RESIDUAL_CLIP_BOUND
    min_train_samples: int = MIN_TRAIN_SAMPLES


def load_default_config() -> ForecastConfig:
    """Return active pipeline configuration from module-level parameters."""
    return ForecastConfig(
        training_window_max=max(24, int(TRAINING_WINDOW_MAX)),
        refit_every_steps=max(1, int(REFIT_EVERY_STEPS)),
        residual_clip_bound=max(10.0, float(RESIDUAL_CLIP_BOUND)),
        min_train_samples=max(14, int(MIN_TRAIN_SAMPLES)),
    )


def validate_causal_input(series: Sequence[float], start_idx: int) -> list[float]:
    """Validate input time-series integrity and rolling start index."""
    if not series:
        raise ValueError("Input time series must be non-empty.")
    clean: list[float] = []
    for idx, val in enumerate(series):
        fval = float(val)
        if not math.isfinite(fval):
            raise ValueError(f"Non-finite observation at index {idx}: {val!r}")
        clean.append(fval)
    if start_idx < 14 or start_idx >= len(clean):
        raise ValueError(
            f"start_idx={start_idx} out of valid range [14, {len(clean) - 1}]"
        )
    return clean


def _slice_training_window(history: Sequence[float], max_window: int) -> list[float]:
    """Return trailing causal history slice bounded by `max_window`."""
    if len(history) <= max_window:
        return list(history)
    return list(history[-max_window:])


def fit_and_forecast_one_step(
    history: Sequence[float],
    step_idx: int | None = None,
    config: ForecastConfig | None = None,
) -> float:
    """Fit configured forecaster strictly on `history` and predict the next step.

    Guarantees causality by accepting only observations prior to `step_idx`.
    """
    cfg = config or load_default_config()
    if len(history) < 2:
        return float(history[-1]) if history else 0.0

    target_step = len(history) if step_idx is None else int(step_idx)
    window = _slice_training_window(history, cfg.training_window_max)
    x_rows, y_vals = feat_mod.build_design_matrix(window, min_history=feat_mod.MIN_HISTORY_LEN)
    model = model_mod.create_forecaster()
    model.fit(window, x_rows, y_vals)

    x_next = feat_mod.build_feature_row(window, target_step)
    pred = float(model.predict(window, x_next))
    if not math.isfinite(pred):
        pred = float(window[-1])

    # Guard against wild numerical blowups relative to trailing level
    anchor = float(window[-1])
    pred = max(anchor - cfg.residual_clip_bound, min(anchor + cfg.residual_clip_bound, pred))
    return pred


def rolling_origin_forecast(
    series: Sequence[float],
    start_idx: int = 40,
    config: ForecastConfig | None = None,
) -> list[float]:
    """Generate strictly causal walk-forward 1-step forecasts for `t = start_idx .. len(series)-1`."""
    cfg = config or load_default_config()
    clean = validate_causal_input(series, start_idx)
    preds: list[float] = []

    cached_model = None
    steps_since_fit = cfg.refit_every_steps

    for t in range(start_idx, len(clean)):
        # Strictly causal prefix: ONLY observations 0 .. t-1
        history = clean[:t]
        window = _slice_training_window(history, cfg.training_window_max)

        if cached_model is None or steps_since_fit >= cfg.refit_every_steps:
            x_rows, y_vals = feat_mod.build_design_matrix(
                window, min_history=feat_mod.MIN_HISTORY_LEN
            )
            cached_model = model_mod.create_forecaster()
            cached_model.fit(window, x_rows, y_vals)
            steps_since_fit = 0

        x_next = feat_mod.build_feature_row(window, t)
        pred = float(cached_model.predict(window, x_next))
        if not math.isfinite(pred):
            pred = float(window[-1])

        anchor = float(window[-1])
        pred = max(anchor - cfg.residual_clip_bound, min(anchor + cfg.residual_clip_bound, pred))
        preds.append(pred)
        steps_since_fit += 1

    return preds


def evaluate_predictions(y_true: Sequence[float], y_pred: Sequence[float]) -> dict[str, float]:
    """Compute standard regression forecasting metrics (MAE, RMSE, max_abs_err)."""
    if len(y_true) != len(y_pred) or not y_true:
        raise ValueError("y_true and y_pred must have equal non-zero length.")
    abs_errs: list[float] = []
    sq_errs: list[float] = []
    for yt, yp in zip(y_true, y_pred):
        if not math.isfinite(float(yp)):
            raise ValueError(f"Non-finite forecast encountered: {yp!r}")
        err = abs(float(yt) - float(yp))
        abs_errs.append(err)
        sq_errs.append(err * err)
    n = float(len(abs_errs))
    return {
        "mae": sum(abs_errs) / n,
        "rmse": math.sqrt(sum(sq_errs) / n),
        "max_abs_err": max(abs_errs),
    }


def _build_smoke_series(n: int = 72) -> list[float]:
    """Small deterministic smoke-test series (not used for immutable evaluation)."""
    out: list[float] = []
    for t in range(n):
        seasonal = 8.0 * math.sin(2.0 * math.pi * t / 7.0) + 3.0 * math.cos(2.0 * math.pi * t / 14.0)
        trend = 50.0 + 0.25 * t
        out.append(round(trend + seasonal, 4))
    return out


if __name__ == "__main__":
    smoke_series = _build_smoke_series(72)
    smoke_preds = rolling_origin_forecast(smoke_series, start_idx=36)
    metrics = evaluate_predictions(smoke_series[36:], smoke_preds)
    print(f"smoke_ok mae={metrics['mae']:.4f} rmse={metrics['rmse']:.4f} n={len(smoke_preds)}")
