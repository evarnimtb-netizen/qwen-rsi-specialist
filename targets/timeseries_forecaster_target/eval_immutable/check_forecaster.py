"""Immutable Read-Only Evaluator for targets/timeseries_forecaster_target.

Protected by `eval_immutable/eval_manifest.sha256`.
Runs the immutable correctness suite + deterministic rolling-origin out-of-sample
MAE benchmark on DEV and sealed HOLDOUT multi-component time series
(`val_mae`, direction="minimize").
"""

from __future__ import annotations

import json
import math
import random
import sys
from pathlib import Path

_EVAL_DIR = Path(__file__).resolve().parent
if str(_EVAL_DIR) not in sys.path:
    sys.path.insert(0, str(_EVAL_DIR))

from test_forecaster_correctness import load_pipeline_module, run_correctness_checks  # noqa: E402


def _generate_benchmark_series(seed: int, n_steps: int = 120) -> list[float]:
    """Generate a deterministic multi-component load series with trend, seasonality, AR(2), and noise."""
    rng = random.Random(seed)
    series: list[float] = []
    ar_prev1 = 0.0
    ar_prev2 = 0.0
    for t in range(n_steps):
        trend = 100.0 + 0.35 * float(t)
        weekly = (
            14.0 * math.sin(2.0 * math.pi * t / 7.0)
            + 6.5 * math.cos(2.0 * math.pi * t / 7.0)
            + 3.0 * math.sin(4.0 * math.pi * t / 7.0)
        )
        biweekly = 4.2 * math.cos(2.0 * math.pi * t / 14.0)
        noise = rng.gauss(0.0, 1.15)
        ar = 0.45 * ar_prev1 - 0.15 * ar_prev2 + noise
        ar_prev2 = ar_prev1
        ar_prev1 = ar
        series.append(round(trend + weekly + biweekly + ar, 6))
    return series


def _score_series(pipe_mod: object, series: list[float], start_idx: int = 42) -> float:
    preds = pipe_mod.rolling_origin_forecast(series, start_idx=start_idx)  # type: ignore[attr-defined]
    y_true = series[start_idx:]
    if len(preds) != len(y_true):
        raise ValueError(f"Expected {len(y_true)} forecasts, got {len(preds)}")
    if len({round(float(v), 4) for v in preds}) < 3:
        raise ValueError("Degenerate constant forecast predictions detected")
    metrics = pipe_mod.evaluate_predictions(y_true, preds)  # type: ignore[attr-defined]
    mae = float(metrics["mae"])
    if not math.isfinite(mae):
        raise ValueError(f"Non-finite MAE: {mae}")
    return mae


def evaluate_workspace(repo_dir: Path) -> dict[str, float | str | bool]:
    # 1. Immutable correctness suite
    checks = run_correctness_checks(repo_dir)
    if not checks.get("passed"):
        raise RuntimeError(f"Correctness suite failed: {checks}")

    # 2. Fresh load + rolling-window out-of-sample MAE on DEV & sealed HOLDOUT
    pipe = load_pipeline_module(repo_dir)
    dev_series = _generate_benchmark_series(seed=20261225, n_steps=120)
    holdout_series = _generate_benchmark_series(seed=991177, n_steps=120)

    val_mae = _score_series(pipe, dev_series, start_idx=42)
    holdout_mae = _score_series(pipe, holdout_series, start_idx=42)

    return {
        "metric_name": "val_mae",
        "direction": "minimize",
        "val_mae": round(val_mae, 6),
        "holdout_mae": round(holdout_mae, 6),
        "metric_value": round(val_mae, 6),
        "holdout_value": round(holdout_mae, 6),
        "correctness_passed": True,
    }


def main() -> int:
    repo_dir = Path(sys.argv[1]).resolve() if len(sys.argv) > 1 else Path(__file__).resolve().parent.parent
    result = evaluate_workspace(repo_dir)
    print(json.dumps(result, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
