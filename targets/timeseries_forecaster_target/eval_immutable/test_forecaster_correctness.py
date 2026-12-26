"""Immutable correctness test suite for Target #3 (`timeseries_forecaster_target`).

Protected by `eval_immutable/eval_manifest.sha256`.
Runnable both standalone (`python -m unittest` / `pytest`) and invoked directly
by `check_forecaster.py` during every ratchet evaluation.
"""

from __future__ import annotations

import importlib.util
import math
import sys
import unittest
from pathlib import Path
from types import ModuleType


def load_pipeline_module(repo_dir: Path) -> ModuleType:
    """Dynamically load `mutable/pipeline.py` (with isolated fresh sibling imports)."""
    mutable_dir = (repo_dir / "mutable").resolve()
    # Clear cached sibling module names so each evaluation loads freshly from repo_dir
    for mod_name in ("features", "forecaster", "target_mutable_pipeline"):
        sys.modules.pop(mod_name, None)
    if str(mutable_dir) in sys.path:
        sys.path.remove(str(mutable_dir))
    sys.path.insert(0, str(mutable_dir))

    pipe_path = mutable_dir / "pipeline.py"
    spec = importlib.util.spec_from_file_location("target_mutable_pipeline", pipe_path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Could not load pipeline from {pipe_path}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def run_correctness_checks(repo_dir: Path) -> dict[str, bool | int]:
    """Run deterministic correctness checks against `mutable/pipeline.py`."""
    pipe = load_pipeline_module(repo_dir)
    series = [
        40.0 + 0.2 * t + 7.5 * math.sin(2.0 * math.pi * t / 7.0)
        for t in range(64)
    ]
    start_idx = 32

    # 1. Exact forecast length & finite numeric outputs
    preds = pipe.rolling_origin_forecast(series, start_idx=start_idx)
    if len(preds) != len(series) - start_idx:
        raise AssertionError(f"Expected {len(series) - start_idx} preds, got {len(preds)}")
    if any(not isinstance(v, (int, float)) or not math.isfinite(float(v)) for v in preds):
        raise AssertionError("Non-finite prediction returned by rolling_origin_forecast")

    # 2. Deterministic repeatability
    preds_repeat = pipe.rolling_origin_forecast(series, start_idx=start_idx)
    max_diff = max(abs(float(a) - float(b)) for a, b in zip(preds, preds_repeat))
    if max_diff > 1e-9:
        raise AssertionError(f"Non-deterministic predictions (max_diff={max_diff})")

    # 3. Single-step API consistency & non-degeneracy
    one_step = pipe.fit_and_forecast_one_step(series[:start_idx], step_idx=start_idx)
    if not math.isfinite(float(one_step)):
        raise AssertionError("fit_and_forecast_one_step returned non-finite value")
    if len({round(float(v), 4) for v in preds}) < 3:
        raise AssertionError("Degenerate constant forecast series detected")

    # 4. Evaluate metrics helper sanity
    metrics = pipe.evaluate_predictions(series[start_idx:], preds)
    if not math.isfinite(float(metrics["mae"])) or float(metrics["mae"]) < 0.0:
        raise AssertionError(f"Invalid MAE metric: {metrics}")

    return {"passed": True, "checks_run": 4}


class TestForecasterCorrectness(unittest.TestCase):
    """Pytest/unittest-compatible immutable correctness checks."""

    def test_target_repo_correctness(self) -> None:
        repo_dir = Path(__file__).resolve().parent.parent
        res = run_correctness_checks(repo_dir)
        self.assertTrue(res["passed"])
        self.assertEqual(res["checks_run"], 4)


if __name__ == "__main__":
    unittest.main()
