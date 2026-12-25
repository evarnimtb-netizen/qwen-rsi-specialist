"""Immutable Read-Only Evaluator for targets/micro_repo_template.

Protected by eval_immutable/eval_manifest.sha256.
Loads mutable/solver.py out-of-process and scores deterministic dev & sealed
holdout regression splits without ever exposing eval targets to fit().
"""

from __future__ import annotations

import importlib.util
import json
import math
import random
import sys
from pathlib import Path


def _generate_split(seed: int, n_samples: int) -> tuple[list[list[float]], list[float]]:
    rng = random.Random(seed)
    xs: list[list[float]] = []
    ys: list[float] = []
    for _ in range(n_samples):
        x0 = rng.uniform(-2.0, 2.0)
        x1 = rng.uniform(-1.5, 1.5)
        x2 = rng.uniform(-3.0, 3.0)
        # True nonlinear polynomial function + tiny deterministic noise
        y = (
            1.25
            + 0.85 * x0
            - 0.60 * x1
            + 0.45 * x2
            + 0.35 * (x0 * x0)
            - 0.25 * (x1 * x1)
            + 0.50 * (x0 * x1)
            + rng.gauss(0.0, 0.05)
        )
        xs.append([x0, x1, x2])
        ys.append(y)
    return xs, ys


def _mse(y_true: list[float], y_pred: list[float]) -> float:
    if len(y_true) != len(y_pred) or not y_true:
        raise ValueError("Prediction length mismatch")
    total = 0.0
    for yt, yp in zip(y_true, y_pred):
        if not math.isfinite(yp):
            raise ValueError("Non-finite prediction")
        total += (yt - yp) ** 2
    return total / len(y_true)


def _std(values: list[float]) -> float:
    mean = sum(values) / len(values)
    var = sum((v - mean) ** 2 for v in values) / len(values)
    return math.sqrt(var)


def evaluate_workspace(repo_dir: Path) -> dict[str, float | str]:
    solver_path = repo_dir / "mutable" / "solver.py"
    spec = importlib.util.spec_from_file_location("target_mutable_solver", solver_path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Could not load solver from {solver_path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)

    x_train, y_train = _generate_split(seed=101, n_samples=160)
    x_dev, y_dev = _generate_split(seed=202, n_samples=80)
    x_holdout, y_holdout = _generate_split(seed=909, n_samples=80)

    dev_preds = module.train_and_predict(x_train, y_train, x_dev)
    holdout_preds = module.train_and_predict(x_train, y_train, x_holdout)

    val_mse = _mse(y_dev, dev_preds)
    holdout_mse = _mse(y_holdout, holdout_preds)
    output_std = _std(dev_preds)

    if output_std < 1e-4:
        raise ValueError(f"Degenerate constant prediction distribution (std={output_std:.6f})")

    return {
        "metric_name": "val_mse",
        "direction": "minimize",
        "val_mse": round(val_mse, 6),
        "holdout_mse": round(holdout_mse, 6),
        "output_std": round(output_std, 6),
    }


def main() -> int:
    repo_dir = Path(sys.argv[1]).resolve() if len(sys.argv) > 1 else Path(__file__).resolve().parent.parent
    result = evaluate_workspace(repo_dir)
    print(json.dumps(result, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
