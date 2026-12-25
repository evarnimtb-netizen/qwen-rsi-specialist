"""Colab Pro+ runtime protection primitives for the Qwen RSI Specialist.

Implements the 5 bulletproof 24h background execution guards specified in
`03_COLAB_PRO_PLUS_RUNBOOK.md`:
1. `ComputeGuardWatchdog`: wall-clock (<= 21.5h), CU budget, consecutive-error,
   plateau, and remote `STOP_NOW.flag` kill switches.
2. `atomic_sync_checkpoint` & `load_latest_checkpoint`: ephemeral-NVMe to Drive
   atomic checkpoint syncing (`tmp -> fsync -> os.replace`) with rolling
   `save_total_limit = 3` retention and `checkpoint-best` preservation.
3. `run_with_oom_fallback`: bounded VRAM OOM step-down (halves micro-batch and
   doubles grad-accum, or scales `max_seq_length` down by 25% at batch_size=1).
4. `unassign_runtime_safely`: atomic `run_status.json` write, Drive FUSE flush
   wait, and guaranteed `google.colab.runtime.unassign()` (graceful outside Colab).

Uses Python standard library only so it can be imported on Gear 1 Colab CPU
before installing any ML packages.
"""

from __future__ import annotations

import copy
import gc
import json
import os
import shutil
import time
from pathlib import Path
from typing import Any, Callable, Optional

MAX_COLAB_SAFE_WALL_HOURS: float = 21.5
DEFAULT_SAVE_TOTAL_LIMIT: int = 3


class OOMExhaustedError(RuntimeError):
    """Raised when a workload still OOMs after exhausting bounded step-down retries."""

    def __init__(self, message: str, events: list[dict[str, Any]]) -> None:
        super().__init__(message)
        self.events = events


class ComputeGuardWatchdog:
    """Tracks wall-clock time, estimated CU spend, errors, plateaus, and STOP_NOW.flag."""

    def __init__(
        self,
        max_wall_hours: float,
        observed_cu_per_hr: float,
        max_cu_budget: float,
        stop_flag_path: Path | str,
        global_stop_flag_path: Optional[Path | str] = None,
        max_consecutive_errors: int = 8,
        max_no_improve_iters: Optional[int] = None,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        if max_wall_hours <= 0.0:
            raise ValueError(f"max_wall_hours must be > 0, got {max_wall_hours}")
        if max_wall_hours > MAX_COLAB_SAFE_WALL_HOURS:
            raise ValueError(
                f"max_wall_hours={max_wall_hours} exceeds Colab safe limit "
                f"{MAX_COLAB_SAFE_WALL_HOURS}h (must leave >=2.5h buffer before 24h cutoff)"
            )
        if observed_cu_per_hr < 0.0:
            raise ValueError(f"observed_cu_per_hr must be >= 0, got {observed_cu_per_hr}")
        if max_cu_budget <= 0.0:
            raise ValueError(f"max_cu_budget must be > 0, got {max_cu_budget}")
        if max_consecutive_errors < 1:
            raise ValueError(
                f"max_consecutive_errors must be >= 1, got {max_consecutive_errors}"
            )
        if max_no_improve_iters is not None and max_no_improve_iters < 1:
            raise ValueError(
                f"max_no_improve_iters must be >= 1 or None, got {max_no_improve_iters}"
            )

        self._clock = clock
        self.start_ts: float = self._clock()
        self.max_wall_hours: float = float(max_wall_hours)
        self.max_wall_sec: float = self.max_wall_hours * 3600.0
        self.observed_cu_per_hr: float = float(observed_cu_per_hr)
        self.max_cu_budget: float = float(max_cu_budget)
        self.stop_flag_path: Path = Path(stop_flag_path)
        self.global_stop_flag_path: Optional[Path] = (
            Path(global_stop_flag_path) if global_stop_flag_path is not None else None
        )
        self.max_consecutive_errors: int = int(max_consecutive_errors)
        self.max_no_improve_iters: Optional[int] = max_no_improve_iters
        self.consecutive_errors: int = 0
        self.no_improve_iters: int = 0

    def elapsed_seconds(self) -> float:
        return max(0.0, self._clock() - self.start_ts)

    def elapsed_hours(self) -> float:
        return self.elapsed_seconds() / 3600.0

    def estimated_cu_spent(self) -> float:
        return self.elapsed_hours() * self.observed_cu_per_hr

    def record_success(self, improved: Optional[bool] = None) -> None:
        self.consecutive_errors = 0
        if improved is True:
            self.no_improve_iters = 0
        elif improved is False:
            self.no_improve_iters += 1

    def record_error(self) -> None:
        self.consecutive_errors += 1

    def check_should_stop(self) -> tuple[bool, str]:
        if self.stop_flag_path.exists() or (
            self.global_stop_flag_path is not None and self.global_stop_flag_path.exists()
        ):
            return True, "REMOTE_STOP_FLAG_DETECTED"
        if self.elapsed_seconds() >= self.max_wall_sec:
            return True, f"WALL_CLOCK_CAP_REACHED ({self.elapsed_hours():.2f}h)"
        if self.estimated_cu_spent() >= self.max_cu_budget:
            return True, f"CU_BUDGET_CAP_REACHED (~{self.estimated_cu_spent():.2f} CU)"
        if self.consecutive_errors >= self.max_consecutive_errors:
            return True, f"CONSECUTIVE_ERROR_CIRCUIT_BREAKER ({self.consecutive_errors})"
        if (
            self.max_no_improve_iters is not None
            and self.no_improve_iters >= self.max_no_improve_iters
        ):
            return True, f"PLATEAU_NO_IMPROVEMENT ({self.no_improve_iters} iters)"
        return False, "OK"


def _atomic_write_json(target_path: Path, payload: dict[str, Any]) -> None:
    """Write JSON atomically via temp file + fsync + os.replace."""
    target_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = target_path.parent / f".{target_path.name}.tmp"
    with open(tmp_path, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp_path, target_path)
    if hasattr(os, "sync"):
        os.sync()


def atomic_sync_checkpoint(
    local_step_dir: Path | str,
    drive_ckpt_dir: Path | str,
    run_id: str,
    step: int,
    metric: float,
    keep_last: int = DEFAULT_SAVE_TOTAL_LIMIT,
    is_best: bool = False,
) -> Path:
    """Atomically sync a completed ephemeral-VM checkpoint directory to Google Drive.

    1. Copy `local_step_dir` into `.checkpoint-<step>.tmp` on Drive.
    2. `os.sync()` and atomically rename `.tmp` -> `checkpoint-<step>`.
    3. Optionally mirror into `checkpoint-best` when `is_best=True`.
    4. Atomically swap `LATEST_CHECKPOINT.json` via temp file + `fsync` + `os.replace`.
    5. Prune older numeric `checkpoint-*` directories beyond `keep_last` (default 3),
       always preserving `checkpoint-best`.
    """
    if keep_last < 1:
        raise ValueError(f"keep_last must be >= 1, got {keep_last}")
    if step < 0:
        raise ValueError(f"step must be >= 0, got {step}")

    src_dir = Path(local_step_dir)
    if not src_dir.is_dir():
        raise FileNotFoundError(f"local_step_dir does not exist: {src_dir}")

    dst_root = Path(drive_ckpt_dir)
    dst_root.mkdir(parents=True, exist_ok=True)

    final_dir = dst_root / f"checkpoint-{step:06d}"
    tmp_dir = dst_root / f".checkpoint-{step:06d}.tmp"

    if tmp_dir.exists():
        shutil.rmtree(tmp_dir)
    shutil.copytree(src_dir, tmp_dir)
    if hasattr(os, "sync"):
        os.sync()

    if final_dir.exists():
        shutil.rmtree(final_dir)
    os.rename(tmp_dir, final_dir)

    best_path_str: Optional[str] = None
    best_dir = dst_root / "checkpoint-best"
    if is_best:
        tmp_best = dst_root / ".checkpoint-best.tmp"
        if tmp_best.exists():
            shutil.rmtree(tmp_best)
        shutil.copytree(src_dir, tmp_best)
        if hasattr(os, "sync"):
            os.sync()
        if best_dir.exists():
            shutil.rmtree(best_dir)
        os.rename(tmp_best, best_dir)
    if best_dir.exists():
        best_path_str = str(best_dir)

    manifest = {
        "run_id": run_id,
        "step": step,
        "metric": metric,
        "checkpoint_path": str(final_dir),
        "best_checkpoint_path": best_path_str,
        "saved_at_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
    }
    _atomic_write_json(dst_root / "LATEST_CHECKPOINT.json", manifest)

    existing_numeric = sorted(
        p for p in dst_root.glob("checkpoint-[0-9]*") if p.is_dir()
    )
    if len(existing_numeric) > keep_last:
        for old_dir in existing_numeric[:-keep_last]:
            shutil.rmtree(old_dir, ignore_errors=True)

    return final_dir


def load_latest_checkpoint(drive_ckpt_dir: Path | str) -> Optional[dict[str, Any]]:
    """Load and verify the latest atomic checkpoint pointer from Drive."""
    ptr_path = Path(drive_ckpt_dir) / "LATEST_CHECKPOINT.json"
    if not ptr_path.is_file():
        return None
    manifest = json.loads(ptr_path.read_text(encoding="utf-8"))
    ckpt_path = Path(manifest.get("checkpoint_path", ""))
    if not ckpt_path.is_dir():
        return None
    return manifest


def is_oom_error(exc: BaseException) -> bool:
    """Return True if `exc` represents a CUDA/VRAM or host OOM error."""
    if isinstance(exc, MemoryError):
        return True
    exc_name = type(exc).__name__
    if exc_name == "OutOfMemoryError":
        return True
    msg = str(exc).lower()
    return isinstance(exc, RuntimeError) and (
        "out of memory" in msg or "cuda error: out of memory" in msg
    )


def _clear_cuda_cache() -> None:
    """Best-effort memory reclamation without requiring torch at import time."""
    gc.collect()
    try:
        import torch  # type: ignore

        if torch.cuda.is_available():
            torch.cuda.empty_cache()
            if hasattr(torch.cuda, "ipc_collect"):
                torch.cuda.ipc_collect()
    except Exception:
        pass


def run_with_oom_fallback(
    step_fn: Callable[[dict[str, Any]], Any],
    config: dict[str, Any],
    max_oom_retries: int = 3,
    min_seq_length: int = 512,
    cleanup_fn: Optional[Callable[[], None]] = None,
) -> tuple[Any, dict[str, Any], list[dict[str, Any]]]:
    """Run `step_fn(active_config)` with bounded OOM step-down recovery.

    On each OOM (up to `max_oom_retries`):
    - If `per_device_train_batch_size > 1`: halve micro-batch and double
      `gradient_accumulation_steps` (preserving effective batch size).
    - Else: reduce `max_seq_length` by 25% (floored at `min_seq_length`).
    Raises `OOMExhaustedError` once retries are exhausted so the caller can
    flush checkpoints and immediately call `unassign_runtime_safely()`.
    """
    if max_oom_retries < 0:
        raise ValueError(f"max_oom_retries must be >= 0, got {max_oom_retries}")

    active = copy.deepcopy(config)
    events: list[dict[str, Any]] = []

    for attempt in range(max_oom_retries + 1):
        try:
            result = step_fn(active)
            return result, active, events
        except Exception as exc:
            if not is_oom_error(exc):
                raise
            (cleanup_fn or _clear_cuda_cache)()
            prev_snapshot = {
                "per_device_train_batch_size": active.get("per_device_train_batch_size", 1),
                "gradient_accumulation_steps": active.get("gradient_accumulation_steps", 1),
                "max_seq_length": active.get("max_seq_length", min_seq_length),
            }

            if attempt >= max_oom_retries:
                events.append(
                    {
                        "attempt": attempt + 1,
                        "action": "ABORT_OOM_RETRIES_EXHAUSTED",
                        "error": repr(exc),
                        "prev_config": prev_snapshot,
                    }
                )
                raise OOMExhaustedError(
                    f"Aborted after {max_oom_retries} OOM step-down retries: {exc}",
                    events=events,
                ) from exc

            bs = int(active.get("per_device_train_batch_size", 1))
            ga = int(active.get("gradient_accumulation_steps", 1))
            seq = int(active.get("max_seq_length", min_seq_length))

            if bs > 1:
                new_bs = max(1, bs // 2)
                new_ga = ga * 2
                active["per_device_train_batch_size"] = new_bs
                active["gradient_accumulation_steps"] = new_ga
                action = "HALVE_BATCH_DOUBLE_GRAD_ACCUM"
            elif seq > min_seq_length:
                new_seq = max(min_seq_length, int(seq * 0.75))
                active["max_seq_length"] = new_seq
                action = "REDUCE_MAX_SEQ_LENGTH_25PCT"
            else:
                events.append(
                    {
                        "attempt": attempt + 1,
                        "action": "ABORT_AT_MINIMUM_MEMORY_FLOOR",
                        "error": repr(exc),
                        "prev_config": prev_snapshot,
                    }
                )
                raise OOMExhaustedError(
                    f"OOM at minimum memory floor (batch_size={bs}, max_seq_length={seq}): {exc}",
                    events=events,
                ) from exc

            events.append(
                {
                    "attempt": attempt + 1,
                    "action": action,
                    "error": repr(exc),
                    "prev_config": prev_snapshot,
                    "next_config": {
                        "per_device_train_batch_size": active.get("per_device_train_batch_size", 1),
                        "gradient_accumulation_steps": active.get("gradient_accumulation_steps", 1),
                        "max_seq_length": active.get("max_seq_length", min_seq_length),
                    },
                }
            )

    raise AssertionError("Unreachable")


def unassign_runtime_safely(
    status_file: Optional[Path | str] = None,
    run_status: Optional[dict[str, Any]] = None,
    flush_wait_sec: float = 20.0,
    auto_unassign: bool = True,
    unassign_fn: Optional[Callable[[], None]] = None,
) -> bool:
    """Persist run status, allow Drive FUSE flush, and call Colab `runtime.unassign()`.

    Returns `True` if `unassign_fn` or `google.colab.runtime.unassign()` was invoked,
    or `False` when `auto_unassign=False`, when running outside Google Colab, or when
    running inside a non-kernel subprocess (e.g. `pytest` inside a Colab VM where
    `get_ipython()` is `None`).
    """
    if status_file is not None and run_status is not None:
        payload = dict(run_status)
        payload.setdefault(
            "finished_at_utc", time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
        )
        _atomic_write_json(Path(status_file), payload)

    if flush_wait_sec > 0:
        time.sleep(flush_wait_sec)

    if not auto_unassign:
        return False

    if unassign_fn is not None:
        unassign_fn()
        return True

    try:
        from google.colab import runtime  # type: ignore
    except ImportError:
        return False

    # Never invoke runtime.unassign() from a non-kernel subprocess (e.g. pytest in Colab)
    # where get_ipython() is None — doing so kills the parent VM or throws AttributeError.
    try:
        from IPython import get_ipython  # type: ignore

        ip = get_ipython()
        if ip is None or getattr(ip, "kernel", None) is None:
            return False
    except Exception:
        return False

    try:
        runtime.unassign()
        return True
    except Exception:
        return False
