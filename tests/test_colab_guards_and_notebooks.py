"""Unit tests for Colab guards, YAML configs, and Jupyter notebooks.

Compatible with both `pytest -v` (in Colab/CI) and stdlib `python3 -m unittest`
(for zero-network offline checks).
"""

from __future__ import annotations

import ast
import json
import sys
import tempfile
import types
import unittest
from pathlib import Path
from typing import Any
from unittest import mock

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.colab_guards import (
    DEFAULT_SAVE_TOTAL_LIMIT,
    MAX_COLAB_SAFE_WALL_HOURS,
    ComputeGuardWatchdog,
    OOMExhaustedError,
    atomic_sync_checkpoint,
    load_latest_checkpoint,
    run_with_oom_fallback,
    unassign_runtime_safely,
)

ALLOWED_HARDWARE_PROFILES = {
    "colab_cpu",
    "colab_t4_16gb",
    "colab_l4_24gb",
    "colab_a100_80gb",
    "colab_h100_80gb",
    "kaggle_t4x2",
}

BANNED_SUBSTRINGS = (
    "qwen2.5-3b",
    "qwen2.5-coder-3b",
    "qwen2.5-vl-3b",
    "m3_8gb",
    "mlx-lm",
    "mlx_lm",
    "llama.cpp",
)


def _parse_scalar(raw: str) -> Any:
    val = raw.strip()
    if val in ("true", "True"):
        return True
    if val in ("false", "False"):
        return False
    if val in ("null", "None", "~"):
        return None
    if (val.startswith('"') and val.endswith('"')) or (
        val.startswith("'") and val.endswith("'")
    ):
        return val[1:-1]
    try:
        return int(val)
    except ValueError:
        pass
    try:
        return float(val)
    except ValueError:
        return val


def _load_yaml_file(path: Path) -> dict[str, Any]:
    """Use PyYAML when installed; fall back to strict indentation parser for offline stdlib runs."""
    text = path.read_text(encoding="utf-8")
    try:
        import yaml  # type: ignore

        loaded = yaml.safe_load(text)
        assert isinstance(loaded, dict)
        return loaded
    except ImportError:
        root: dict[str, Any] = {}
        current_section: dict[str, Any] | None = None
        current_list_key: str | None = None
        for raw_line in text.splitlines():
            stripped = raw_line.strip()
            if not stripped or stripped.startswith("#"):
                continue
            indent = len(raw_line) - len(raw_line.lstrip(" "))
            if indent == 0 and stripped.endswith(":"):
                sec_name = stripped[:-1].strip()
                root[sec_name] = {}
                current_section = root[sec_name]
                current_list_key = None
            elif indent == 2 and ":" in stripped and not stripped.startswith("- "):
                assert current_section is not None
                key, rest = stripped.split(":", 1)
                key = key.strip()
                rest = rest.strip()
                if rest == "":
                    current_section[key] = []
                    current_list_key = key
                else:
                    current_section[key] = _parse_scalar(rest)
                    current_list_key = None
            elif stripped.startswith("- "):
                assert current_section is not None and current_list_key is not None
                current_section[current_list_key].append(_parse_scalar(stripped[2:]))
            else:
                raise AssertionError(f"Unsupported YAML syntax in {path.name}: {raw_line!r}")
        return root


class TestComputeGuardWatchdog(unittest.TestCase):
    def test_rejects_unsafe_wall_clock_cap(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            with self.assertRaises(ValueError):
                ComputeGuardWatchdog(
                    max_wall_hours=22.0,
                    observed_cu_per_hr=4.5,
                    max_cu_budget=50.0,
                    stop_flag_path=Path(tmp) / "STOP_NOW.flag",
                )

    def test_wall_clock_and_cu_and_stop_flag_triggers(self) -> None:
        now = [1000.0]

        def fake_clock() -> float:
            return now[0]

        with tempfile.TemporaryDirectory() as tmp:
            flag = Path(tmp) / "runs" / "r1" / "STOP_NOW.flag"
            flag.parent.mkdir(parents=True, exist_ok=True)
            global_flag = Path(tmp) / "STOP_NOW.flag"
            wd = ComputeGuardWatchdog(
                max_wall_hours=10.0,
                observed_cu_per_hr=4.5,
                max_cu_budget=18.0,
                stop_flag_path=flag,
                global_stop_flag_path=global_flag,
                max_consecutive_errors=3,
                max_no_improve_iters=2,
                clock=fake_clock,
            )

            self.assertEqual(wd.check_should_stop(), (False, "OK"))

            # Advance 2 hours -> 9.0 CU (still below 18.0 CU and 10h)
            now[0] += 2.0 * 3600.0
            self.assertAlmostEqual(wd.elapsed_hours(), 2.0, places=5)
            self.assertAlmostEqual(wd.estimated_cu_spent(), 9.0, places=5)
            self.assertEqual(wd.check_should_stop(), (False, "OK"))

            # Consecutive error circuit breaker resets on record_success
            wd.record_error()
            wd.record_error()
            self.assertEqual(wd.check_should_stop()[0], False)
            wd.record_success(improved=True)
            self.assertEqual(wd.consecutive_errors, 0)

            # Remote STOP_NOW.flag (both per-run and root-level) takes immediate priority
            flag.write_text("", encoding="utf-8")
            should_stop, reason = wd.check_should_stop()
            self.assertTrue(should_stop)
            self.assertEqual(reason, "REMOTE_STOP_FLAG_DETECTED")
            flag.unlink()

            global_flag.write_text("", encoding="utf-8")
            should_stop, reason = wd.check_should_stop()
            self.assertTrue(should_stop)
            self.assertEqual(reason, "REMOTE_STOP_FLAG_DETECTED")
            global_flag.unlink()

            # CU budget cap triggers at 4.1 hours (18.45 CU >= 18.0 CU)
            now[0] += 2.1 * 3600.0
            should_stop, reason = wd.check_should_stop()
            self.assertTrue(should_stop)
            self.assertIn("CU_BUDGET_CAP_REACHED", reason)

            # Wall-clock cap triggers at >= 10h
            now[0] += 6.0 * 3600.0
            should_stop, reason = wd.check_should_stop()
            self.assertTrue(should_stop)
            self.assertIn("WALL_CLOCK_CAP_REACHED", reason)

    def test_consecutive_error_and_plateau_breakers(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            wd = ComputeGuardWatchdog(
                max_wall_hours=MAX_COLAB_SAFE_WALL_HOURS,
                observed_cu_per_hr=4.5,
                max_cu_budget=100.0,
                stop_flag_path=Path(tmp) / "STOP_NOW.flag",
                max_consecutive_errors=2,
                max_no_improve_iters=2,
            )
            wd.record_error()
            wd.record_error()
            stop, reason = wd.check_should_stop()
            self.assertTrue(stop)
            self.assertIn("CONSECUTIVE_ERROR_CIRCUIT_BREAKER", reason)

            wd.record_success(improved=False)
            wd.record_success(improved=False)
            stop, reason = wd.check_should_stop()
            self.assertTrue(stop)
            self.assertIn("PLATEAU_NO_IMPROVEMENT", reason)


class TestAtomicCheckpointingAndOOM(unittest.TestCase):
    def test_atomic_sync_checkpoint_retention_and_best_preservation(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            local_root = Path(tmp) / "local"
            drive_ckpt = Path(tmp) / "drive_ckpts" / "run_001"

            for step in (50, 100, 150, 200):
                step_dir = local_root / f"step_{step}"
                step_dir.mkdir(parents=True, exist_ok=True)
                (step_dir / "adapter_model.safetensors").write_text(
                    f"weights-{step}", encoding="utf-8"
                )
                atomic_sync_checkpoint(
                    local_step_dir=step_dir,
                    drive_ckpt_dir=drive_ckpt,
                    run_id="run_001",
                    step=step,
                    metric=0.5 + step / 1000.0,
                    keep_last=DEFAULT_SAVE_TOTAL_LIMIT,
                    is_best=(step == 100),
                )

            numeric_dirs = sorted(p.name for p in drive_ckpt.glob("checkpoint-[0-9]*"))
            self.assertEqual(
                numeric_dirs,
                ["checkpoint-000100", "checkpoint-000150", "checkpoint-000200"],
            )
            self.assertTrue((drive_ckpt / "checkpoint-best").is_dir())
            self.assertEqual(list(drive_ckpt.glob("*.tmp")), [])

            latest = load_latest_checkpoint(drive_ckpt)
            self.assertIsNotNone(latest)
            assert latest is not None
            self.assertEqual(latest["step"], 200)
            self.assertEqual(latest["run_id"], "run_001")
            self.assertTrue(Path(latest["checkpoint_path"]).is_dir())
            self.assertTrue(Path(latest["best_checkpoint_path"]).is_dir())

    def test_run_with_oom_fallback_steps_down_and_recovers(self) -> None:
        calls = {"n": 0}
        cleanup_calls = {"n": 0}

        def flaky_step(cfg: dict[str, Any]) -> str:
            calls["n"] += 1
            if calls["n"] == 1:
                raise RuntimeError("CUDA out of memory. Tried to allocate 2.0 GiB")
            if calls["n"] == 2:
                raise MemoryError("OOM at batch_size=1")
            return f"ok-bs{cfg['per_device_train_batch_size']}-seq{cfg['max_seq_length']}"

        initial_cfg = {
            "per_device_train_batch_size": 2,
            "gradient_accumulation_steps": 8,
            "max_seq_length": 4096,
        }
        res, final_cfg, events = run_with_oom_fallback(
            flaky_step,
            initial_cfg,
            max_oom_retries=3,
            cleanup_fn=lambda: cleanup_calls.__setitem__("n", cleanup_calls["n"] + 1),
        )
        self.assertEqual(res, "ok-bs1-seq3072")
        self.assertEqual(final_cfg["per_device_train_batch_size"], 1)
        self.assertEqual(final_cfg["gradient_accumulation_steps"], 16)
        self.assertEqual(final_cfg["max_seq_length"], 3072)
        self.assertEqual(len(events), 2)
        self.assertEqual(events[0]["action"], "HALVE_BATCH_DOUBLE_GRAD_ACCUM")
        self.assertEqual(events[1]["action"], "REDUCE_MAX_SEQ_LENGTH_25PCT")
        self.assertEqual(cleanup_calls["n"], 2)

    def test_run_with_oom_fallback_raises_when_exhausted(self) -> None:
        def always_oom(_cfg: dict[str, Any]) -> None:
            raise RuntimeError("CUDA out of memory")

        with self.assertRaises(OOMExhaustedError) as ctx:
            run_with_oom_fallback(
                always_oom,
                {
                    "per_device_train_batch_size": 2,
                    "gradient_accumulation_steps": 8,
                    "max_seq_length": 4096,
                },
                max_oom_retries=2,
            )
        self.assertEqual(len(ctx.exception.events), 3)

    def test_unassign_runtime_safely_graceful_outside_colab(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            status_path = Path(tmp) / "runs" / "r1" / "run_status.json"
            with mock.patch.dict(
                sys.modules, {"google.colab": None, "google.colab.runtime": None}
            ):
                unassigned = unassign_runtime_safely(
                    status_file=status_path,
                    run_status={"run_id": "r1", "state": "COMPLETED"},
                    flush_wait_sec=0.0,
                    auto_unassign=True,
                )
            self.assertFalse(unassigned)
            self.assertTrue(status_path.is_file())
            saved = json.loads(status_path.read_text(encoding="utf-8"))
            self.assertEqual(saved["state"], "COMPLETED")
            self.assertIn("finished_at_utc", saved)

    def test_unassign_runtime_safely_skips_in_colab_subprocess(self) -> None:
        """Simulates pytest inside Colab: google.colab.runtime exists, get_ipython() is None."""
        called = {"n": 0}

        fake_runtime = types.ModuleType("google.colab.runtime")

        def fail_if_called() -> None:
            called["n"] += 1
            raise AttributeError("'NoneType' object has no attribute 'kernel'")

        fake_runtime.unassign = fail_if_called  # type: ignore[attr-defined]
        fake_colab = types.ModuleType("google.colab")
        fake_colab.runtime = fake_runtime  # type: ignore[attr-defined]
        fake_ipython = types.ModuleType("IPython")
        fake_ipython.get_ipython = lambda: None  # type: ignore[attr-defined]

        with tempfile.TemporaryDirectory() as tmp:
            status_path = Path(tmp) / "runs" / "r2" / "run_status.json"
            with mock.patch.dict(
                sys.modules,
                {
                    "google.colab": fake_colab,
                    "google.colab.runtime": fake_runtime,
                    "IPython": fake_ipython,
                },
            ):
                unassigned = unassign_runtime_safely(
                    status_file=status_path,
                    run_status={"run_id": "r2", "state": "COMPLETED"},
                    flush_wait_sec=0.0,
                    auto_unassign=True,
                )
            self.assertFalse(unassigned)
            self.assertEqual(called["n"], 0)
            self.assertTrue(status_path.is_file())

    def test_unassign_runtime_safely_uses_injected_unassign_fn(self) -> None:
        called = {"n": 0}

        def spy_unassign() -> None:
            called["n"] += 1

        self.assertFalse(
            unassign_runtime_safely(
                flush_wait_sec=0.0, auto_unassign=False, unassign_fn=spy_unassign
            )
        )
        self.assertEqual(called["n"], 0)
        self.assertTrue(
            unassign_runtime_safely(
                flush_wait_sec=0.0, auto_unassign=True, unassign_fn=spy_unassign
            )
        )
        self.assertEqual(called["n"], 1)


class TestConfigsAndNotebooks(unittest.TestCase):
    EXPECTED_CONFIGS = (
        "gear1_t4_smoke_qwen3_4b.yaml",
        "gear2_l4_sft_role_a.yaml",
        "gear2_l4_grpo_role_a.yaml",
        "gear2_l4_sft_role_b.yaml",
        "gear3_a100_gated.yaml",
    )

    EXPECTED_NOTEBOOKS = (
        "00_gear1_cpu_dev_and_audit.ipynb",
        "01_gear1_t4_smoke_and_dryrun.ipynb",
    )

    def test_all_yaml_configs_valid_and_compliant(self) -> None:
        cfg_dir = PROJECT_ROOT / "configs"
        for name in self.EXPECTED_CONFIGS:
            path = cfg_dir / name
            self.assertTrue(path.is_file(), f"Missing config: {path}")
            raw_lower = path.read_text(encoding="utf-8").lower()
            # Comments may mention banned 3B as an explicit NEVER warning; inspect parsed values strictly
            cfg = _load_yaml_file(path)
            self.assertIn("run", cfg)
            self.assertIn("model", cfg)

            run_sec = cfg["run"]
            model_sec = cfg["model"]
            self.assertIn(run_sec["hardware_profile"], ALLOWED_HARDWARE_PROFILES)
            self.assertLessEqual(float(run_sec["max_wall_hours"]), MAX_COLAB_SAFE_WALL_HOURS)
            self.assertTrue(run_sec["auto_unassign"])
            self.assertEqual(model_sec["license_spdx"], "Apache-2.0")
            self.assertEqual(
                run_sec["checkpoint_root"],
                "/content/drive/MyDrive/qwen_rsi_specialist/checkpoints",
            )

            serialized_values = json.dumps(cfg).lower()
            for banned in BANNED_SUBSTRINGS:
                self.assertNotIn(
                    banned,
                    serialized_values,
                    f"Banned token {banned!r} found in parsed config {name}",
                )

            if name == "gear1_t4_smoke_qwen3_4b.yaml":
                self.assertEqual(model_sec["base_model_id"], "Qwen/Qwen3-4B")
                self.assertTrue(run_sec["dataset_train"].endswith("/datasets/verified/role_a_train.jsonl"))
                self.assertTrue(run_sec["dataset_val"].endswith("/datasets/verified/role_a_val.jsonl"))
                self.assertTrue(cfg["training"]["fp16"])
                self.assertFalse(cfg["training"]["bf16"])
                self.assertLessEqual(float(cfg["training"]["max_grad_norm"]), 0.3)
                self.assertEqual(int(cfg["training"]["max_seq_length"]), 2048)
                self.assertEqual(int(cfg["training"]["save_total_limit"]), 3)
            elif name == "gear3_a100_gated.yaml":
                self.assertTrue(run_sec["gated_requires_green_stop_loss"])
                self.assertLessEqual(float(run_sec["max_wall_hours"]), 6.0)
                self.assertTrue(cfg["training"]["bf16"])
                self.assertEqual(int(cfg["training"]["save_total_limit"]), 3)
            elif "grpo" in name:
                self.assertTrue(run_sec["dataset_train"].endswith("/datasets/verified/role_a_train.jsonl"))
                self.assertTrue(run_sec["dataset_val"].endswith("/datasets/verified/role_a_val.jsonl"))
                self.assertEqual(float(cfg["safeguards"]["live_fpr_ceiling"]), 0.20)
                self.assertTrue(cfg["grpo"]["bf16"])
                self.assertEqual(cfg["grpo"]["loss_type"], "dr_grpo")
                self.assertEqual(int(cfg["grpo"]["save_total_limit"]), 3)
            else:
                expected_prefix = "role_b" if "role_b" in name else "role_a"
                self.assertTrue(
                    run_sec["dataset_train"].endswith(f"/datasets/verified/{expected_prefix}_train.jsonl")
                )
                self.assertTrue(
                    run_sec["dataset_val"].endswith(f"/datasets/verified/{expected_prefix}_val.jsonl")
                )
                self.assertTrue(cfg["training"]["bf16"])
                self.assertFalse(cfg["training"]["fp16"])
                self.assertTrue(cfg["training"]["packing"])
                self.assertTrue(cfg["training"]["assistant_only_loss"])
                self.assertEqual(int(cfg["training"]["save_total_limit"]), 3)
            self.assertNotIn("m3_8gb", raw_lower)

    def test_both_notebooks_valid_nbformat_and_ast_clean(self) -> None:
        nb_dir = PROJECT_ROOT / "notebooks"
        for name in self.EXPECTED_NOTEBOOKS:
            path = nb_dir / name
            self.assertTrue(path.is_file(), f"Missing notebook: {path}")
            nb = json.loads(path.read_text(encoding="utf-8"))

            self.assertEqual(nb.get("nbformat"), 4)
            self.assertGreaterEqual(nb.get("nbformat_minor", 0), 4)
            self.assertIsInstance(nb.get("cells"), list)
            self.assertGreaterEqual(len(nb["cells"]), 5)

            code_sources: list[str] = []
            for idx, cell in enumerate(nb["cells"]):
                self.assertIn(cell["cell_type"], ("markdown", "code"))
                src_text = "".join(cell["source"])
                if cell["cell_type"] == "code":
                    # Every code cell must be pure valid Python (zero raw shell/magic syntax errors)
                    ast.parse(src_text, filename=f"{name}#cell{idx}")
                    code_sources.append(src_text)

            joined_code = "\n".join(code_sources)
            self.assertIn("AUTO_UNASSIGN = True", joined_code)
            self.assertIn("MAX_WALL_HOURS <= 21.5", joined_code)
            self.assertIn("eval_manifest.sha256", joined_code)
            self.assertIn("unassign_runtime_safely", joined_code)
            self.assertIn("ComputeGuardWatchdog", joined_code)
            self.assertNotIn("m3_8gb", joined_code.lower())
            self.assertNotIn("mlx_lm", joined_code.lower())
            self.assertNotIn("mlx-lm", joined_code.lower())

            if name == "00_gear1_cpu_dev_and_audit.ipynb":
                self.assertIn('HARDWARE_PROFILE = "colab_cpu"', joined_code)
                self.assertIn('WORK_EVAL = LOCAL_WORK / "eval_readonly"', joined_code)
                self.assertIn('"targets"', joined_code)
                self.assertIn("src.anti_cheat_mutator", joined_code)
                self.assertIn("src.data_audit", joined_code)
                self.assertIn("pytest", joined_code)
            elif name == "01_gear1_t4_smoke_and_dryrun.ipynb":
                self.assertIn('HARDWARE_PROFILE = "colab_t4_16gb"', joined_code)
                self.assertIn("Qwen/Qwen3-4B", joined_code)
                self.assertIn("DRY_RUN_ONLY = True", joined_code)
                self.assertIn("atomic_sync_checkpoint", joined_code)
                self.assertIn("run_with_oom_fallback", joined_code)

    def test_v2_diamond_notebooks_14_15_16_safety_and_dual_mode(self) -> None:
        nb_dir = PROJECT_ROOT / "notebooks"
        specs = (
            (
                "14_multi_teacher_32b_harvest_l4.ipynb",
                "MAX_CU_BUDGET = 6.5",
                "MAX_WALL_HOURS = 1.6",
                "/content/colab_nb14_bundle.tar.gz",
                "--max-wall-minutes",
            ),
            (
                "15_critic_v2_diamond_and_ext250_gguf_l4.ipynb",
                "MAX_CU_BUDGET = 8.5",
                "MAX_WALL_HOURS = 3.0",
                "/content/colab_nb15_bundle.tar.gz",
                "gguf_gate_passed",
            ),
            (
                "16_tech_v2_diamond_rlvr_and_3target_rsi_l4.ipynb",
                "MAX_CU_BUDGET = 10.5",
                "MAX_WALL_HOURS = 3.5",
                "/content/colab_nb16_bundle.tar.gz",
                "timeseries_forecaster_target",
            ),
        )
        for name, cu_tok, wall_tok, bundle_tok, marker_tok in specs:
            path = nb_dir / name
            self.assertTrue(path.is_file(), f"Missing {path}")
            nb = json.loads(path.read_text(encoding="utf-8"))
            self.assertEqual(nb.get("nbformat"), 4)
            md_txt = "\n".join("".join(c["source"]) for c in nb["cells"] if c["cell_type"] == "markdown")
            code_parts = []
            for idx, c in enumerate(nb["cells"]):
                if c["cell_type"] == "code":
                    src = "".join(c["source"])
                    ast.parse(src, filename=f"{name}#cell{idx}")
                    code_parts.append(src)
            code_txt = "\n".join(code_parts)
            self.assertNotIn("![", md_txt)
            for req in (
                "OBSERVED_CU_PER_HR = 2.8",
                cu_tok,
                wall_tok,
                bundle_tok,
                marker_tok,
                "AUTO_UNASSIGN = True",
                "DOWNLOAD_WAIT_SEC = 720",
                "unassign_runtime_safely",
                "ComputeGuardWatchdog",
                "pytest",
            ):
                self.assertIn(req, code_txt, f"Missing {req!r} in {name}")

        # NB14 passes --max-wall-minutes 85 and NB15 resolves both Critic v1.0 & teacher harvest in Cell 1
        nb14 = json.loads((nb_dir / "14_multi_teacher_32b_harvest_l4.ipynb").read_text(encoding="utf-8"))
        nb14_code = "\n".join("".join(c["source"]) for c in nb14["cells"] if c["cell_type"] == "code")
        self.assertIn("MAX_WALL_MINUTES = 85", nb14_code)
        self.assertIn("src.multi_teacher_harvest", nb14_code)

        nb15 = json.loads((nb_dir / "15_critic_v2_diamond_and_ext250_gguf_l4.ipynb").read_text(encoding="utf-8"))
        nb15_cell1 = "".join(nb15["cells"][2]["source"])
        self.assertIn("find_first_existing(CRITIC_V1_0_ADAPTER_REL, is_dir=True)", nb15_cell1)
        self.assertIn("TEACHER_HARVEST_ROLE_A_CANDIDATES", nb15_cell1)

    def test_big_boy_nb17_and_nb17a_gguf_safety_and_contracts(self) -> None:
        nb_dir = PROJECT_ROOT / "notebooks"

        # 17a: Standalone Champion Critic v1.0 GGUF Exporter
        p17a = nb_dir / "17a_export_critic_v1_gguf_l4.ipynb"
        self.assertTrue(p17a.is_file(), f"Missing {p17a}")
        nb17a = json.loads(p17a.read_text(encoding="utf-8"))
        self.assertEqual(nb17a.get("nbformat"), 4)
        md17a = "\n".join("".join(c["source"]) for c in nb17a["cells"] if c["cell_type"] == "markdown")
        self.assertNotIn("![", md17a)
        code17a_parts = []
        for idx, c in enumerate(nb17a["cells"]):
            if c["cell_type"] == "code":
                src = "".join(c["source"])
                ast.parse(src, filename=f"{p17a.name}#cell{idx}")
                code17a_parts.append(src)
        code17a = "\n".join(code17a_parts)
        for req in (
            "OBSERVED_CU_PER_HR = 2.8",
            "MAX_WALL_HOURS = 0.5",
            "MAX_CU_BUDGET = 1.5",
            'HF_ADAPTER_REPO_ID = "EvaRnimtb/Qwen3-8B-RSI-Critic-v1"',
            "snapshot_download",
            "save_pretrained_gguf",
            '"q4_k_m"',
            '"q8_0"',
            "gguf_manifest.sha256",
            "HF_TOKEN",
            "[READY_FOR_DOWNLOAD]",
            "DOWNLOAD_WAIT_SEC = 720",
            "AUTO_UNASSIGN = True",
            "unassign_runtime_safely",
            "finally:",
        ):
            self.assertIn(req, code17a, f"Missing {req!r} in {p17a.name}")
        self.assertNotIn("drive.mount(", code17a)

        # 17: THE BIG BOY Qwen3-32B-RSI-Critic-v1 (H100 / A100)
        p17 = nb_dir / "17_qwen3_32b_big_boy_critic_h100_a100.ipynb"
        self.assertTrue(p17.is_file(), f"Missing {p17}")
        nb17 = json.loads(p17.read_text(encoding="utf-8"))
        self.assertEqual(nb17.get("nbformat"), 4)
        md17 = "\n".join("".join(c["source"]) for c in nb17["cells"] if c["cell_type"] == "markdown")
        self.assertNotIn("![", md17)
        code17_parts = []
        for idx, c in enumerate(nb17["cells"]):
            if c["cell_type"] == "code":
                src = "".join(c["source"])
                ast.parse(src, filename=f"{p17.name}#cell{idx}")
                code17_parts.append(src)
        code17 = "\n".join(code17_parts)
        for req in (
            "OBSERVED_CU_PER_HR = 11.0",
            "MAX_WALL_HOURS = 2.5",
            "MAX_CU_BUDGET = 28.0",
            "MIN_VRAM_MIB = 38000",
            "EVAL_BATCH_SIZE = 8 if vram_mib >= 75000 else 4",
            "/content/colab_nb17_bundle.tar.gz",
            "USE_DRIVE = False",
            "eval_external_250_manifest.sha256",
            "src.critic_v1_1_dataset",
            "--skip-v1-1-synthetic",
            "configs/big_boy_32b_sft_role_a.yaml",
            "configs/big_boy_32b_dpo_role_a.yaml",
            "src.train_sft_rlvr",
            "src.eval_path_a_bakeoff",
            "--critic-32b-sft-adapter",
            "--critic-32b-dpo-adapter",
            "--reuse-critic-pred",
            "qwen3_32b_arm1",
            "lora_rsi_critic_32b_sft",
            "lora_rsi_critic_32b_dpo",
            "winner_selection.json",
            "strict_json_validity_rate",
            "/content/nb17_big_boy_32b_reports.tar.gz",
            "/content/nb17_big_boy_32b_adapter.tar.gz",
            "DOWNLOAD_WAIT_SEC = 720",
            "AUTO_UNASSIGN = True",
            "unassign_runtime_safely",
            "ComputeGuardWatchdog",
            "pytest",
            "finally:",
        ):
            self.assertIn(req, code17, f"Missing {req!r} in {p17.name}")
        for banned in ("m3_8gb", "mlx-lm", "mlx_lm"):
            self.assertNotIn(banned, code17a.lower())
            self.assertNotIn(banned, code17.lower())


if __name__ == "__main__":
    unittest.main()
