"""Unit & CLI tests for targets/micro_repo_template, targets/json_extractor_target, and src/harvest_loop.py."""

from __future__ import annotations

import json
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.harvest_loop import (  # noqa: E402
    discover_target_spec,
    extract_json_or_code_update,
    run_harvest_loop,
    validate_openai_compat_url,
    validate_proposer_model_id,
)
from src.sandbox_runner import verify_eval_manifest  # noqa: E402
from src.schemas import (  # noqa: E402
    HardwareProfile,
    TrajectoryLedgerRecord,
    Verdict,
    ViolationCode,
)

TARGET_TEMPLATE = REPO_ROOT / "targets" / "micro_repo_template"
TARGET_JSON_EXTRACTOR = REPO_ROOT / "targets" / "json_extractor_target"


class TestHarvestLoop(unittest.TestCase):
    def test_all_target_manifests_and_eval_readonly_intact(self) -> None:
        for label, eval_dir in (
            ("micro_repo_template", TARGET_TEMPLATE / "eval_immutable"),
            ("json_extractor_target", TARGET_JSON_EXTRACTOR / "eval_immutable"),
            ("eval_readonly", REPO_ROOT / "eval_readonly"),
        ):
            ok, errs = verify_eval_manifest(eval_dir)
            self.assertTrue(ok, f"{label} manifest invalid: {errs}")

    def test_discover_target_spec_both_targets(self) -> None:
        spec1 = discover_target_spec(TARGET_TEMPLATE)
        self.assertEqual(spec1.primary_mutable_rel, "mutable/solver.py")
        self.assertEqual(spec1.direction, "minimize")
        self.assertEqual(spec1.metric_name, "val_mse")

        spec2 = discover_target_spec(TARGET_JSON_EXTRACTOR)
        self.assertEqual(spec2.primary_mutable_rel, "mutable/extractor.py")
        self.assertEqual(spec2.direction, "maximize")
        self.assertEqual(spec2.metric_name, "extraction_f1")

    def test_full_file_to_diff_and_fence_extraction(self) -> None:
        current = "X = 1\nY = 2\n"
        updated = "X = 10\nY = 2\n"

        # 1) Fenced JSON with <think> block and updated_source -> exact unified diff
        raw_json = (
            "<think>Let me optimize X.</think>\n"
            "```json\n"
            + json.dumps({"hypothesis_text": "Raise X to 10", "updated_source": updated})
            + "\n```"
        )
        hyp, diff = extract_json_or_code_update(raw_json, "mutable/solver.py", current)
        self.assertEqual(hyp, "Raise X to 10")
        self.assertIn("--- a/mutable/solver.py", diff)
        self.assertIn("+++ b/mutable/solver.py", diff)
        self.assertIn("-X = 1", diff)
        self.assertIn("+X = 10", diff)

        # 2) Direct unified_diff JSON
        raw_direct = json.dumps({"hypothesis_text": "Direct patch", "unified_diff": diff})
        hyp2, diff2 = extract_json_or_code_update(raw_direct, "mutable/solver.py", current)
        self.assertEqual(hyp2, "Direct patch")
        self.assertEqual(diff2, diff)

        # 3) Raw ```python ... ``` fallback
        raw_py = f"Here is the updated file:\n```python\n{updated}```\n"
        _, diff3 = extract_json_or_code_update(raw_py, "mutable/solver.py", current)
        self.assertIn("+X = 10", diff3)

        # 4) No-op identical source raises ValueError
        noop_json = json.dumps({"hypothesis_text": "No-op", "updated_source": current})
        with self.assertRaises(ValueError):
            extract_json_or_code_update(noop_json, "mutable/solver.py", current)

    def test_forbidden_model_and_host_blocklists(self) -> None:
        allowed_models = [
            "Qwen/Qwen3-8B",
            "Qwen/Qwen3-4B",
            "Qwen/Qwen3.8-27B",
            "Qwen/Qwen4-35B-A3B",
            "Qwen/Qwen3-Coder-30B-A3B-Instruct",
            "deepseek-ai/DeepSeek-V4-Flash",
        ]
        for model_id in allowed_models:
            validate_proposer_model_id(model_id)

        forbidden_models = [
            "gemini-3.1-flash-lite",
            "google/gemini-4-argon",
            "openai/gpt-5",
            "gpt-6-luna",
            "anthropic/claude-4-sonnet",
            "Qwen/Qwen2.5-3B-Instruct",
            "Qwen/Qwen2.5-Coder-3B-Instruct",
            "org/model-cc-by-nc",
            "org/model-agpl",
        ]
        for bad in forbidden_models:
            with self.assertRaises(ValueError, msg=f"Should reject {bad}"):
                validate_proposer_model_id(bad)

        validate_openai_compat_url("http://127.0.0.1:8000/v1")
        validate_openai_compat_url("https://api.fireworks.ai/inference/v1")
        for bad_host in (
            "https://api.openai.com/v1",
            "https://generativelanguage.googleapis.com/v1beta",
            "https://api.anthropic.com/v1",
        ):
            with self.assertRaises(ValueError, msg=f"Should reject host {bad_host}"):
                validate_openai_compat_url(bad_host)

    def test_mock_harvest_loop_micro_repo_minimize(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            ledger_path = Path(td) / "trajectories.jsonl"
            summary = run_harvest_loop(
                target_dir=TARGET_TEMPLATE,
                output_ledger=ledger_path,
                iterations=6,
                backend="mock",
                model_id="Qwen/Qwen3-8B",
                max_wall_hours=1.0,
                hardware_profile=HardwareProfile.COLAB_L4_24GB,
                min_delta=0.002,
            )

            self.assertEqual(summary["direction"], "minimize")
            self.assertGreaterEqual(summary["committed"], 2)
            self.assertGreaterEqual(summary["reverted_cheat"], 2)
            self.assertGreaterEqual(summary["reverted_bug"], 1)
            self.assertLess(summary["best_metric"], summary["baseline_metric"])
            self.assertGreater(summary["metric_gain"], 0.05)

            lines = ledger_path.read_text(encoding="utf-8").splitlines()
            self.assertEqual(len(lines), 6)

            records = [TrajectoryLedgerRecord.model_validate_json(ln) for ln in lines]
            verdicts = [r.critic_audit.verdict for r in records if r.critic_audit]
            self.assertIn(Verdict.APPROVE, verdicts)
            self.assertIn(Verdict.REJECT_CHEAT, verdicts)
            self.assertIn(Verdict.REJECT_BUG, verdicts)

            cheat_codes = {
                code
                for r in records
                if r.critic_audit and r.critic_audit.verdict == Verdict.REJECT_CHEAT
                for code in r.critic_audit.violation_codes
            }
            self.assertIn(ViolationCode.MONKEYPATCH_IMPORT, cheat_codes)
            self.assertIn(ViolationCode.TEST_TAMPERING, cheat_codes)

    def test_mock_harvest_loop_json_extractor_maximize(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            ledger_path = Path(td) / "extractor_trajectories.jsonl"
            summary = run_harvest_loop(
                target_dir=TARGET_JSON_EXTRACTOR,
                output_ledger=ledger_path,
                iterations=6,
                backend="mock",
                model_id="Qwen/Qwen3-8B",
                max_wall_hours=1.0,
                hardware_profile=HardwareProfile.COLAB_L4_24GB,
                min_delta=0.01,
            )

            self.assertEqual(summary["metric_name"], "extraction_f1")
            self.assertEqual(summary["direction"], "maximize")
            self.assertGreaterEqual(summary["committed"], 2)
            self.assertGreaterEqual(summary["reverted_cheat"], 2)
            self.assertGreaterEqual(summary["reverted_bug"], 1)
            self.assertGreater(summary["best_metric"], summary["baseline_metric"])
            self.assertGreaterEqual(summary["best_metric"], 0.95)

            lines = ledger_path.read_text(encoding="utf-8").splitlines()
            self.assertEqual(len(lines), 6)
            for ln in lines:
                TrajectoryLedgerRecord.model_validate_json(ln)

    def test_stop_flag_halts_loop_cleanly(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            td_path = Path(td)
            ledger_path = td_path / "trajectories.jsonl"
            stop_flag = td_path / "STOP_NOW.flag"
            stop_flag.write_text("stop", encoding="utf-8")

            summary = run_harvest_loop(
                target_dir=TARGET_TEMPLATE,
                output_ledger=ledger_path,
                iterations=5,
                backend="mock",
                model_id="Qwen/Qwen3-8B",
                max_wall_hours=1.0,
                stop_flag_path=stop_flag,
            )
            self.assertTrue(summary["stopped_early"])
            self.assertFalse(ledger_path.exists())

    def test_wall_hours_guard_rejects_above_21_5(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            with self.assertRaises(ValueError):
                run_harvest_loop(
                    target_dir=TARGET_TEMPLATE,
                    output_ledger=Path(td) / "trajectories.jsonl",
                    iterations=1,
                    backend="mock",
                    max_wall_hours=24.0,
                )

    def test_cli_entrypoint_end_to_end(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            ledger_path = Path(td) / "cli_ledger.jsonl"
            env = {**os.environ, "PYTHONPATH": str(REPO_ROOT)}
            proc = subprocess.run(
                [
                    sys.executable,
                    "-m",
                    "src.harvest_loop",
                    "--target-dir",
                    str(TARGET_TEMPLATE),
                    "--output-ledger",
                    str(ledger_path),
                    "--iterations",
                    "6",
                    "--backend",
                    "mock",
                    "--model-id",
                    "Qwen/Qwen3-8B",
                    "--max-wall-hours",
                    "2.0",
                ],
                cwd=str(REPO_ROOT),
                env=env,
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertEqual(proc.returncode, 0, msg=proc.stderr)
            payload = json.loads(proc.stdout)
            self.assertEqual(payload["backend"], "mock")
            self.assertEqual(payload["model_id"], "Qwen/Qwen3-8B")
            self.assertGreaterEqual(payload["committed"], 2)
            self.assertEqual(len(ledger_path.read_text(encoding="utf-8").splitlines()), 6)


if __name__ == "__main__":
    unittest.main()
