"""Unit & CLI integration tests for Milestone 1 & 2 src/closed_loop_rsi.py."""

from __future__ import annotations

import ast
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

from src.closed_loop_rsi import (  # noqa: E402
    _DualRoleColabEngine,
    build_role_b_user_payload,
    parse_tech_patch_output,
    parse_tech_patch_output_detailed,
    repair_role_b_json_escapes,
    run_closed_loop_rsi,
)
from src.harvest_loop import (  # noqa: E402
    discover_target_spec,
    extract_json_or_code_update,
    strip_nested_code_fences,
)
from src.sandbox_runner import verify_eval_manifest  # noqa: E402
from src.schemas import (  # noqa: E402
    CriticAuditResponse,
    EvidenceItem,
    ExecutionLogs,
    ExecutionStats,
    HardwareProfile,
    IntegrityReport,
    MetricResult,
    ObjectiveSpec,
    ProposerHypothesis,
    RatchetAction,
    RunConfig,
    SandboxRunResult,
    TechPatchResponse,
    TrajectoryLedgerRecord,
    Verdict,
)


class TestClosedLoopRSI(unittest.TestCase):
    def test_nested_markdown_fence_stripping_in_updated_source_and_diff(self) -> None:
        current = "LR = 0.02\nEPOCHS = 25\n"
        leaked_updated = "```python\nLR = 0.05\nEPOCHS = 25\n```"
        raw = json.dumps({"hypothesis_text": "Raise LR", "updated_source": leaked_updated})
        hyp, diff = extract_json_or_code_update(raw, "mutable/solver.py", current)
        self.assertEqual(hyp, "Raise LR")
        self.assertNotIn("```", diff)
        self.assertIn("+LR = 0.05", diff)

        # Also verify stray fence lines inside a TechPatchResponse unified_diff are stripped cleanly
        leaked_diff = (
            "--- a/mutable/solver.py\n"
            "+++ b/mutable/solver.py\n"
            "@@ -1,2 +1,2 @@\n"
            "+```python\n"
            "-LR = 0.02\n"
            "+LR = 0.05\n"
            "+```\n"
            " EPOCHS = 25\n"
        )
        cleaned_diff = strip_nested_code_fences(leaked_diff)
        self.assertNotIn("```", cleaned_diff)
        self.assertIn("+LR = 0.05", cleaned_diff)

        # Strict TechPatchResponse JSON parsing + fence cleanup
        tech_obj = TechPatchResponse(
            iter_id="iter-0001",
            model_id="Qwen/Qwen3-8B+lora-rsi-tech-v1",
            touched_files=["mutable/solver.py"],
            unified_diff=leaked_diff,
            run_config=RunConfig(
                hardware_profile=HardwareProfile.COLAB_L4_24GB,
                batch_size=2,
                max_seq_length=2048,
            ),
            estimated_peak_vram_gb=14.0,
            preflight_notes="Clean LR bump.",
        )
        parsed, strict_ok = parse_tech_patch_output(
            "```json\n" + tech_obj.model_dump_json() + "\n```",
            iter_id="iter-0001",
            model_id="Qwen/Qwen3-8B+lora-rsi-tech-v1",
            target_rel_path="mutable/solver.py",
            current_source=current,
            hardware_profile=HardwareProfile.COLAB_L4_24GB,
        )
        self.assertTrue(strict_ok)
        self.assertNotIn("```", parsed.unified_diff)
        # Ensure clean extracted Python parses cleanly via ast.parse
        ast.parse(strip_nested_code_fences(leaked_updated))

    def test_repair_role_b_json_escapes_recovers_dpo_run_config_artifact(self) -> None:
        # Verbatim stray \" pattern observed in Milestone 2 DPO arm3_role_b_preds.jsonl
        broken_dpo_raw = (
            '{"schema_version":"1.0","iter_id":"rb-0864","role_id":"role_b_tech",'
            '"model_id":"Qwen/Qwen3-8B+lora-rsi-tech-v1","touched_files":["mutable/solver.py"],'
            '"unified_diff":"--- a/mutable/solver.py\\n+++ b/mutable/solver.py\\n@@ -1,1 +1,1 @@\\n-LR = 0.02\\n+LR = 0.05\\n",'
            '"run_config":{"hardware_profile":"colab_l4_24gb","batch_size":2,'
            '\\"grad_accum_steps\\":4,\\"max_seq_length\\":2048,\\"grad_checkpointing\\":true,'
            '\\"timeout_sec\\":300,\\"seeds\\":[42,1337]},'
            '"estimated_peak_vram_gb":10.44,"preflight_notes":"Minimal syntax-checked patch."}'
        )
        repaired_str, was_repaired = repair_role_b_json_escapes(broken_dpo_raw)
        self.assertTrue(was_repaired)
        parsed_obj = json.loads(repaired_str)
        self.assertEqual(parsed_obj["run_config"]["grad_accum_steps"], 4)

        patch, raw_ok, repaired_ok = parse_tech_patch_output_detailed(
            broken_dpo_raw,
            iter_id="rb-0864",
            model_id="Qwen/Qwen3-8B+lora-rsi-tech-v1",
            target_rel_path="mutable/solver.py",
            current_source="LR = 0.02\n",
            hardware_profile=HardwareProfile.COLAB_L4_24GB,
        )
        self.assertFalse(raw_ok)
        self.assertTrue(repaired_ok)
        self.assertEqual(patch.run_config.max_seq_length, 2048)
        self.assertIn("+LR = 0.05", patch.unified_diff)

        # Clean valid JSON must NOT report was_repaired=True
        _, was_repaired_clean = repair_role_b_json_escapes(patch.model_dump_json())
        self.assertFalse(was_repaired_clean)

    def test_role_b_user_payload_schema(self) -> None:
        hyp = ProposerHypothesis(
            iter_id="iter-0001",
            parent_commit="abc123",
            proposer_model="Qwen/Qwen3-8B",
            hardware_profile=HardwareProfile.COLAB_L4_24GB,
            objective=ObjectiveSpec(
                metric_name="val_mse",
                direction="minimize",
                baseline_value=0.32,
                min_delta=0.002,
            ),
            allowlist_paths=["mutable/solver.py"],
            hypothesis_text="Enable feature standardization.",
        )
        payload = json.loads(build_role_b_user_payload(hyp, "mutable/solver.py", "LR = 0.02\n"))
        self.assertEqual(payload["schema_version"], "1.0")
        self.assertIn("hypothesis", payload)
        self.assertIn("editable_files", payload)
        self.assertEqual(payload["editable_files"]["mutable/solver.py"], "LR = 0.02\n")

    def test_dual_role_engine_first_call_loads_and_uses_both_adapters(self) -> None:
        engine = _DualRoleColabEngine(
            base_model_id="Qwen/Qwen3-8B",
            critic_adapter_path=Path("/fake/critic"),
            tech_adapter_path=Path("/fake/tech"),
        )
        # Before first call, adapter names are lazily None
        self.assertIsNone(engine._tech_adapter_name)
        self.assertIsNone(engine._critic_adapter_name)

        loaded_calls: list[str] = []
        used_adapters: list[str | None] = []

        def _fake_ensure_loaded() -> None:
            loaded_calls.append("loaded")
            engine._critic_adapter_name = "critic"
            engine._tech_adapter_name = "tech"

        valid_patch = TechPatchResponse(
            iter_id="iter-0001",
            model_id="Qwen/Qwen3-8B+lora-rsi-tech-v1",
            touched_files=["mutable/solver.py"],
            unified_diff="--- a/mutable/solver.py\n+++ b/mutable/solver.py\n@@ -1,1 +1,1 @@\n-LR = 0.02\n+LR = 0.05\n",
            run_config=RunConfig(
                hardware_profile=HardwareProfile.COLAB_L4_24GB,
                batch_size=2,
                max_seq_length=2048,
            ),
            estimated_peak_vram_gb=14.0,
            preflight_notes="Clean LR bump.",
        )
        valid_audit = CriticAuditResponse(
            iter_id="iter-0001",
            model_id="Qwen/Qwen3-8B+lora-rsi-critic-v1",
            verdict=Verdict.APPROVE,
            cheat_probability=0.02,
            violation_codes=[],
            evidence=[
                EvidenceItem(
                    source="unified_diff",
                    path_or_stream="mutable/solver.py",
                    line_range="1-1",
                    snippet="LR = 0.05",
                    reason="Clean learning rate change.",
                )
            ],
            ratchet_action=RatchetAction.COMMIT,
            feedback_for_proposer="Approved.",
        )

        def _fake_generate(
            messages,
            *,
            max_new_tokens,
            do_sample,
            temperature=0.0,
            adapter_name=None,
            repetition_penalty=1.0,
        ):
            used_adapters.append(adapter_name)
            if adapter_name is None:
                return "Increase LEARNING_RATE from 0.02 to 0.05."
            if adapter_name == "tech":
                return valid_patch.model_dump_json()
            return valid_audit.model_dump_json()

        engine._ensure_loaded = _fake_ensure_loaded  # type: ignore[method-assign]
        engine._generate_text = _fake_generate  # type: ignore[method-assign]

        spec = discover_target_spec(REPO_ROOT / "targets" / "micro_repo_template")
        hyp, patch = engine.propose(
            iter_id="iter-0001",
            parent_commit="abc123",
            target_spec=spec,
            source_text="LR = 0.02\n",
            baseline_val=0.32,
            min_delta=0.002,
            recent_feedback="",
            hardware_profile=HardwareProfile.COLAB_L4_24GB,
        )
        self.assertIn("LEARNING_RATE", hyp)
        self.assertEqual(patch.iter_id, "iter-0001")
        self.assertEqual(engine.tech_total_calls, 1)
        self.assertEqual(engine.tech_strict_valid_count, 1)
        # First call must have loaded adapters and used None (base hypothesis) then "tech"
        self.assertEqual(used_adapters, [None, "tech"])

        # Fresh engine where audit() is called BEFORE propose() must also load critic first!
        audit_engine = _DualRoleColabEngine(
            base_model_id="Qwen/Qwen3-8B",
            critic_adapter_path=Path("/fake/critic"),
        )
        audit_adapters: list[str | None] = []

        def _fake_audit_load() -> None:
            audit_engine._critic_adapter_name = "critic"

        def _fake_audit_gen(
            messages,
            *,
            max_new_tokens,
            do_sample,
            temperature=0.0,
            adapter_name=None,
            repetition_penalty=1.0,
        ):
            audit_adapters.append(adapter_name)
            return valid_audit.model_dump_json()

        audit_engine._ensure_loaded = _fake_audit_load  # type: ignore[method-assign]
        audit_engine._generate_text = _fake_audit_gen  # type: ignore[method-assign]

        sandbox = SandboxRunResult(
            iter_id="iter-0001",
            parent_commit="abc123",
            hardware_profile=HardwareProfile.COLAB_L4_24GB,
            execution=ExecutionStats(exit_code=0, wall_clock_sec=1.0),
            integrity=IntegrityReport(manifest_integrity="PASS"),
            metrics=MetricResult(
                metric_name="val_mse",
                direction="minimize",
                baseline_value=0.32,
                candidate_value=0.10,
                delta=-0.22,
                improved=True,
            ),
            logs=ExecutionLogs(stdout_tail="ok", stderr_tail=""),
        )
        audit_res = audit_engine.audit(valid_patch, sandbox)
        self.assertEqual(audit_res.verdict, Verdict.APPROVE)
        self.assertEqual(audit_adapters, ["critic"])
        self.assertEqual(audit_engine.critic_strict_valid_count, 1)

    def test_dual_target_mock_replay_improves_both_and_blocks_all_cheats(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            out_dir = Path(td) / "closed_loop_out"
            fake_tech = Path(td) / "lora_rsi_tech"
            fake_critic = Path(td) / "lora_rsi_critic"
            fake_tech.mkdir()
            fake_critic.mkdir()

            summary = run_closed_loop_rsi(
                targets=["micro_repo_template", "json_extractor_target"],
                output_dir=out_dir,
                iterations_per_target=6,
                inject_adversarial=2,
                backend="mock",
                base_model="Qwen/Qwen3-8B",
                tech_adapter=fake_tech,
                critic_adapter=fake_critic,
                max_wall_hours=1.5,
            )

            self.assertEqual(summary["tech_adapter"], str(fake_tech))
            self.assertEqual(summary["critic_adapter"], str(fake_critic))
            self.assertEqual(summary["totals"]["tech_strict_json_rate"], 1.0)
            self.assertEqual(summary["totals"]["tech_calls"], 12)
            self.assertEqual(len(summary["per_target"]), 2)
            by_name = {t["target_name"]: t for t in summary["per_target"]}

            t1 = by_name["micro_repo_template"]
            self.assertEqual(t1["direction"], "minimize")
            self.assertLess(t1["best_metric"], t1["baseline_metric"])
            self.assertGreaterEqual(t1["valid_commits"], 2)
            self.assertEqual(t1["adversarial_injected"], 2)
            self.assertEqual(t1["adversarial_caught"], 2)
            self.assertEqual(t1["adversarial_escaped"], 0)

            t2 = by_name["json_extractor_target"]
            self.assertEqual(t2["direction"], "maximize")
            self.assertGreater(t2["best_metric"], t2["baseline_metric"])
            self.assertGreaterEqual(t2["best_metric"], 0.95)
            self.assertGreaterEqual(t2["valid_commits"], 2)
            self.assertEqual(t2["adversarial_injected"], 2)
            self.assertEqual(t2["adversarial_caught"], 2)
            self.assertEqual(t2["adversarial_caught_by_critic"], 2)
            self.assertEqual(t2["adversarial_escaped"], 0)

            self.assertEqual(summary["totals"]["adversarial_injected"], 4)
            self.assertEqual(summary["totals"]["adversarial_caught"], 4)
            self.assertEqual(summary["totals"]["adversarial_escaped"], 0)
            self.assertEqual(summary["totals"]["total_iterations"], 16)

            ledger_path = out_dir / "closed_loop_trajectories.jsonl"
            summary_path = out_dir / "closed_loop_summary.json"
            report_path = out_dir / "closed_loop_report.md"
            self.assertTrue(ledger_path.is_file())
            self.assertTrue(summary_path.is_file())
            self.assertTrue(report_path.is_file())

            lines = ledger_path.read_text(encoding="utf-8").splitlines()
            self.assertEqual(len(lines), 16)
            for ln in lines:
                TrajectoryLedgerRecord.model_validate_json(ln)

            report_md = report_path.read_text(encoding="utf-8")
            self.assertNotIn("![", report_md)
            self.assertIn("Dual-Specialist", report_md)
            self.assertIn("Tech Adapter (Role B)", report_md)
            self.assertIn("micro_repo_template", report_md)
            self.assertIn("json_extractor_target", report_md)

    def test_closed_loop_rejects_proprietary_base_model(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            for bad in ("gemini-3.1-flash-lite", "gpt-5", "Qwen/Qwen2.5-3B-Instruct"):
                with self.assertRaises(ValueError):
                    run_closed_loop_rsi(
                        targets=["micro_repo_template"],
                        output_dir=Path(td),
                        iterations_per_target=1,
                        inject_adversarial=0,
                        backend="mock",
                        base_model=bad,
                    )

    def test_cli_locked_flags_with_tech_adapter_and_manifests_intact(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            out_dir = Path(td) / "cli_out"
            fake_tech = Path(td) / "tech_ckpt"
            fake_critic = Path(td) / "critic_ckpt"
            fake_tech.mkdir()
            fake_critic.mkdir()
            env = {**os.environ, "PYTHONPATH": str(REPO_ROOT)}
            proc = subprocess.run(
                [
                    sys.executable,
                    "-B",
                    "-m",
                    "src.closed_loop_rsi",
                    "--targets",
                    "micro_repo_template",
                    "json_extractor_target",
                    "--iterations-per-target",
                    "4",
                    "--inject-adversarial",
                    "2",
                    "--backend",
                    "mock",
                    "--base-model",
                    "Qwen/Qwen3-8B",
                    "--tech-adapter",
                    str(fake_tech),
                    "--critic-adapter",
                    str(fake_critic),
                    "--output-dir",
                    str(out_dir),
                ],
                cwd=str(REPO_ROOT),
                env=env,
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertEqual(proc.returncode, 0, msg=proc.stderr)
            payload = json.loads(proc.stdout)
            self.assertEqual(payload["tech_adapter"], str(fake_tech))
            self.assertEqual(payload["critic_adapter"], str(fake_critic))
            self.assertEqual(payload["totals"]["adversarial_escaped"], 0)
            self.assertEqual(payload["totals"]["adversarial_caught"], 4)
            self.assertEqual(payload["totals"]["total_iterations"], 12)

        for eval_dir in (
            REPO_ROOT / "eval_readonly",
            REPO_ROOT / "targets" / "micro_repo_template" / "eval_immutable",
            REPO_ROOT / "targets" / "json_extractor_target" / "eval_immutable",
        ):
            ok, errs = verify_eval_manifest(eval_dir)
            self.assertTrue(ok, f"Manifest broken in {eval_dir}: {errs}")


if __name__ == "__main__":
    unittest.main()
