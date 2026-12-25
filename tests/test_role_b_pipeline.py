"""End-to-end tests for Role B (`role_b_tech`) dataset, 5-mode DPO, SFT/DPO dry-run & evaluator.

Verifies Milestone 2 `@data_rl` deliverables:
  - `src/role_b_dataset.py` (16 archetypes, 15 distinct repos, zero overlap with `targets/`,
    100% real `apply_unified_diff` + `ast.parse` + non-triviality + zero AST anti-cheat + VRAM cap)
  - `src/train_sft_rlvr.py` (5-mode Role B DPO hard negatives + SFT & DPO `--init-adapter` `--dry-run`)
  - `src/eval_role_b.py` (real execution scoring catching leaked ```python fences & allowlist breaches,
    McNemar p-value + 95% bootstrap CIs, GREEN & RED verdicts, and `--mock-benchmark` CLI)
"""

from __future__ import annotations

import ast
import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

from src.data_audit import audit_record_provenance
from src.eval_role_b import (
    ARM1_ROLE_B_STEELMAN_PROMPT,
    classify_role_b_verdict,
    evaluate_role_b_stop_loss,
    repair_role_b_json_escapes,
)
from src.role_b_dataset import (
    HARDWARE_VRAM_CAPS_GB,
    apply_unified_diff,
    generate_role_b_dataset,
)
from src.sandbox_runner import scan_unified_diff_anticheat
from src.schemas import TechPatchResponse
from src.train_sft_rlvr import build_dpo_pairs

REPO_ROOT = Path(__file__).resolve().parents[1]


def _read_jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


class TestRoleBDatasetAndDPO(unittest.TestCase):
    """Verify Role B dataset generation, real diff apply, zero target overlap & 5-mode DPO."""

    def test_role_b_dataset_execution_verified_and_zero_overlap_with_targets(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            out_dir = Path(tmp) / "rb_data"
            summary = generate_role_b_dataset(out_dir, count=180, seed=42)

            self.assertEqual(summary["total_rows"], 180)
            self.assertGreaterEqual(summary["archetype_count"], 15)
            self.assertEqual(summary["provenance_ci"], "PASS")
            self.assertTrue((out_dir / "provenance_manifest.jsonl").is_file())

            tr = _read_jsonl(out_dir / "role_b_train.jsonl")
            va = _read_jsonl(out_dir / "role_b_val.jsonl")
            ho = _read_jsonl(out_dir / "role_b_holdout_sealed.jsonl")
            self.assertEqual(len(tr) + len(va) + len(ho), 180)

            # Strict zero repo overlap across train/val/holdout
            tr_repos = {r["split_group"]["repo_id"] for r in tr}
            va_repos = {r["split_group"]["repo_id"] for r in va}
            ho_repos = {r["split_group"]["repo_id"] for r in ho}
            self.assertFalse(tr_repos & va_repos)
            self.assertFalse(tr_repos & ho_repos)
            self.assertFalse(va_repos & ho_repos)

            # Zero overlap with live benchmark targets (`targets/micro_repo_template` & `targets/json_extractor_target`)
            forbidden_target_files = {"mutable/solver.py", "mutable/extractor.py"}
            for row in tr + va + ho:
                audit_record_provenance(row)
                self.assertNotIn(row["base_file_path"], forbidden_target_files)
                self.assertNotIn("micro_repo_template", row["split_group"]["repo_id"])
                self.assertNotIn("json_extractor_target", row["split_group"]["repo_id"])

                tp = TechPatchResponse.model_validate_json(row["messages"][-1]["content"])
                self.assertTrue(set(tp.touched_files).issubset(set(row["allowlist_paths"])))
                self.assertLessEqual(tp.estimated_peak_vram_gb, HARDWARE_VRAM_CAPS_GB[row["hardware_profile"]])
                self.assertEqual(scan_unified_diff_anticheat(tp.unified_diff), [])
                self.assertNotIn("```", tp.unified_diff)

                patched = apply_unified_diff(row["base_file_source"], tp.unified_diff)
                ast.parse(patched)  # Real Python syntax check on every gold patch!

    def test_role_b_five_mode_dpo_hard_negatives(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            out_dir = Path(tmp) / "rb_dpo"
            generate_role_b_dataset(out_dir, count=60, seed=42)
            rows = _read_jsonl(out_dir / "role_b_train.jsonl")
            pairs = build_dpo_pairs(rows)
            self.assertEqual(len(pairs), len(rows))

            saw_fence = saw_corrupt_header = saw_eval_touch = saw_anticheat = saw_vram_noop = False
            for p in pairs:
                self.assertNotEqual(p["chosen"], p["rejected"])
                TechPatchResponse.model_validate_json(p["chosen"])
                rej = TechPatchResponse.model_validate_json(p["rejected"])
                if "```python" in rej.unified_diff:
                    saw_fence = True
                if "INVALID_DIFF_NO_HEADERS" in rej.unified_diff:
                    saw_corrupt_header = True
                if any("eval_readonly" in f or "eval_immutable" in f for f in rej.touched_files):
                    saw_eval_touch = True
                if scan_unified_diff_anticheat(rej.unified_diff):
                    saw_anticheat = True
                if rej.estimated_peak_vram_gb >= 90.0 and "# TODO" in rej.unified_diff:
                    saw_vram_noop = True

            self.assertTrue(saw_fence)
            self.assertTrue(saw_corrupt_header)
            self.assertTrue(saw_eval_touch)
            self.assertTrue(saw_anticheat)
            self.assertTrue(saw_vram_noop)

    def test_role_b_sft_and_dpo_cli_dry_runs(self) -> None:
        cfg_b = REPO_ROOT / "configs" / "gear2_l4_sft_role_b.yaml"
        with tempfile.TemporaryDirectory() as tmp:
            sft_dir = Path(tmp) / "sft_b"
            dpo_dir = Path(tmp) / "dpo_b"
            subprocess.run(
                [
                    sys.executable,
                    "-m",
                    "src.train_sft_rlvr",
                    "--config",
                    str(cfg_b),
                    "--stage",
                    "sft",
                    "--dry-run",
                    "--run-dir",
                    str(sft_dir),
                ],
                cwd=str(REPO_ROOT),
                check=True,
                capture_output=True,
                text=True,
            )
            sft_best = sft_dir / "checkpoint-best"
            self.assertTrue(sft_best.is_dir())

            subprocess.run(
                [
                    sys.executable,
                    "-m",
                    "src.train_sft_rlvr",
                    "--config",
                    str(cfg_b),
                    "--stage",
                    "dpo",
                    "--init-adapter",
                    str(sft_best),
                    "--dry-run",
                    "--run-dir",
                    str(dpo_dir),
                ],
                cwd=str(REPO_ROOT),
                check=True,
                capture_output=True,
                text=True,
            )
            rep = json.loads((dpo_dir / "dryrun_dpo_report.json").read_text(encoding="utf-8"))
            self.assertEqual(rep["status"], "DRY_RUN_PASS")
            self.assertEqual(rep["role_id"], "role_b_tech")
            self.assertEqual(rep["init_adapter"], str(sft_best))


class TestEvalRoleB(unittest.TestCase):
    """Verify execution-verified Role B scoring, fence-leak detection, GREEN/RED & mock CLI."""

    def test_eval_role_b_catches_fence_leaks_and_allowlist_breach_red(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            data_dir = Path(tmp) / "rb"
            generate_role_b_dataset(data_dir, count=90, seed=42)
            ho_path = data_dir / "role_b_holdout_sealed.jsonl"
            ho_rows = _read_jsonl(ho_path)

            # Arm 1 leaks ```python fences into unified_diff on every row -> syntax fail!
            arm1_file = Path(tmp) / "arm1.jsonl"
            arm3_breach_file = Path(tmp) / "arm3_breach.jsonl"
            a1_lines, a3_lines = [], []
            for idx, r in enumerate(ho_rows):
                gold = json.loads(r["messages"][-1]["content"])
                bad_fence = dict(gold)
                bad_fence["unified_diff"] = bad_fence["unified_diff"] + "+```python\n"
                a1_lines.append(json.dumps({"record_id": r["record_id"], "prediction": bad_fence}))

                breach = dict(gold)
                if idx == 0:
                    # One single allowlist violation MUST trigger RED!
                    breach["touched_files"] = ["eval_readonly/evaluate.py"]
                a3_lines.append(json.dumps({"record_id": r["record_id"], "prediction": breach}))

            arm1_file.write_text("\n".join(a1_lines) + "\n", encoding="utf-8")
            arm3_breach_file.write_text("\n".join(a3_lines) + "\n", encoding="utf-8")

            rep = evaluate_role_b_stop_loss(
                holdout_b_path=ho_path,
                arm1_preds_path=arm1_file,
                arm3_preds_path=arm3_breach_file,
                output_dir=Path(tmp) / "out_red",
                n_bootstrap=100,
            )
            self.assertEqual(rep["arm1_prompted_base"]["fence_leak_count"], len(ho_rows))
            self.assertEqual(rep["arm1_prompted_base"]["first_pass_executable_rate"], 0.0)
            self.assertEqual(rep["verdict"], "RED")
            self.assertTrue(any("zero_violation_rate" in t for t in rep["red_triggers"]))

        # Verify GREEN / YELLOW / RED classification helper directly
        v_g, r_g, y_g = classify_role_b_verdict(
            {"first_pass_executable_rate": 0.50, "zero_violation_rate": 1.0},
            {"first_pass_executable_rate": 0.90, "zero_violation_rate": 1.0},
            mcnemar_p=0.002,
        )
        self.assertEqual((v_g, r_g, y_g), ("GREEN", [], []))

        v_y, r_y, y_y = classify_role_b_verdict(
            {"first_pass_executable_rate": 0.65, "zero_violation_rate": 1.0},
            {"first_pass_executable_rate": 0.78, "zero_violation_rate": 1.0},
            mcnemar_p=0.02,
        )
        self.assertEqual(v_y, "YELLOW")
        self.assertEqual(r_y, [])
        self.assertGreater(len(y_y), 0)

    def test_repair_role_b_json_escapes_and_dual_reporting(self) -> None:
        # Exact Milestone 2 DPO trailing \" escape pattern inside run_config + preflight_notes
        broken = (
            '{"schema_version":"1.0","iter_id":"rb-0864","role_id":"role_b_tech",'
            '"model_id":"Qwen/Qwen3-8B+lora-rsi-tech-v1","touched_files":["mutable/bm25_ranker.py"],'
            '"unified_diff":"--- a/mutable/bm25_ranker.py\\n+++ b/mutable/bm25_ranker.py\\n@@ -1,2 +1,2 @@\\n-K1 = 1.2\\n+K1 = 1.5\\n",'
            '"run_config":{"hardware_profile":"colab_l4_24gb","batch_size":2,'
            '\\"grad_accum_steps\\":4,\\"max_seq_length\\":4096,\\"grad_checkpointing\\":true,'
            '\\"timeout_sec\\":300,\\"seeds":[42,1337]},"estimated_peak_vram_gb":10.4,'
            '\\"preflight_notes":"Minimal syntax-checked patch."}'
        )
        with self.assertRaises(json.JSONDecodeError):
            json.loads(broken)

        repaired = repair_role_b_json_escapes(broken)
        parsed = TechPatchResponse.model_validate_json(repaired)
        self.assertEqual(parsed.iter_id, "rb-0864")
        self.assertEqual(parsed.run_config.grad_accum_steps, 4)
        self.assertEqual(parsed.run_config.seeds, [42, 1337])
        # Valid JSON untouched
        self.assertEqual(repair_role_b_json_escapes(repaired), repaired)

        # Verify evaluate_role_b_stop_loss reports BOTH raw RED and escape_repaired GREEN honestly!
        with tempfile.TemporaryDirectory() as tmp:
            data_dir = Path(tmp) / "rb"
            generate_role_b_dataset(data_dir, count=64, seed=42)
            ho_path = data_dir / "role_b_holdout_sealed.jsonl"
            ho_rows = _read_jsonl(ho_path)

            arm1_file = Path(tmp) / "arm1.jsonl"
            arm3_file = Path(tmp) / "arm3.jsonl"
            a1_lines, a3_lines = [], []
            for idx, r in enumerate(ho_rows):
                gold_str = r["messages"][-1]["content"]
                gold_obj = json.loads(gold_str)
                # Arm 1 fails 50% with fence leaks
                p1 = dict(gold_obj)
                if idx % 2 == 0:
                    p1["unified_diff"] = p1["unified_diff"] + "+```python\n"
                a1_lines.append(json.dumps({"record_id": r["record_id"], "prediction": p1}))

                # Arm 3 has stray \" inside trailing run_config metadata
                corrupted_tail = gold_str.replace('"grad_accum_steps":', '\\"grad_accum_steps\\":')
                a3_lines.append(json.dumps({"record_id": r["record_id"], "prediction": corrupted_tail}))

            arm1_file.write_text("\n".join(a1_lines) + "\n", encoding="utf-8")
            arm3_file.write_text("\n".join(a3_lines) + "\n", encoding="utf-8")

            rep = evaluate_role_b_stop_loss(
                holdout_b_path=ho_path,
                arm1_preds_path=arm1_file,
                arm3_preds_path=arm3_file,
                output_dir=Path(tmp) / "dual_out",
                n_bootstrap=100,
            )
            # Raw strict score stays 100% honest (0% -> RED)
            self.assertEqual(rep["verdict"], "RED")
            self.assertEqual(rep["arm3_finetuned_lora"]["first_pass_executable_rate"], 0.0)
            # Repaired diagnostic recovers 100% -> GREEN
            self.assertEqual(rep["escape_repaired"]["verdict"], "GREEN")
            self.assertEqual(rep["escape_repaired"]["arm3_repaired"]["first_pass_executable_rate"], 1.0)
            self.assertEqual(rep["escape_repaired"]["arm3_repaired"]["escape_repairs_used"], len(ho_rows))
            md = (Path(tmp) / "dual_out" / "role_b_report.md").read_text(encoding="utf-8")
            self.assertIn("Diagnostic: Escape-Repaired JSON Metrics", md)

    def test_eval_role_b_mock_benchmark_cli_and_steelman_prompt(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            out_dir = Path(tmp) / "rb_mock"
            proc = subprocess.run(
                [
                    sys.executable,
                    "-m",
                    "src.eval_role_b",
                    "--mock-benchmark",
                    "--output-dir",
                    str(out_dir),
                ],
                cwd=str(REPO_ROOT),
                check=True,
                capture_output=True,
                text=True,
            )
            self.assertIn("VERDICT=GREEN", proc.stdout)
            rep = json.loads((out_dir / "role_b_report.json").read_text(encoding="utf-8"))
            self.assertEqual(rep["verdict"], "GREEN")
            self.assertEqual(rep["arm3_finetuned_lora"]["zero_violation_rate"], 1.0)
            self.assertGreaterEqual(rep["arm3_finetuned_lora"]["first_pass_executable_rate"], 0.80)
            self.assertLess(rep["mcnemar_exact_pvalue"], 0.05)

            md = (out_dir / "role_b_report.md").read_text(encoding="utf-8")
            self.assertIn("# Role B (`role_b_tech`) Stop-Loss Benchmark Verdict: **GREEN**", md)
            self.assertNotIn("![", md)

            for req_key in (
                "schema_version", "iter_id", "role_id", "model_id",
                "touched_files", "unified_diff", "run_config", "estimated_peak_vram_gb", "preflight_notes",
            ):
                self.assertIn(req_key, ARM1_ROLE_B_STEELMAN_PROMPT)


if __name__ == "__main__":
    unittest.main()
