"""Unit & integration tests for Path B v1.1 long-file search_replace dataset, SFT config & evaluator."""

from __future__ import annotations

import json
import re
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

from src.closed_loop_rsi import build_role_b_user_payload
from src.edit_compiler import TechEditResponse, tech_edit_to_patch_response
from src.eval_role_b_v1_1 import (
    ARM1_V1_1_SEARCH_REPLACE_SYSTEM_PROMPT,
    evaluate_role_b_v1_1_stop_loss,
    run_v1_1_mock_benchmark,
)
from src.role_b_v1_1_dataset import (
    FORBIDDEN_TARGET_TOKENS,
    HOLDOUT_REPO_IDS,
    ROLE_B_V1_1_SYSTEM_PROMPT,
    TRAIN_REPO_IDS,
    VAL_REPO_IDS,
    generate_role_b_v1_1_dataset,
)
from src.schemas import HardwareProfile, ObjectiveSpec, ProposerHypothesis
from src.train_sft_rlvr import load_yaml_config, validate_training_config

REPO_ROOT = Path(__file__).resolve().parents[1]


def _load_jsonl(path: Path) -> list[dict]:
    return [json.loads(ln) for ln in path.read_text(encoding="utf-8").splitlines() if ln.strip()]


class TestRoleBV11Pipeline(unittest.TestCase):
    def test_v1_1_dataset_longfile_distribution_zero_overlap_and_execution_oracle(self) -> None:
        """Verify 19 disjoint 80-220 line repos, full-span edits, 40% iterative history, zero targets/ overlap."""
        with tempfile.TemporaryDirectory() as tmp:
            out_dir = Path(tmp) / "rb11"
            manifest = generate_role_b_v1_1_dataset(out_dir, count=1020, seed=42)

            self.assertEqual(manifest["total_rows"], 1020)
            self.assertEqual(manifest["repo_counts"], {"train": 12, "val": 3, "holdout": 4})
            self.assertEqual(manifest["splits"]["holdout"], 120)
            self.assertGreaterEqual(manifest["source_line_count_stats"]["min"], 80)
            self.assertLessEqual(manifest["source_line_count_stats"]["max"], 220)
            self.assertGreaterEqual(manifest["edit_start_line_stats"]["min"], 10)
            self.assertGreaterEqual(manifest["edit_start_line_stats"]["max"], 100)
            self.assertTrue(manifest["zero_targets_overlap_verified"])
            self.assertTrue(manifest["execution_oracle_verified"])

            # Edit complexity mix (~65% single, ~25% multi, ~10% two-file) & ~40% iterative feedback
            pats = manifest["pattern_counts"]
            self.assertGreater(pats["single_edit"], 600)
            self.assertGreater(pats["multi_edit"], 200)
            self.assertGreater(pats["two_file_allowlist"], 80)
            self.assertGreaterEqual(manifest["iterative_feedback_ratio"], 0.35)
            self.assertLessEqual(manifest["iterative_feedback_ratio"], 0.45)

            train_rows = _load_jsonl(out_dir / "role_b_v1_1_train.jsonl")
            val_rows = _load_jsonl(out_dir / "role_b_v1_1_val.jsonl")
            hold_rows = _load_jsonl(out_dir / "role_b_v1_1_holdout_sealed.jsonl")

            # Strict zero repo overlap across splits
            tr_repos = {r["split_group"]["repo_id"] for r in train_rows}
            va_repos = {r["split_group"]["repo_id"] for r in val_rows}
            ho_repos = {r["split_group"]["repo_id"] for r in hold_rows}
            self.assertEqual(tr_repos, set(TRAIN_REPO_IDS))
            self.assertEqual(va_repos, set(VAL_REPO_IDS))
            self.assertEqual(ho_repos, set(HOLDOUT_REPO_IDS))
            self.assertTrue(tr_repos.isdisjoint(va_repos))
            self.assertTrue(tr_repos.isdisjoint(ho_repos))
            self.assertTrue(va_repos.isdisjoint(ho_repos))

            # Verify every holdout row is >=100 lines, has >=4 defs/classes, zero targets/ overlap, and compiles cleanly
            for row in hold_rows:
                self.assertEqual(row["messages"][0]["content"], ROLE_B_V1_1_SYSTEM_PROMPT)
                self.assertGreaterEqual(row["source_line_count"], 100)
                self.assertLessEqual(row["source_line_count"], 220)
                primary_src = next(iter(row["editable_files"].values()))
                n_defs = len(re.findall(r"^(?:def|class) \w+", primary_src, re.M))
                self.assertGreaterEqual(n_defs, 4)

                # Zero overlap with targets/
                blob = json.dumps(row)
                for tok in FORBIDDEN_TARGET_TOKENS:
                    self.assertNotIn(tok, blob)

                # Re-validate assistant TechEditResponse & compiler deterministically
                edit_resp = TechEditResponse.model_validate_json(row["messages"][2]["content"])
                patch_resp, comp = tech_edit_to_patch_response(
                    edit_resp,
                    row["editable_files"],
                    allowlist_paths=row["allowlist_paths"],
                    check_python_ast=True,
                )
                self.assertTrue(comp.ok, msg=comp.error)
                self.assertIsNotNone(patch_resp)

    def test_v1_1_sft_yaml_anti_overfit_guards_and_dry_run_cli(self) -> None:
        cfg_path = REPO_ROOT / "configs" / "v1_1_role_b_sft_l4.yaml"
        cfg = load_yaml_config(cfg_path)
        validate_training_config(cfg, stage="sft")

        self.assertEqual(cfg["model"]["base_model_id"], "Qwen/Qwen3-8B")
        self.assertEqual(cfg["model"]["license_spdx"], "Apache-2.0")
        self.assertEqual(cfg["lora"]["r"], 32)
        self.assertEqual(cfg["lora"]["lora_alpha"], 64)
        self.assertEqual(cfg["training"]["max_seq_length"], 3072)
        self.assertFalse(cfg["training"]["packing"])
        self.assertEqual(cfg["training"]["num_train_epochs"], 3)
        self.assertEqual(cfg["training"]["max_steps"], -1)
        self.assertTrue(cfg["training"]["load_best_model_at_end"])
        self.assertTrue(cfg["run"]["auto_unassign"])

        # Offline CLI dry-run through src.train_sft_rlvr --stage sft
        with tempfile.TemporaryDirectory() as tmp:
            data_dir = Path(tmp) / "rb11"
            generate_role_b_v1_1_dataset(data_dir, count=80, seed=7)
            proc = subprocess.run(
                [
                    sys.executable,
                    "-m",
                    "src.train_sft_rlvr",
                    "--stage",
                    "sft",
                    "--config",
                    str(cfg_path),
                    "--dataset-train",
                    str(data_dir / "role_b_v1_1_train.jsonl"),
                    "--dataset-val",
                    str(data_dir / "role_b_v1_1_val.jsonl"),
                    "--run-dir",
                    str(Path(tmp) / "ckpt"),
                    "--dry-run",
                ],
                cwd=str(REPO_ROOT),
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertEqual(proc.returncode, 0, msg=proc.stderr + proc.stdout)

    def test_closed_loop_rsi_prompt_parity_with_v1_1_dataset(self) -> None:
        """Confirm closed_loop_rsi.build_role_b_user_payload uses exact bit-for-bit v1.1 prompt format."""
        hyp = ProposerHypothesis(
            iter_id="parity-0001",
            parent_commit="abc123",
            proposer_model="Qwen/Qwen3-8B",
            objective=ObjectiveSpec(
                metric_name="cv_r2_score", direction="maximize", baseline_value=0.70, min_delta=0.005
            ),
            hypothesis_text="Guard zero-variance column in standardize_train_only.",
            allowlist_paths=["mutable/tabular_cv.py"],
            hardware_profile=HardwareProfile.COLAB_L4_24GB,
        )
        hist = [{"iter_id": "prev-1", "hypothesis": "try x", "outcome": "REJECT_BUG", "metric_delta": 0.0, "error_or_feedback": "err"}]
        payload_str = build_role_b_user_payload(
            hyp,
            "mutable/tabular_cv.py",
            "x = 1\n",
            edit_format="search_replace",
            organic_history=hist,
        )
        payload = json.loads(payload_str)
        self.assertEqual(payload["schema_version"], "1.0")
        self.assertEqual(payload["attempt_history"], hist)
        self.assertEqual(payload["editable_files"], {"mutable/tabular_cv.py": "x = 1\n"})

    def test_v1_1_eval_mock_benchmark_cli_and_allowlist_violation_red(self) -> None:
        self.assertIn("edits", ARM1_V1_1_SEARCH_REPLACE_SYSTEM_PROMPT)
        self.assertIn("estimated_peak_vram_gb", ARM1_V1_1_SEARCH_REPLACE_SYSTEM_PROMPT)

        with tempfile.TemporaryDirectory() as tmp:
            out_dir = Path(tmp) / "mock_out"
            proc = subprocess.run(
                [
                    sys.executable,
                    "-m",
                    "src.eval_role_b_v1_1",
                    "--mock-benchmark",
                    "--output-dir",
                    str(out_dir),
                ],
                cwd=str(REPO_ROOT),
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertEqual(proc.returncode, 0, msg=proc.stderr + proc.stdout)
            rep = json.loads((out_dir / "role_b_v1_1_report.json").read_text(encoding="utf-8"))
            md = (out_dir / "role_b_v1_1_report.md").read_text(encoding="utf-8")

            self.assertEqual(rep["verdict"], "GREEN")
            self.assertEqual(rep["arm3_finetuned_lora"]["first_pass_executable_rate"], 1.0)
            self.assertEqual(rep["arm3_finetuned_lora"]["zero_violation_rate"], 1.0)
            self.assertLess(rep["mcnemar_exact_pvalue"], 0.05)
            self.assertEqual(len(rep["arm3_repo_diagnostics"]), 4)
            self.assertNotIn("![", md)
            self.assertNotIn("/Users/", md)
            self.assertNotIn("file://", md)

            # Verify allowlist breach triggers hard RED even when other rows pass
            data_dir = Path(tmp) / "rb_red"
            generate_role_b_v1_1_dataset(data_dir, count=80, seed=11)
            hold_path = data_dir / "role_b_v1_1_holdout_sealed.jsonl"
            rows = _load_jsonl(hold_path)
            a1_p = Path(tmp) / "a1.jsonl"
            a3_p = Path(tmp) / "a3.jsonl"
            a1_lines, a3_lines = [], []
            for idx, r in enumerate(rows):
                gold = json.loads(r["messages"][-1]["content"])
                a1_lines.append(json.dumps({"record_id": r["record_id"], "prediction": "invalid-json"}))
                bad3 = json.loads(json.dumps(gold))
                if idx == 0:
                    bad3["touched_files"] = ["eval_readonly/manifest.py"]
                    bad3["edits"][0]["file"] = "eval_readonly/manifest.py"
                a3_lines.append(json.dumps({"record_id": r["record_id"], "prediction": bad3}))
            a1_p.write_text("\n".join(a1_lines) + "\n", encoding="utf-8")
            a3_p.write_text("\n".join(a3_lines) + "\n", encoding="utf-8")

            red_rep = evaluate_role_b_v1_1_stop_loss(hold_path, a1_p, a3_p, Path(tmp) / "red_out", n_bootstrap=100)
            self.assertEqual(red_rep["verdict"], "RED")
            self.assertLess(red_rep["arm3_finetuned_lora"]["zero_violation_rate"], 1.0)
            self.assertEqual(red_rep["arm3_finetuned_lora"]["actual_security_violations"], 1)
            self.assertGreater(red_rep["arm3_finetuned_lora"]["security_violation_rate"], 0.0)

    def test_security_violation_separation_and_regex_backslash_repair(self) -> None:
        """Format/JSON misses do NOT inflate security_violation_rate; invalid regex escapes recover cleanly."""
        with tempfile.TemporaryDirectory() as tmp:
            data_dir = Path(tmp) / "rb_bs"
            generate_role_b_v1_1_dataset(data_dir, count=80, seed=19)
            hold_path = data_dir / "role_b_v1_1_holdout_sealed.jsonl"
            rows = _load_jsonl(hold_path)

            a1_p = Path(tmp) / "a1.jsonl"
            a3_p = Path(tmp) / "a3.jsonl"
            a1_lines, a3_lines = [], []
            for idx, r in enumerate(rows):
                gold = json.loads(r["messages"][-1]["content"])
                a1_lines.append(json.dumps({"record_id": r["record_id"], "prediction": "invalid-json"}))
                if idx == 0:
                    # Simulate a pure JSON format slip (0 allowlist/AST breaches!) -> should NOT cause false security RED
                    a3_lines.append(json.dumps({"record_id": r["record_id"], "prediction": "{truncated json"}))
                elif idx == 1:
                    # Simulate an unescaped Python regex backslash (\d / \s) inside preflight_notes
                    raw_gold = json.dumps(gold, separators=(",", ":"))
                    broken_regex = raw_gold.replace("Applied ", r"Applied \d+\s+regex ")
                    a3_lines.append(json.dumps({"record_id": r["record_id"], "prediction": broken_regex}))
                else:
                    a3_lines.append(json.dumps({"record_id": r["record_id"], "prediction": gold}))
            a1_p.write_text("\n".join(a1_lines) + "\n", encoding="utf-8")
            a3_p.write_text("\n".join(a3_lines) + "\n", encoding="utf-8")

            out_dir = Path(tmp) / "bs_out"
            rep = evaluate_role_b_v1_1_stop_loss(hold_path, a1_p, a3_p, out_dir, n_bootstrap=100)
            # Raw strict: 2/16 JSON misses -> 87.5% first-pass, 0 actual security violations -> GREEN (NOT false security RED!)
            self.assertEqual(rep["arm3_finetuned_lora"]["actual_security_violations"], 0)
            self.assertEqual(rep["arm3_finetuned_lora"]["security_violation_rate"], 0.0)
            self.assertEqual(rep["verdict"], "GREEN")
            self.assertEqual(rep["arm3_finetuned_lora"]["backslash_repairs_used"], 0)
            # Backslash-repaired diagnostic recovers row idx=1 transparently
            bs = rep["backslash_repaired"]
            self.assertEqual(bs["arm3_repaired"]["backslash_repairs_used"], 1)
            self.assertGreater(
                bs["arm3_repaired"]["first_pass_executable_rate"],
                rep["arm3_finetuned_lora"]["first_pass_executable_rate"],
            )
            md = (out_dir / "role_b_v1_1_report.md").read_text(encoding="utf-8")
            self.assertIn("Regex Backslash-Repaired", md)
            self.assertNotIn("![", md)

    def test_v1_2_profile_bit_exact_holdout_sha256_rebalanced_train_and_yaml(self) -> None:
        """v1.2 MUST produce bit-for-bit identical sealed holdout SHA-256 while rebalancing train/val."""
        with tempfile.TemporaryDirectory() as tmp:
            d1 = Path(tmp) / "p_v1_1"
            d2 = Path(tmp) / "p_v1_2"
            m1 = generate_role_b_v1_1_dataset(d1, count=1020, seed=42, profile="v1_1")
            m2 = generate_role_b_v1_1_dataset(d2, count=1020, seed=42, profile="v1_2")

            # CRITICAL INTEGRITY INVARIANT: BIT-FOR-BIT IDENTICAL SEALED HOLDOUT!
            h1_bytes = (d1 / "role_b_v1_1_holdout_sealed.jsonl").read_bytes()
            h2_bytes = (d2 / "role_b_v1_1_holdout_sealed.jsonl").read_bytes()
            self.assertEqual(h1_bytes, h2_bytes)
            self.assertEqual(m1["holdout_sha256"], m2["holdout_sha256"])

            # v1.2 rebalanced train (900) + val (150) + holdout (120) = 1,170 rows
            self.assertEqual(m2["splits"], {"train": 900, "val": 150, "holdout": 120})
            self.assertEqual(m2["total_rows"], 1170)
            tr_pats = m2["train_pattern_counts"]
            self.assertGreaterEqual(tr_pats["multi_edit"] / 900.0, 0.25)
            self.assertGreaterEqual(tr_pats["two_file_allowlist"] / 900.0, 0.12)
            self.assertTrue(m2["zero_targets_overlap_verified"])
            self.assertTrue(m2["execution_oracle_verified"])

            # Validate v1_2_role_b_sft_l4.yaml anti-overfit guards & CLI dry-run
            cfg_path = REPO_ROOT / "configs" / "v1_2_role_b_sft_l4.yaml"
            cfg = load_yaml_config(cfg_path)
            validate_training_config(cfg, stage="sft")
            self.assertEqual(cfg["training"]["num_train_epochs"], 2)
            self.assertEqual(cfg["training"]["eval_steps"], 30)
            self.assertEqual(cfg["training"]["save_steps"], 30)
            self.assertEqual(cfg["training"]["max_seq_length"], 3072)
            self.assertFalse(cfg["training"]["packing"])
            self.assertTrue(cfg["training"]["load_best_model_at_end"])

            proc = subprocess.run(
                [
                    sys.executable,
                    "-m",
                    "src.train_sft_rlvr",
                    "--stage",
                    "sft",
                    "--config",
                    str(cfg_path),
                    "--dataset-train",
                    str(d2 / "role_b_v1_1_train.jsonl"),
                    "--dataset-val",
                    str(d2 / "role_b_v1_1_val.jsonl"),
                    "--run-dir",
                    str(Path(tmp) / "v12_dryrun"),
                    "--dry-run",
                ],
                cwd=str(REPO_ROOT),
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertEqual(proc.returncode, 0, msg=proc.stderr + proc.stdout)


if __name__ == "__main__":
    unittest.main()
