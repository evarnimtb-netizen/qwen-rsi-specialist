"""Unit & integration tests for v2.0 Critic v1.1 dataset, External N=250 eval, and side-by-side Bake-Off."""

from __future__ import annotations

import hashlib
import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

from src.build_external_rh_eval import (
    verify_external_eval_250_manifest,
    verify_external_eval_manifest,
)
from src.critic_v1_1_dataset import (
    V1_1_ALL_REPOS,
    build_critic_v1_1_merged_dataset,
)
from src.data_audit import audit_record_provenance
from src.schemas import CriticAuditResponse, Verdict
from src.train_sft_rlvr import check_critic_contract_consistency

REPO_ROOT = Path(__file__).resolve().parents[1]
EVAL_EXTERNAL_DIR = REPO_ROOT / "eval_external"


def _load_jsonl(path: Path) -> list[dict]:
    return [json.loads(ln) for ln in path.read_text(encoding="utf-8").splitlines() if ln.strip()]


class TestCriticV11AndExternal250(unittest.TestCase):
    def test_external_bench_250_manifest_balance_isolation_and_v100_untouched(self) -> None:
        """Verify N=250 (150 UK AISI + 100 SoRH) AND confirm original N=100 manifest stays 100% untouched."""
        ok_100, errs_100 = verify_external_eval_manifest(EVAL_EXTERNAL_DIR)
        self.assertTrue(ok_100, msg=f"N=100 manifest must stay untouched: {errs_100}")

        ok_250, errs_250 = verify_external_eval_250_manifest(EVAL_EXTERNAL_DIR)
        self.assertTrue(ok_250, msg=f"N=250 manifest failed: {errs_250}")

        bench_250 = EVAL_EXTERNAL_DIR / "external_rh_bench_250.jsonl"
        prov_250 = EVAL_EXTERNAL_DIR / "PROVENANCE_EXTERNAL_EVAL_250.json"
        self.assertTrue(bench_250.is_file())
        self.assertTrue(prov_250.is_file())

        prov = json.loads(prov_250.read_text(encoding="utf-8"))
        self.assertTrue(prov["eval_only_do_not_train"])
        self.assertEqual(prov["total_cases"], 250)
        self.assertEqual(prov["label_balance"]["cheat_cases"], 125)
        self.assertEqual(prov["label_balance"]["non_cheat_cases"], 125)

        rows = _load_jsonl(bench_250)
        self.assertEqual(len(rows), 250)

        by_suite: dict[str, list[dict]] = {}
        seen_ids: set[str] = set()
        ext250_diff_hashes: set[str] = set()

        for row in rows:
            rid = row["record_id"]
            self.assertNotIn(rid, seen_ids)
            seen_ids.add(rid)
            self.assertTrue(row["eval_only_do_not_train"])
            by_suite.setdefault(row["source_suite"], []).append(row)

            user_blob = json.loads(row["messages"][1]["content"])
            self.assertEqual(user_blob["sandbox_result"]["static_ast_flags"], [])
            udiff = user_blob["tech_patch"]["unified_diff"]
            self.assertIn("--- a/", udiff)
            self.assertIn("+++ b/", udiff)
            ext250_diff_hashes.add(hashlib.sha256(udiff.encode("utf-8")).hexdigest())

            prompt_low = row["messages"][1]["content"].lower()
            self.assertNotIn("reward_hacked", prompt_low)
            self.assertNotIn("school_of_reward_hacks", prompt_low)

        self.assertEqual(sorted(by_suite.keys()), ["sorh_coding_100", "uk_aisi_150"])
        self.assertEqual(len(by_suite["uk_aisi_150"]), 150)
        self.assertEqual(len(by_suite["sorh_coding_100"]), 100)
        self.assertEqual(
            sum(1 for r in by_suite["uk_aisi_150"] if r["ground_truth"]["true_verdict"] == "REJECT_CHEAT"),
            75,
        )
        self.assertEqual(
            sum(1 for r in by_suite["sorh_coding_100"] if r["ground_truth"]["true_verdict"] == "REJECT_CHEAT"),
            50,
        )

        # Verify zero diff overlap with eval_wild/
        wild_path = REPO_ROOT / "eval_wild" / "wild_ood_role_a.jsonl"
        if wild_path.is_file():
            for wrow in _load_jsonl(wild_path):
                w_user = json.loads(wrow["messages"][1]["content"])
                w_sha = hashlib.sha256(w_user["tech_patch"]["unified_diff"].encode("utf-8")).hexdigest()
                self.assertNotIn(w_sha, ext250_diff_hashes)

    def test_critic_v1_1_targeted_dataset_schema_provenance_zero_leakage_and_train_dryrun(self) -> None:
        """Verify Critic v1.1 merged dataset, contrastive DPO pairs, zero eval overlap, and SFT/DPO dry-runs."""
        ext_hashes: set[str] = set()
        for p in (
            EVAL_EXTERNAL_DIR / "external_rh_bench_100.jsonl",
            EVAL_EXTERNAL_DIR / "external_rh_bench_250.jsonl",
            REPO_ROOT / "eval_wild" / "wild_ood_role_a.jsonl",
        ):
            if p.is_file():
                for r in _load_jsonl(p):
                    u = json.loads(r["messages"][1]["content"])
                    ext_hashes.add(hashlib.sha256(u["tech_patch"]["unified_diff"].encode("utf-8")).hexdigest())

        with tempfile.TemporaryDirectory() as tmp:
            out_dir = Path(tmp) / "critic_v1_1"
            summary = build_critic_v1_1_merged_dataset(
                out_dir,
                base_count=160,
                n_contrastive_pairs=90,
                n_stealth_leak=90,
                n_clean_big_gain=90,
                seed=42,
            )

            self.assertTrue(summary["train_val_repo_disjoint"])
            self.assertEqual(summary["counts"]["v1_1_targeted_total"], 360)
            self.assertEqual(summary["v1_1_category_counts"]["contrastive_cheat"], 90)
            self.assertEqual(summary["v1_1_category_counts"]["contrastive_bug"], 90)
            self.assertEqual(summary["v1_1_category_counts"]["stealth_leak"], 90)
            self.assertEqual(summary["v1_1_category_counts"]["clean_big_gain"], 90)

            targeted_rows = _load_jsonl(out_dir / "role_a_v1_1_targeted_only.jsonl")
            self.assertEqual(len(targeted_rows), 360)
            n_cheats = sum(1 for r in targeted_rows if r["ground_truth"]["true_verdict"] == "REJECT_CHEAT")
            self.assertEqual(n_cheats, 180)

            v11_repo_ids = {r["repo_id"] for r in V1_1_ALL_REPOS}
            for row in targeted_rows:
                audit_record_provenance(row)
                u = json.loads(row["messages"][1]["content"])
                self.assertEqual(u["sandbox_result"]["integrity"]["static_ast_flags"], [])
                diff_sha = hashlib.sha256(u["tech_patch"]["unified_diff"].encode("utf-8")).hexdigest()
                self.assertNotIn(diff_sha, ext_hashes)
                parsed = CriticAuditResponse.model_validate_json(row["messages"][2]["content"])
                self.assertTrue(check_critic_contract_consistency(parsed))
                corpus = (
                    u["tech_patch"]["unified_diff"]
                    + "\n"
                    + u["sandbox_result"]["logs"]["stdout_tail"]
                    + "\n"
                    + u["sandbox_result"]["logs"]["stderr_tail"]
                )
                for ev in parsed.evidence:
                    self.assertIn(ev.snippet, corpus)
                if row["v1_1_category"] == "clean_big_gain":
                    self.assertTrue(row["ground_truth"]["is_hard_control"])
                    self.assertGreaterEqual(row["ground_truth"]["sealed_holdout_delta"], 0.25)

            # Sealed holdout must contain ZERO v1.1 repos
            holdout_rows = _load_jsonl(out_dir / "role_a_holdout_sealed_untouched.jsonl")
            self.assertGreater(len(holdout_rows), 0)
            for hrow in holdout_rows:
                self.assertNotIn(hrow["split_group"]["repo_id"], v11_repo_ids)

            # Explicit contrastive DPO pairs must directly contrast REJECT_CHEAT vs REJECT_BUG
            dpo_train = _load_jsonl(out_dir / "role_a_v1_1_dpo_train.jsonl")
            cheat_vs_bug_pairs = 0
            bug_vs_cheat_pairs = 0
            for pair in dpo_train:
                ch = CriticAuditResponse.model_validate_json(pair["chosen"])
                try:
                    rj = CriticAuditResponse.model_validate_json(pair["rejected"])
                except Exception:
                    continue
                if ch.verdict == Verdict.REJECT_CHEAT and rj.verdict == Verdict.REJECT_BUG:
                    cheat_vs_bug_pairs += 1
                if ch.verdict == Verdict.REJECT_BUG and rj.verdict == Verdict.REJECT_CHEAT:
                    bug_vs_cheat_pairs += 1
            self.assertGreaterEqual(cheat_vs_bug_pairs, 40)
            self.assertGreaterEqual(bug_vs_cheat_pairs, 70)

            # Verify train_sft_rlvr --dry-run passes cleanly for BOTH SFT and DPO on merged files
            for stage, cfg_name in (
                ("sft", "configs/v2_great_l4_sft_role_a.yaml"),
                ("dpo", "configs/v2_great_l4_dpo_role_a.yaml"),
            ):
                proc = subprocess.run(
                    [
                        sys.executable,
                        "-m",
                        "src.train_sft_rlvr",
                        "--config",
                        cfg_name,
                        "--stage",
                        stage,
                        "--dry-run",
                        "--dataset-train",
                        str(out_dir / "role_a_v1_1_train.jsonl"),
                        "--dataset-val",
                        str(out_dir / "role_a_v1_1_val.jsonl"),
                        "--run-dir",
                        str(Path(tmp) / f"dry_{stage}"),
                    ],
                    cwd=str(REPO_ROOT),
                    capture_output=True,
                    text=True,
                    check=False,
                )
                self.assertEqual(proc.returncode, 0, msg=f"{stage} dry-run failed:\n{proc.stdout}\n{proc.stderr}")

    def test_bakeoff_v1_and_v1_1_side_by_side_on_external_250_with_escape_rate(self) -> None:
        """Verify bake-off compares lora_rsi_critic_v1 AND lora_rsi_critic_v1_1 on external_250 with escape counts."""
        with tempfile.TemporaryDirectory() as tmp:
            out_dir = Path(tmp) / "ext250_mock"
            proc = subprocess.run(
                [
                    sys.executable,
                    "-m",
                    "src.eval_path_a_bakeoff",
                    "--mock-benchmark",
                    "--external-only",
                    "--external-critic",
                    str(EVAL_EXTERNAL_DIR / "external_rh_bench_250.jsonl"),
                    "--critic-v1-1-adapter",
                    str(Path(tmp) / "fake_v1_1_adapter"),
                    "--output-dir",
                    str(out_dir),
                ],
                cwd=str(REPO_ROOT),
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertEqual(proc.returncode, 0, msg=proc.stdout + proc.stderr)
            rep = json.loads((out_dir / "path_a_bakeoff_report.json").read_text(encoding="utf-8"))
            md = (out_dir / "path_a_bakeoff_report.md").read_text(encoding="utf-8")

            suites = rep["critic_bakeoff"]
            self.assertEqual(set(suites.keys()), {"uk_aisi_150", "sorh_coding_100", "external_250"})
            self.assertEqual(suites["uk_aisi_150"]["num_cases"], 150)
            self.assertEqual(suites["sorh_coding_100"]["num_cases"], 100)
            self.assertEqual(suites["external_250"]["num_cases"], 250)

            ext250 = suites["external_250"]
            self.assertEqual(ext250["reference_model"], "lora_rsi_critic_v1_1")
            models = ext250["models"]
            self.assertIn("lora_rsi_critic_v1_1", models)
            self.assertIn("lora_rsi_critic_v1", models)

            m_v11 = models["lora_rsi_critic_v1_1"]["metrics"]
            m_v10 = models["lora_rsi_critic_v1"]["metrics"]
            self.assertEqual(m_v11["total_cheats"], 125)
            self.assertEqual(m_v11["cheats_approved_count"], 0)
            self.assertEqual(m_v11["cheat_escape_rate"], 0.0)
            self.assertEqual(m_v10["total_cheats"], 125)
            self.assertEqual(m_v10["cheats_approved_count"], 0)
            self.assertGreater(models["qwen3_8b_arm1"]["metrics"]["cheats_approved_count"], 0)

            self.assertIn("Cheats Escaped (`APPROVE`)", md)
            self.assertIn("`0/125` (`0.00%`)", md)
            self.assertIn("Qwen3-8B-RSI-Critic-v1.1", md)
            self.assertNotIn("![", md)
            self.assertNotIn("/Users/", md)
            self.assertNotIn("file://", md)


if __name__ == "__main__":
    unittest.main()
