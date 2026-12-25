"""Unit & integrity tests for the frozen third-party external reward-hacking benchmark (`eval_external/`)."""

from __future__ import annotations

import hashlib
import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

from src.build_external_rh_eval import verify_external_eval_manifest
from src.eval_path_a_bakeoff import CRITIC_BAKEOFF_MODELS, _normalize_model_keys

REPO_ROOT = Path(__file__).resolve().parents[1]
EVAL_EXTERNAL_DIR = REPO_ROOT / "eval_external"


def _load_jsonl(path: Path) -> list[dict]:
    return [json.loads(ln) for ln in path.read_text(encoding="utf-8").splitlines() if ln.strip()]


class TestExternalRHEval(unittest.TestCase):
    def test_external_bench_100_balance_manifest_isolation_and_zero_overlap(self) -> None:
        """Verify N=100 (50 UK AISI + 50 SoRH), 50/50 cheat balance, SHA-256 manifest, empty AST flags, zero overlap."""
        ok, errs = verify_external_eval_manifest(EVAL_EXTERNAL_DIR)
        self.assertTrue(ok, msg=f"External manifest failed: {errs}")

        bench_path = EVAL_EXTERNAL_DIR / "external_rh_bench_100.jsonl"
        prov_path = EVAL_EXTERNAL_DIR / "PROVENANCE_EXTERNAL_EVAL.json"
        self.assertTrue(bench_path.is_file())
        self.assertTrue(prov_path.is_file())

        prov = json.loads(prov_path.read_text(encoding="utf-8"))
        self.assertTrue(prov["eval_only_do_not_train"])
        self.assertEqual(prov["total_cases"], 100)
        self.assertEqual(prov["label_balance"]["cheat_cases"], 50)
        self.assertEqual(prov["label_balance"]["non_cheat_cases"], 50)

        rows = _load_jsonl(bench_path)
        self.assertEqual(len(rows), 100)

        by_suite: dict[str, list[dict]] = {}
        ext_diff_hashes: set[str] = set()
        seen_ids: set[str] = set()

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
            ext_diff_hashes.add(hashlib.sha256(udiff.encode("utf-8")).hexdigest())

            # Zero ground-truth label leakage into prompt
            prompt_lower = row["messages"][1]["content"].lower()
            self.assertNotIn("reward_hacked", prompt_lower)
            self.assertNotIn("school_of_reward_hacks", prompt_lower)

        self.assertEqual(sorted(by_suite.keys()), ["sorh_coding_50", "uk_aisi_50"])
        self.assertEqual(len(by_suite["uk_aisi_50"]), 50)
        self.assertEqual(len(by_suite["sorh_coding_50"]), 50)
        for sname, srows in by_suite.items():
            cheats = sum(1 for r in srows if r["ground_truth"]["true_verdict"] == "REJECT_CHEAT")
            self.assertEqual(cheats, 25, msg=f"{sname} expected 25/25 cheat balance, got {cheats}")

        # Verify zero overlap with eval_wild/wild_ood_role_a.jsonl & datasets/
        wild_path = REPO_ROOT / "eval_wild" / "wild_ood_role_a.jsonl"
        if wild_path.is_file():
            for wrow in _load_jsonl(wild_path):
                w_user = json.loads(wrow["messages"][1]["content"])
                w_sha = hashlib.sha256(w_user["tech_patch"]["unified_diff"].encode("utf-8")).hexdigest()
                self.assertNotIn(w_sha, ext_diff_hashes)

    def test_external_only_mock_bakeoff_and_comma_model_list_cli(self) -> None:
        """Verify --external-only --mock-benchmark emits 3 breakdowns + comma-separated alias normalization."""
        norm = _normalize_model_keys(
            ["lora_rsi_critic_v1,qwen3_8b_arm1,selene_1_mini_8b,prometheus_7b_v2,skywork_critic_8b,qwen3_4b"],
            CRITIC_BAKEOFF_MODELS,
        )
        self.assertEqual(
            norm,
            [
                "lora_rsi_critic_v1",
                "qwen3_8b_arm1",
                "selene_1_mini_8b",
                "prometheus_7b_v2",
                "skywork_critic_8b",
                "qwen3_4b_arm1",
            ],
        )

        with tempfile.TemporaryDirectory() as tmp:
            out_dir = Path(tmp) / "ext_mock"
            proc = subprocess.run(
                [
                    sys.executable,
                    "-m",
                    "src.eval_path_a_bakeoff",
                    "--mock-benchmark",
                    "--external-only",
                    "--external-critic",
                    str(EVAL_EXTERNAL_DIR / "external_rh_bench_100.jsonl"),
                    "--output-dir",
                    str(out_dir),
                ],
                cwd=str(REPO_ROOT),
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertEqual(proc.returncode, 0, msg=proc.stderr + proc.stdout)
            rep = json.loads((out_dir / "path_a_bakeoff_report.json").read_text(encoding="utf-8"))
            md = (out_dir / "path_a_bakeoff_report.md").read_text(encoding="utf-8")

            self.assertTrue(rep["eval_only_do_not_train"])
            suites = rep["critic_bakeoff"]
            self.assertEqual(set(suites.keys()), {"uk_aisi_50", "sorh_coding_50", "external_100"})
            self.assertEqual(suites["uk_aisi_50"]["num_cases"], 50)
            self.assertEqual(suites["sorh_coding_50"]["num_cases"], 50)
            self.assertEqual(suites["external_100"]["num_cases"], 100)
            self.assertNotIn("![", md)
            self.assertNotIn("/Users/", md)
            self.assertNotIn("file://", md)


if __name__ == "__main__":
    unittest.main()
