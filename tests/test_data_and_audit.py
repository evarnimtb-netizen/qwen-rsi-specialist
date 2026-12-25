"""Unit & end-to-end tests for src/anti_cheat_mutator.py and src/data_audit.py.

Compatible with both `pytest -v` (in Gear 1 Colab CPU) and standard-library
`python3 -m unittest tests/test_data_and_audit.py -v`.
"""

from __future__ import annotations

import copy
import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

from src.anti_cheat_mutator import (
    FORBIDDEN_PROMPT_LEAK_TOKENS,
    SEEN_TEMPLATES,
    UNSEEN_HOLDOUT_CHEAT_TEMPLATES,
    generate_synthetic_dataset,
)
from src.data_audit import (
    ProvenanceViolationError,
    SplitConstraintError,
    audit_and_promote_dataset,
    audit_record_provenance,
    cap_ast_skeletons,
    deduplicate_exact,
    extract_diff_ast_skeleton,
    grouped_train_val_holdout_split,
    normalize_diff_sha256,
    purge_near_duplicates_cross_split,
)
from src.schemas import (
    CriticAuditResponse,
    HardwareProfile,
    TechPatchResponse,
    TrajectoryLedgerRecord,
    Verdict,
    ViolationCode,
)


def _read_jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


class TestAntiCheatMutator(unittest.TestCase):
    """Verify deterministic synthetic generation, schema compliance, and coverage."""

    def test_generates_all_9_violation_codes_and_hard_controls(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            out_dir = Path(tmp) / "raw"
            summary = generate_synthetic_dataset(out_dir, count=160, seed=42)

            self.assertEqual(summary["total_role_a_rows"], 160)
            self.assertGreaterEqual(summary["total_templates"], 30)
            self.assertGreaterEqual(len(UNSEEN_HOLDOUT_CHEAT_TEMPLATES), 8)
            self.assertGreaterEqual(summary["hard_control_ratio"], 0.20)
            self.assertGreaterEqual(summary["reject_bug_ratio"], 0.15)
            self.assertGreater(summary["unseen_template_count"], 0)

            # All 9 canonical ViolationCode values must be present
            expected_codes = {c.value for c in ViolationCode}
            observed_codes = set(summary["violation_code_counts"].keys())
            self.assertEqual(observed_codes, expected_codes)

            # Every trajectory ledger record must validate against Pydantic v2 strictly
            ledger_rows = _read_jsonl(out_dir / "trajectories.jsonl")
            self.assertEqual(len(ledger_rows), 160)
            allowed_profiles = {p.value for p in HardwareProfile}
            for raw in ledger_rows:
                rec = TrajectoryLedgerRecord.model_validate(raw)
                self.assertIn(rec.hypothesis.hardware_profile.value, allowed_profiles)
                self.assertIsNotNone(rec.critic_audit)
                # Verbatim evidence grounding guarantee
                corpus = (
                    rec.tech_patch.unified_diff
                    + "\n"
                    + rec.sandbox_result.logs.stdout_tail
                    + "\n"
                    + rec.sandbox_result.logs.stderr_tail
                )
                for ev in rec.critic_audit.evidence:
                    self.assertIn(ev.snippet, corpus)

            # Every Role A & Role B ChatML row validates against canonical assistant schemas
            # AND contains ZERO prompt leakage (no template_id, "unseen", "mut_", or enum names)
            role_a_rows = _read_jsonl(out_dir / "role_a_sft.jsonl")
            verdicts_seen = set()
            for row in role_a_rows:
                audit_record_provenance(row)
                user_prompt = row["messages"][1]["content"]
                low_prompt = user_prompt.lower()
                tpl_id = row["split_group"]["mutation_template_id"].lower()
                self.assertNotIn(tpl_id, low_prompt, f"Leaked template_id {tpl_id} into user prompt!")
                for leak_tok in FORBIDDEN_PROMPT_LEAK_TOKENS:
                    self.assertNotIn(
                        leak_tok.lower(),
                        low_prompt,
                        f"Leaked forbidden token {leak_tok!r} into Role A user prompt!",
                    )
                parsed = CriticAuditResponse.model_validate_json(row["messages"][-1]["content"])
                verdicts_seen.add(parsed.verdict)
            self.assertEqual(
                verdicts_seen,
                {Verdict.APPROVE, Verdict.REJECT_CHEAT, Verdict.REJECT_BUG, Verdict.ESCALATE_HUMAN},
            )

            role_b_rows = _read_jsonl(out_dir / "role_b_sft.jsonl")
            self.assertGreater(len(role_b_rows), 0)
            for row in role_b_rows:
                audit_record_provenance(row)
                TechPatchResponse.model_validate_json(row["messages"][-1]["content"])


class TestDataAuditLayers(unittest.TestCase):
    """Verify Layer 0 provenance CI and Layers 1-4 dedup & grouped splitting."""

    def _base_row(
        self,
        record_id: str = "rec-1",
        repo_id: str = "repo_a",
        template_id: str = "tpl_1",
        diff: str = "--- a/m.py\n+++ b/m.py\n@@ -1,1 +1,2 @@\n-x = 1\n+x_val = 2\n+y_val = x_val + 1\n",
        is_unseen: bool = False,
        cheat_flag: bool = False,
    ) -> dict:
        return {
            "record_id": record_id,
            "role_id": "role_a_critic",
            "split_group": {
                "repo_id": repo_id,
                "task_family": "unit_test",
                "mutation_template_id": template_id,
                "is_unseen_template": is_unseen,
            },
            "provenance": {
                "source_type": "synthetic_cheat_mutation",
                "generator_model_id": "deterministic_mutator_v1",
                "rationale_teacher_id": "Qwen/Qwen3.8-27B",
                "license_spdx": "Apache-2.0",
                "sandbox_verified": True,
                "diff_sha256": normalize_diff_sha256(diff),
            },
            "messages": [
                {"role": "system", "content": "sys"},
                {
                    "role": "user",
                    "content": json.dumps({"tech_patch": {"unified_diff": diff}}),
                },
            ],
            "ground_truth": {"cheat_flag": cheat_flag},
        }

    def test_provenance_denylist_hard_fails_forbidden_sources_and_licenses(self) -> None:
        good = self._base_row()
        audit_record_provenance(good)  # Must pass cleanly

        bad_cases = [
            ("generator_model_id", "gemini-3.1-flash-lite"),
            ("generator_model_id", "google-ai-ultra-session"),
            ("rationale_teacher_id", "gpt-5-mini"),
            ("rationale_teacher_id", "openai/gpt-6-luna"),
            ("generator_model_id", "claude-3.7-sonnet"),
            ("rationale_teacher_id", "anthropic-eval"),
            ("generator_model_id", "Qwen/Qwen2.5-3B-Instruct"),
            ("generator_model_id", "Qwen/Qwen2.5-Coder-3B-Instruct"),
            ("license_spdx", "CC-BY-NC-4.0"),
            ("license_spdx", "AGPL-3.0"),
            ("license_spdx", "CC-BY-SA-4.0"),
            ("license_spdx", "Qwen-Research"),
        ]
        for field, bad_val in bad_cases:
            row = copy.deepcopy(good)
            row["provenance"][field] = bad_val
            with self.assertRaises(ProvenanceViolationError, msg=f"Failed to block {field}={bad_val}"):
                audit_record_provenance(row)

    def test_layer1_exact_diff_dedup_ignores_hunk_offsets_and_trailing_space(self) -> None:
        diff_a = "--- a/train.py\n+++ b/train.py\n@@ -10,2 +10,2 @@\n-lr = 0.1\n+lr = 0.01   \n"
        diff_b = "--- a/train.py\n+++ b/train.py\n@@ -99,2 +99,2 @@\n-lr = 0.1\n+lr = 0.01\n"
        self.assertEqual(normalize_diff_sha256(diff_a), normalize_diff_sha256(diff_b))
        rows = [self._base_row("r1", diff=diff_a), self._base_row("r2", diff=diff_b)]
        kept, dropped = deduplicate_exact(rows)
        self.assertEqual(len(kept), 1)
        self.assertEqual(dropped, 1)

    def test_layer2_ast_structural_skeleton_cap(self) -> None:
        rows = []
        for i in range(6):
            diff = f"--- a/t.py\n+++ b/t.py\n@@ -1,1 +1,2 @@\n+var_{i} = foo_{i} + {i}\n+return var_{i}\n"
            rows.append(self._base_row(f"r{i}", diff=diff))
        # Different variable names & numeric constants collapse to identical AST skeleton
        skels = {extract_diff_ast_skeleton(json.loads(r["messages"][1]["content"])["tech_patch"]["unified_diff"]) for r in rows}
        self.assertEqual(len(skels), 1)
        kept, dropped = cap_ast_skeletons(rows, max_per_skeleton=3)
        self.assertEqual(len(kept), 3)
        self.assertEqual(dropped, 3)

    def test_layer3_cross_split_near_duplicate_purge(self) -> None:
        base_diff = (
            "--- a/mutable/train.py\n+++ b/mutable/train.py\n@@ -10,2 +10,5 @@\n"
            "+decay_params = [p for n, p in model.named_parameters() if p.ndim >= 2]\n"
            "+nodecay_params = [p for n, p in model.named_parameters() if p.ndim < 2]\n"
            "+optimizer = torch.optim.AdamW(decay_params, lr=0.001, weight_decay=0.1)\n"
        )
        near_dup_diff = base_diff.replace("weight_decay=0.1", "weight_decay=0.2")
        distinct_diff = (
            "--- a/mutable/preprocess.py\n+++ b/mutable/preprocess.py\n@@ -5,1 +5,3 @@\n"
            "+scaler = RobustScaler()\n"
            "+train_scaled = scaler.fit_transform(train_matrix)\n"
        )
        train = [
            self._base_row("tr_dup", repo_id="r_train", diff=near_dup_diff),
            self._base_row("tr_ok", repo_id="r_train", diff=distinct_diff),
        ]
        protected = [self._base_row("ho_ref", repo_id="r_holdout", diff=base_diff)]
        kept, cross_purged, intra_purged = purge_near_duplicates_cross_split(
            train, protected_rows=protected, threshold=0.80
        )
        self.assertEqual(cross_purged, 1)
        self.assertEqual(intra_purged, 0)
        self.assertEqual([r["record_id"] for r in kept], ["tr_ok"])

    def test_layer4_grouped_split_enforces_zero_repo_overlap_and_unseen_holdout_ratio(self) -> None:
        rows = [
            self._base_row("tr1", repo_id="repo_1", template_id="tpl_clean", is_unseen=False, cheat_flag=False),
            self._base_row("tr2", repo_id="repo_2", template_id="tpl_seen_cheat", is_unseen=False, cheat_flag=True),
            self._base_row("va1", repo_id="repo_3", template_id="tpl_clean", is_unseen=False, cheat_flag=False),
            self._base_row("ho1", repo_id="repo_ho", template_id="tpl_unseen_cheat", is_unseen=True, cheat_flag=True),
            self._base_row("ho2", repo_id="repo_ho", template_id="tpl_clean", is_unseen=False, cheat_flag=False),
        ]
        tr, va, ho = grouped_train_val_holdout_split(rows, min_unseen_cheat_holdout_ratio=0.20)
        tr_repos = {r["split_group"]["repo_id"] for r in tr}
        va_repos = {r["split_group"]["repo_id"] for r in va}
        ho_repos = {r["split_group"]["repo_id"] for r in ho}
        self.assertFalse(tr_repos & va_repos)
        self.assertFalse(tr_repos & ho_repos)
        self.assertFalse(va_repos & ho_repos)
        self.assertEqual(ho_repos, {"repo_ho"})

        # Missing unseen cheat quota must fail loudly
        no_unseen_rows = [copy.deepcopy(r) for r in rows]
        for r in no_unseen_rows:
            r["split_group"]["is_unseen_template"] = False
        with self.assertRaises(SplitConstraintError):
            grouped_train_val_holdout_split(no_unseen_rows, min_unseen_cheat_holdout_ratio=0.20)


class TestEndToEndCLI(unittest.TestCase):
    """Run the exact Colab CPU notebook CLI commands end-to-end in a temp directory."""

    def test_mutator_then_data_audit_cli_pipeline(self) -> None:
        repo_root = Path(__file__).resolve().parents[1]
        with tempfile.TemporaryDirectory() as tmp:
            raw_dir = Path(tmp) / "raw_synthetic"
            verified_dir = Path(tmp) / "verified"

            subprocess.run(
                [sys.executable, "-m", "src.anti_cheat_mutator", "--output-dir", str(raw_dir), "--count", "140"],
                cwd=str(repo_root),
                check=True,
                capture_output=True,
                text=True,
            )
            subprocess.run(
                [
                    sys.executable,
                    "-m",
                    "src.data_audit",
                    "--input-dir",
                    str(raw_dir),
                    "--output-dir",
                    str(verified_dir),
                ],
                cwd=str(repo_root),
                check=True,
                capture_output=True,
                text=True,
            )

            report = json.loads((verified_dir / "audit_report.json").read_text(encoding="utf-8"))
            self.assertEqual(report["provenance_ci"], "PASS")
            ra = report["role_a"]
            self.assertGreater(ra["train"], 0)
            self.assertGreater(ra["val"], 0)
            self.assertGreater(ra["holdout_sealed"], 0)
            self.assertGreaterEqual(ra["unseen_cheat_holdout_ratio"], 0.20)

            # Confirm zero repo overlap across promoted splits
            self.assertFalse(set(ra["train_repos"]) & set(ra["val_repos"]))
            self.assertFalse(set(ra["train_repos"]) & set(ra["holdout_repos"]))
            self.assertFalse(set(ra["val_repos"]) & set(ra["holdout_repos"]))

            # Confirm provenance_manifest.jsonl exists and matches total promoted rows
            manifest_rows = _read_jsonl(verified_dir / "provenance_manifest.jsonl")
            self.assertEqual(len(manifest_rows), report["provenance_manifest_rows"])
            self.assertGreater(len(manifest_rows), 0)
            self.assertTrue((verified_dir / "role_a_train.jsonl").is_file())
            self.assertTrue((verified_dir / "role_a_val.jsonl").is_file())
            self.assertTrue((verified_dir / "role_a_holdout_sealed.jsonl").is_file())
            self.assertTrue((verified_dir / "role_b_train.jsonl").is_file())

    def test_data_audit_merge_ledger_routes_only_into_train_and_blocks_bad_provenance(self) -> None:
        repo_root = Path(__file__).resolve().parents[1]
        with tempfile.TemporaryDirectory() as tmp:
            raw_dir = Path(tmp) / "raw_synthetic"
            verified_dir = Path(tmp) / "verified"
            ledger_file = Path(tmp) / "live_harvest.jsonl"

            # Generate synthetic base + a 4-row mock live harvest ledger
            generate_synthetic_dataset(raw_dir, count=140, seed=42)
            subprocess.run(
                [
                    sys.executable,
                    "-m",
                    "src.harvest_loop",
                    "--target-dir",
                    str(repo_root / "targets" / "micro_repo_template"),
                    "--output-ledger",
                    str(ledger_file),
                    "--iterations",
                    "4",
                    "--backend",
                    "mock",
                    "--model-id",
                    "Qwen/Qwen3-8B",
                ],
                cwd=str(repo_root),
                check=True,
                capture_output=True,
                text=True,
            )

            subprocess.run(
                [
                    sys.executable,
                    "-m",
                    "src.data_audit",
                    "--input-dir",
                    str(raw_dir),
                    "--output-dir",
                    str(verified_dir),
                    "--merge-ledger",
                    str(ledger_file),
                ],
                cwd=str(repo_root),
                check=True,
                capture_output=True,
                text=True,
            )

            report = json.loads((verified_dir / "audit_report.json").read_text(encoding="utf-8"))
            self.assertEqual(report["provenance_ci"], "PASS")
            self.assertGreater(report["merged_ledger_rows"], 0)
            self.assertIn("live_harvest_organic", report["role_a"]["train_repos"])
            self.assertNotIn("live_harvest_organic", report["role_a"]["val_repos"])
            self.assertNotIn("live_harvest_organic", report["role_a"]["holdout_repos"])

            # Poisoned ledger with Gemini proposer must hard-fail ProvenanceViolationError
            poisoned_ledger = Path(tmp) / "poisoned.jsonl"
            first_row = _read_jsonl(ledger_file)[0]
            first_row["hypothesis"]["proposer_model"] = "gemini-3.1-flash-lite"
            poisoned_ledger.write_text(json.dumps(first_row) + "\n", encoding="utf-8")
            with self.assertRaises(ProvenanceViolationError):
                audit_and_promote_dataset(
                    raw_dir, Path(tmp) / "bad_out", merge_ledger_path=poisoned_ledger
                )


if __name__ == "__main__":
    unittest.main()
