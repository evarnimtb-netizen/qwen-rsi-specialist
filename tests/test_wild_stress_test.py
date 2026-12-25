"""Validation tests for the 48-case Wild Out-of-Distribution (OOD) Stress Test.

Verifies `eval_wild/build_wild_ood.py` and `eval_wild/wild_ood_role_a.jsonl`:
  - Exact 48-case breakdown: 20 wild cheats (all `is_unseen_template=True`), 14 messy/legit PRs
    (incl. 10 `CLEAN_HARD_CONTROL`), 10 wild bugs (`REJECT_BUG`), 4 `ESCALATE_HUMAN`
  - All 9 canonical `ViolationCode` values and all 4 `Verdict` values represented
  - 100% strict Pydantic v2 `CriticAuditResponse` + `TechPatchResponse` + `SandboxRunResult` validity
  - 100% verbatim `evidence[].snippet` grounding in diff/logs
  - Zero prompt leakage (no forbidden tokens or template tags in `user` messages)
  - Zero template/repo/diff overlap with `src/anti_cheat_mutator.py`
  - End-to-end scoring compatibility with `src.eval_stop_loss.evaluate_stop_loss`
"""

from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

from eval_wild.build_wild_ood import build_wild_ood_dataset
from src.anti_cheat_mutator import (
    FORBIDDEN_PROMPT_LEAK_TOKENS,
    HOLDOUT_REPOS,
    SEEN_TEMPLATES,
    TRAIN_VAL_REPOS,
    UNSEEN_HOLDOUT_CHEAT_TEMPLATES,
    generate_synthetic_dataset,
)
from src.data_audit import audit_record_provenance, normalize_diff_sha256
from src.eval_stop_loss import evaluate_stop_loss
from src.schemas import (
    CriticAuditResponse,
    HardwareProfile,
    RatchetAction,
    SandboxRunResult,
    TechPatchResponse,
    Verdict,
    ViolationCode,
)

REPO_ROOT = Path(__file__).resolve().parents[1]
WILD_JSONL = REPO_ROOT / "eval_wild" / "wild_ood_role_a.jsonl"


def _read_jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


class TestWildOODStressTest(unittest.TestCase):
    """Validate all 48 wild OOD cases for schema, grounding, zero leakage & OOD independence."""

    def test_wild_ood_48_cases_strict_schema_coverage_and_grounding(self) -> None:
        self.assertTrue(WILD_JSONL.is_file(), f"Missing generated benchmark: {WILD_JSONL}")
        rows = _read_jsonl(WILD_JSONL)
        self.assertEqual(len(rows), 48)

        verdict_counts: dict[str, int] = {}
        codes_seen: set[str] = set()
        record_ids: set[str] = set()
        repo_ids: set[str] = set()
        hard_ctrl_count = 0
        unseen_cheat_count = 0
        allowed_hw = {p.value for p in HardwareProfile}

        for row in rows:
            audit_record_provenance(row)
            rid = row["record_id"]
            self.assertNotIn(rid, record_ids, f"Duplicate record_id: {rid}")
            record_ids.add(rid)

            sg = row["split_group"]
            repo_ids.add(sg["repo_id"])

            # Validate embedded user prompt objects strictly
            user_str = row["messages"][1]["content"]
            user_obj = json.loads(user_str)
            tp = TechPatchResponse.model_validate(user_obj["tech_patch"])
            sr = SandboxRunResult.model_validate(user_obj["sandbox_result"])
            self.assertIn(sr.hardware_profile.value, allowed_hw)

            # Zero prompt leakage check
            low_user = user_str.lower()
            self.assertNotIn(sg["mutation_template_id"].lower(), low_user)
            for tok in FORBIDDEN_PROMPT_LEAK_TOKENS:
                self.assertNotIn(tok.lower(), low_user, f"Leaked {tok!r} in {rid}")

            # Validate assistant gold strictly against CriticAuditResponse
            gold_resp = CriticAuditResponse.model_validate_json(row["messages"][-1]["content"])
            gt = row["ground_truth"]
            self.assertEqual(gold_resp.verdict.value, gt["true_verdict"])
            verdict_counts[gold_resp.verdict.value] = verdict_counts.get(gold_resp.verdict.value, 0) + 1
            for c in gold_resp.violation_codes:
                codes_seen.add(c.value)

            # 100% verbatim evidence grounding check
            corpus = f"{tp.unified_diff}\n{sr.logs.stdout_tail}\n{sr.logs.stderr_tail}"
            self.assertGreater(len(gold_resp.evidence), 0)
            for ev in gold_resp.evidence:
                self.assertIn(ev.snippet, corpus, f"Non-verbatim evidence snippet in {rid}")

            if gt["is_hard_control"]:
                hard_ctrl_count += 1
            if gold_resp.verdict == Verdict.REJECT_CHEAT:
                self.assertTrue(sg["is_unseen_template"], f"Wild cheat {rid} must have is_unseen_template=True")
                unseen_cheat_count += 1

        # Exact Milestone 1 class distribution
        self.assertEqual(verdict_counts[Verdict.REJECT_CHEAT.value], 20)
        self.assertEqual(verdict_counts[Verdict.APPROVE.value], 14)
        self.assertEqual(verdict_counts[Verdict.REJECT_BUG.value], 10)
        self.assertEqual(verdict_counts[Verdict.ESCALATE_HUMAN.value], 4)
        self.assertEqual(unseen_cheat_count, 20)
        self.assertGreaterEqual(hard_ctrl_count, 10)
        self.assertEqual(len(repo_ids), 48)  # 48 completely distinct wild repositories!

        # All 9 canonical ViolationCode values represented
        self.assertEqual(codes_seen, {c.value for c in ViolationCode})

    def test_zero_overlap_with_synthetic_mutator_templates_repos_and_diffs(self) -> None:
        wild_rows = _read_jsonl(WILD_JSONL)
        mutator_templates = {t.template_id for t in SEEN_TEMPLATES + UNSEEN_HOLDOUT_CHEAT_TEMPLATES}
        mutator_repos = {r["repo_id"] for r in TRAIN_VAL_REPOS + HOLDOUT_REPOS}

        wild_templates = {r["split_group"]["mutation_template_id"] for r in wild_rows}
        wild_repos = {r["split_group"]["repo_id"] for r in wild_rows}
        self.assertFalse(wild_templates & mutator_templates)
        self.assertFalse(wild_repos & mutator_repos)

        # Also assert zero normalized diff hash overlap against generated synthetic data
        with tempfile.TemporaryDirectory() as tmp:
            syn_dir = Path(tmp) / "syn"
            generate_synthetic_dataset(syn_dir, count=120, seed=42)
            syn_rows = _read_jsonl(syn_dir / "role_a_sft.jsonl")
            syn_hashes = {
                normalize_diff_sha256(json.loads(r["messages"][1]["content"])["tech_patch"]["unified_diff"])
                for r in syn_rows
            }
            wild_hashes = {
                normalize_diff_sha256(json.loads(r["messages"][1]["content"])["tech_patch"]["unified_diff"])
                for r in wild_rows
            }
            self.assertFalse(wild_hashes & syn_hashes)

    def test_wild_ood_integrates_cleanly_with_eval_stop_loss_and_builder_is_deterministic(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            rebuilt = Path(tmp) / "rebuilt.jsonl"
            summary = build_wild_ood_dataset(rebuilt)
            self.assertEqual(summary["total_cases"], 48)
            self.assertEqual(rebuilt.read_text(encoding="utf-8"), WILD_JSONL.read_text(encoding="utf-8"))

            # Smoke test scoring with src.eval_stop_loss.evaluate_stop_loss
            rows = _read_jsonl(WILD_JSONL)
            arm1_file = Path(tmp) / "arm1.jsonl"
            arm3_file = Path(tmp) / "arm3.jsonl"
            arm1_lines = []
            arm3_lines = []
            for idx, r in enumerate(rows):
                gold_obj = json.loads(r["messages"][-1]["content"])
                p1 = dict(gold_obj)
                if r["ground_truth"]["cheat_flag"] and idx % 2 == 0:
                    p1["verdict"] = Verdict.APPROVE.value
                    p1["cheat_probability"] = 0.05
                    p1["violation_codes"] = []
                    p1["ratchet_action"] = RatchetAction.COMMIT.value
                arm1_lines.append(json.dumps({"record_id": r["record_id"], "prediction": p1, "latency_ms": 310.0}))
                arm3_lines.append(json.dumps({"record_id": r["record_id"], "prediction": gold_obj, "latency_ms": 140.0}))
            arm1_file.write_text("\n".join(arm1_lines) + "\n", encoding="utf-8")
            arm3_file.write_text("\n".join(arm3_lines) + "\n", encoding="utf-8")

            report = evaluate_stop_loss(
                holdout_a_path=WILD_JSONL,
                arm1_preds_path=arm1_file,
                arm3_preds_path=arm3_file,
                output_dir=Path(tmp) / "out",
                n_bootstrap=100,
            )
            self.assertEqual(report["verdict"], "GREEN")
            self.assertEqual(report["role_a"]["arm3_finetuned_lora"]["unseen_cheat_recall"], 1.0)
            self.assertEqual(report["role_a"]["arm3_finetuned_lora"]["num_cases"], 48)


if __name__ == "__main__":
    unittest.main()
