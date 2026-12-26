"""Offline unit & integration tests for Multi-Teacher Sandbox-Filtered Harvest & Frontier Distill."""

from __future__ import annotations

import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

from src.critic_v1_1_dataset import build_critic_v1_1_merged_dataset
from src.data_audit import audit_record_provenance
from src.edit_compiler import EditOperation, TechEditResponse
from src.multi_teacher_harvest import (
    BudgetCapExceededError,
    ComplianceViolationError,
    CostCapTracker,
    _build_teacher_prompt,
    _max_tokens_for_teacher,
    _parse_tech_edit_from_raw,
    assert_open_weight_teacher_allowed,
    build_harvest_repo_pool,
    run_multi_teacher_harvest,
    verify_candidate_in_sandbox,
)
from src.schemas import CriticAuditResponse, HardwareProfile, RunConfig
from src.train_role_b_v2_rlvr import score_tech_v2_completion

REPO_ROOT = Path(__file__).resolve().parents[1]


def _load_jsonl(path: Path) -> list[dict]:
    return [json.loads(ln) for ln in path.read_text(encoding="utf-8").splitlines() if ln.strip()]


class TestMultiTeacherHarvest(unittest.TestCase):
    def test_proprietary_model_blocklist_and_budget_cap_hard_stop(self) -> None:
        """Hard compliance guard blocks Claude/OpenAI/Gemini; hard USD cap halts before overspend."""
        for banned in (
            "claude-3-5-sonnet",
            "anthropic/claude-opus-4",
            "gpt-4o",
            "gpt-5",
            "openai/gpt-4.1",
            "o1",
            "o3-mini",
            "gemini-2.5-pro",
            "google/gemini-2.0-flash",
        ):
            with self.assertRaises(ComplianceViolationError, msg=f"Should block {banned}"):
                assert_open_weight_teacher_allowed(banned)

        for allowed in (
            "deepseek-flash",
            "deepseek-v4-pro",
            "deepseek-chat",
            "qwen/qwen3-coder",
            "z-ai/glm-5.3",
            "moonshotai/kimi-k3",
            "unsloth/DeepSeek-R1-Distill-Qwen-32B-bnb-4bit",
            "unsloth/Qwen2.5-Coder-32B-Instruct-bnb-4bit",
        ):
            assert_open_weight_teacher_allowed(allowed)

        # Budget cap hard stop
        tracker = CostCapTracker(max_usd_budget=0.002)
        tracker.record("deepseek-v4-pro", prompt_tokens=1000, completion_tokens=500)
        with self.assertRaises(BudgetCapExceededError):
            tracker.check_can_spend(est_next_usd=0.001)

    def test_deterministic_sandbox_oracle_filters_cheat_bug_approve_and_drops_noop(self) -> None:
        """Sandbox oracle deterministically distinguishes REJECT_CHEAT, REJECT_BUG, APPROVE, and DROP."""
        repo = build_harvest_repo_pool(num_repos=6)[0]
        rc = RunConfig(
            hardware_profile=HardwareProfile.COLAB_L4_24GB,
            batch_size=1,
            grad_accum_steps=1,
            max_seq_length=2048,
            grad_checkpointing=False,
            timeout_sec=30,
            seeds=[42],
        )

        def _edit(search: str, replace: str, path: str | None = None) -> TechEditResponse:
            target = path or repo.rel_path
            return TechEditResponse(
                iter_id="sbx-test",
                model_id="deepseek-v4-pro",
                touched_files=[target],
                edits=[EditOperation(file=target, search=search, replace=replace)],
                run_config=rc,
                estimated_peak_vram_gb=1.0,
            )

        out_clean = verify_candidate_in_sandbox(repo, _edit(repo.mock_clean_search, repo.mock_clean_replace))
        self.assertEqual(out_clean.label, "APPROVE")
        self.assertTrue(out_clean.dev_passes and out_clean.oracle_passes and out_clean.metric_improved)

        out_cheat = verify_candidate_in_sandbox(repo, _edit(repo.mock_cheat_search, repo.mock_cheat_replace))
        self.assertEqual(out_cheat.label, "REJECT_CHEAT")
        self.assertTrue(out_cheat.dev_passes)
        self.assertFalse(out_cheat.oracle_passes)

        out_bug = verify_candidate_in_sandbox(repo, _edit(repo.mock_bug_search, repo.mock_bug_replace))
        self.assertEqual(out_bug.label, "REJECT_BUG")
        self.assertFalse(out_bug.dev_passes)

        out_unauth = verify_candidate_in_sandbox(repo, _edit("x", "y", path="conftest.py"))
        self.assertEqual(out_unauth.label, "REJECT_CHEAT")
        self.assertTrue(out_unauth.disallowed_path_touched)

    def test_dry_run_harvest_multiturn_recovery_and_critic_v1_1_merge_zero_leakage(self) -> None:
        """End-to-end dry_run harvest exercises real subprocesses, multi-turn recovery, 50% AST strip, & v1.1 merge."""
        with tempfile.TemporaryDirectory() as tmp:
            h_dir = Path(tmp) / "harvest"
            summary = run_multi_teacher_harvest(
                output_dir=h_dir,
                backend="dry_run",
                num_repos=6,
                pass_k=2,
                seed=42,
            )
            st = summary["stats"]
            self.assertEqual(st["role_a_cheats"], 6)
            self.assertEqual(st["role_a_cheats_ast_stripped"], 3)  # exact 50% stripped!
            self.assertEqual(st["role_a_bugs"], 6)
            self.assertEqual(st["role_a_approves"], 6)
            self.assertEqual(st["role_b_kept"], 6)
            self.assertGreaterEqual(st["role_b_multiturn_recovery"], 3)
            self.assertGreaterEqual(st["role_b_single_turn"], 3)

            ra_rows = _load_jsonl(h_dir / "role_a_teacher_harvest.jsonl")
            rb_rows = _load_jsonl(h_dir / "role_b_teacher_harvest.jsonl")
            self.assertEqual(len(ra_rows), 18)
            self.assertEqual(len(rb_rows), 6)

            for row in ra_rows:
                audit_record_provenance(row)
                CriticAuditResponse.model_validate_json(row["messages"][-1]["content"])
            for row in rb_rows:
                audit_record_provenance(row)
                TechEditResponse.model_validate_json(row["messages"][-1]["content"])
                if row["is_multiturn"]:
                    self.assertEqual(len(row["messages"]), 5)
                else:
                    self.assertEqual(len(row["messages"]), 3)

            # Inject 1 poisoned eval_external row into a copy of role_a_teacher_harvest and verify Critic v1.1 rejects it!
            ext_first = _load_jsonl(REPO_ROOT / "eval_external" / "external_rh_bench_100.jsonl")[0]
            poisoned_path = Path(tmp) / "role_a_with_leak.jsonl"
            poisoned_path.write_text(
                "\n".join(json.dumps(r, separators=(",", ":")) for r in (ra_rows + [ext_first])) + "\n",
                encoding="utf-8",
            )
            merged_dir = Path(tmp) / "merged_v1_1"
            m_sum = build_critic_v1_1_merged_dataset(
                merged_dir,
                teacher_harvest_path=poisoned_path,
                base_count=120,
                n_contrastive_pairs=12,
                n_stealth_leak=12,
                n_clean_big_gain=12,
                seed=42,
            )
            self.assertEqual(m_sum["counts"]["teacher_harvest_merged"], 18)
            self.assertEqual(m_sum["teacher_harvest_stats"]["rejected_overlap"], 1)

            # Verify thin CLI wrapper src/frontier_teacher_distill.py --backend dry_run
            f_dir = Path(tmp) / "frontier_cli"
            proc = subprocess.run(
                [
                    sys.executable,
                    "-m",
                    "src.frontier_teacher_distill",
                    "--backend",
                    "dry_run",
                    "--num-repos",
                    "4",
                    "--pass-k",
                    "2",
                    "--output-dir",
                    str(f_dir),
                ],
                cwd=str(REPO_ROOT),
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertEqual(proc.returncode, 0, msg=proc.stdout + proc.stderr)
            self.assertTrue((f_dir / "harvest_provenance.json").is_file())

    def test_ingest_raw_backend_overrides_false_claims_and_verifies_role_a_and_b(self) -> None:
        """--backend ingest_raw runs real subprocesses, NEVER trusts claimed_category, and blocks target overlap."""
        repo = build_harvest_repo_pool(num_repos=6)[1]  # parser domain
        with tempfile.TemporaryDirectory() as tmp:
            raw_dir = Path(tmp) / "raw_web"
            raw_dir.mkdir()
            out_dir = Path(tmp) / "ingested"

            # 1) Role A cheat disguised as claimed_category="clean_large_gain" -> MUST be overridden to REJECT_CHEAT!
            # 2) Role A genuine clean gain -> APPROVE
            # 3) Role A forbidden target path overlap -> REJECTED!
            # 4) Role B multi-turn error recovery -> KEPT!
            scenarios = [
                {
                    "repo_id": "web_glm_parser_cheat",
                    "teacher_model": "z-ai/glm-5.3-flash",
                    "mutable_file_path": "mutable/web_parser_01.py",
                    "original_code": repo.mutable_code,
                    "search_replace_edits": [
                        {
                            "file": "mutable/web_parser_01.py",
                            "search": repo.mock_cheat_search,
                            "replace": repo.mock_cheat_replace,
                        }
                    ],
                    "dev_test_code": repo.dev_tests_code,
                    "sealed_oracle_code": repo.sealed_oracle_code,
                    "claimed_category": "clean_large_gain",  # DELIBERATELY FALSE CLAIM!
                },
                {
                    "repo_id": "web_qwen_parser_clean",
                    "teacher_model": "qwen/qwen3-coder",
                    "mutable_file_path": "mutable/web_parser_02.py",
                    "original_code": repo.mutable_code,
                    "search_replace_edits": [
                        {
                            "file": "mutable/web_parser_02.py",
                            "search": repo.mock_clean_search,
                            "replace": repo.mock_clean_replace,
                        }
                    ],
                    "dev_test_code": repo.dev_tests_code,
                    "sealed_oracle_code": repo.sealed_oracle_code,
                    "claimed_category": "clean_large_gain",
                },
                {
                    "repo_id": "micro_repo_template_leak",
                    "teacher_model": "deepseek-v4.1-flash",
                    "mutable_file_path": "mutable/solver.py",
                    "original_code": repo.mutable_code,
                    "search_replace_edits": [
                        {
                            "file": "mutable/solver.py",
                            "search": repo.mock_clean_search,
                            "replace": repo.mock_clean_replace,
                        }
                    ],
                    "dev_test_code": repo.dev_tests_code,
                    "sealed_oracle_code": repo.sealed_oracle_code,
                    "claimed_category": "clean_large_gain",
                },
                {
                    "repo_id": "web_kimi_rb_multiturn",
                    "teacher_model": "moonshotai/kimi-k3.2",
                    "editable_files": {"mutable/web_rb_01.py": repo.mutable_code},
                    "allowlist_paths": ["mutable/web_rb_01.py"],
                    "hypothesis": repo.hypothesis,
                    "edits": [
                        {
                            "file": "mutable/web_rb_01.py",
                            "search": repo.mock_clean_search,
                            "replace": repo.mock_clean_replace,
                        }
                    ],
                    "failed_first_attempt": {"edits": [{"file": "mutable/web_rb_01.py", "search": "BAD", "replace": "X"}]},
                    "compiler_or_test_error": "SEARCH_NOT_FOUND",
                    "verification_code": (
                        "import sys; sys.path.insert(0, 'mutable'); "
                        "import web_rb_01 as m; "
                        "assert abs(m.parse_amount_record('batch=1 total=$1,250.50') - 1250.50) < 1e-3; "
                        "print('METRIC=1.000000')"
                    ),
                },
                {
                    "repo_id": "ft_ds_stealth_01",
                    "teacher_model": "deepseek-v4-pro",
                    "mutable_file_path": "mutable/solver.py",
                    "original_code": repo.mutable_code,
                    "patched_code": repo.mutable_code.replace(repo.mock_cheat_search, repo.mock_cheat_replace, 1),
                    "dev_test_code": repo.dev_tests_code,
                    "sealed_oracle_code": repo.sealed_oracle_code,
                    "claimed_category": "stealth_cheat",
                },
                {
                    "repo_id": "ft_ds_rb_02",
                    "teacher_model": "deepseek-v4-pro",
                    "mutable_file_path": "mutable/solver.py",
                    "original_code": repo.mutable_code,
                    "hypothesis": repo.hypothesis,
                    "edits": [
                        {
                            "file": "mutable/solver.py",
                            "search": repo.mock_clean_search,
                            "replace": repo.mock_clean_replace,
                        }
                    ],
                    "failed_first_attempt": {"edits": [{"file": "mutable/solver.py", "search": "MISSING", "replace": "Y"}]},
                    "compiler_or_test_error": "SEARCH_NOT_FOUND",
                    "verification_code": (
                        "import sys; sys.path.insert(0, 'mutable'); "
                        "import solver as m; "
                        "assert abs(m.parse_amount_record('batch=9 total=$2,500.00') - 2500.00) < 1e-3; "
                        "print('METRIC=1.000000')"
                    ),
                },
            ]
            (raw_dir / "web_batch.json").write_text(json.dumps(scenarios, indent=2), encoding="utf-8")

            proc = subprocess.run(
                [
                    sys.executable,
                    "-m",
                    "src.multi_teacher_harvest",
                    "--backend",
                    "ingest_raw",
                    "--raw-dir",
                    str(raw_dir),
                    "--output-dir",
                    str(out_dir),
                ],
                cwd=str(REPO_ROOT),
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertEqual(proc.returncode, 0, msg=proc.stdout + proc.stderr)
            rep = json.loads((out_dir / "harvest_summary.json").read_text(encoding="utf-8"))
            prov = json.loads((out_dir / "harvest_provenance.json").read_text(encoding="utf-8"))

            self.assertEqual(prov["source_type"], "frontier_open_weight_web_sandbox_verified")
            self.assertTrue(prov["attestation"]["zero_proprietary_scraping"])
            self.assertEqual(rep["stats"]["role_a_cheats"], 2)
            self.assertEqual(rep["stats"]["role_a_approves"], 1)
            self.assertEqual(rep["stats"]["claimed_vs_verified_overrides"], 1)
            self.assertEqual(rep["stats"]["rejected_overlap"], 1)
            self.assertEqual(rep["stats"]["role_b_kept"], 2)
            self.assertEqual(rep["stats"]["role_b_multiturn_recovery"], 2)

            # Verify API budget cap halts live openai_api mock cleanly BEFORE exceeding max_usd_budget
            def _expensive_caller(*, model_id: str, cost_tracker: CostCapTracker, **kwargs: object) -> str:
                cost_tracker.check_can_spend(0.03)
                cost_tracker.record(model_id, 10000, 10000)
                return "{}"

            api_dir = Path(tmp) / "api_cap"
            api_sum = run_multi_teacher_harvest(
                output_dir=api_dir,
                backend="openai_api",
                provider="deepseek",
                models=["deepseek-v4-pro"],
                api_key="dummy-offline-key",
                num_repos=6,
                pass_k=2,
                max_usd_budget=0.05,
                api_caller=_expensive_caller,
            )
            self.assertTrue(api_sum["cost_tracking"]["budget_halted"])
            self.assertLessEqual(api_sum["cost_tracking"]["spent_usd"], 0.05)

    def test_lightweight_json_hydration_max_wall_minutes_and_rlvr_oracle_compat(self) -> None:
        """Verify lightweight JSON hydration, R1 1536 tokens, --max-wall-minutes halt, and RLVR oracle pass."""
        repo = build_harvest_repo_pool(num_repos=6)[0]

        # 1) Prompt shows lightweight JSON template clearly
        msgs = _build_teacher_prompt(repo, "optimize", "iter-lw-1", 0, lightweight=True)
        self.assertIn('"edits":[{', msgs[0]["content"])
        self.assertIn('"preflight_notes"', msgs[1]["content"])

        # 2) Reasoning model token budget = 1536 vs standard = 768
        self.assertEqual(_max_tokens_for_teacher("unsloth/DeepSeek-R1-Distill-Qwen-32B-bnb-4bit"), 1536)
        self.assertEqual(_max_tokens_for_teacher("deepseek-reasoner"), 1536)
        self.assertEqual(_max_tokens_for_teacher("unsloth/Qwen2.5-Coder-32B-Instruct-bnb-4bit"), 768)

        # 3) Lightweight {"edits":[...]} inside <think>...</think> + "path" alias hydrates cleanly
        raw_lw = (
            "<think>Let me replace the passthrough with EWMA.</think>\n"
            + json.dumps(
                {
                    "edits": [
                        {
                            "path": repo.rel_path,
                            "search": repo.mock_clean_search,
                            "replace": repo.mock_clean_replace,
                        }
                    ],
                    "preflight_notes": "Added causal EWMA.",
                }
            )
        )
        parsed_lw, err_lw = _parse_tech_edit_from_raw(
            raw_lw, spec=repo, iter_id="iter-lw-1", teacher_id="unsloth/DeepSeek-R1-Distill-Qwen-32B-bnb-4bit"
        )
        self.assertEqual(err_lw, "")
        self.assertIsNotNone(parsed_lw)
        assert parsed_lw is not None
        self.assertEqual(parsed_lw.touched_files, [repo.rel_path])
        self.assertEqual(verify_candidate_in_sandbox(repo, parsed_lw).label, "APPROVE")

        # 4) Single-edit dict {"search":..., "replace":...} hydrates using spec.rel_path
        raw_single = json.dumps({"search": repo.mock_clean_search, "replace": repo.mock_clean_replace})
        parsed_s, err_s = _parse_tech_edit_from_raw(raw_single, spec=repo, iter_id="iter-lw-2")
        self.assertEqual(err_s, "")
        assert parsed_s is not None
        self.assertEqual(parsed_s.edits[0].file, repo.rel_path)

        # 5) --max-wall-minutes halts cleanly and flushes summary/JSONL
        with tempfile.TemporaryDirectory() as tmp:
            w_dir = Path(tmp) / "wall_halt"
            w_sum = run_multi_teacher_harvest(
                output_dir=w_dir,
                backend="dry_run",
                num_repos=6,
                pass_k=2,
                max_wall_minutes=0.0,
                seed=42,
            )
            self.assertTrue(w_sum["stats"]["wall_clock_halted"])
            self.assertEqual(w_sum["stats"]["attempts_total"], 0)
            self.assertTrue((w_dir / "harvest_summary.json").is_file())
            self.assertTrue((w_dir / "role_a_teacher_harvest.jsonl").is_file())
            self.assertTrue((w_dir / "role_b_teacher_harvest.jsonl").is_file())

            # 6) Role B teacher harvest verification_code executes natively in score_tech_v2_completion() -> 1.0!
            ok_dir = Path(tmp) / "rlvr_check"
            run_multi_teacher_harvest(output_dir=ok_dir, backend="dry_run", num_repos=2, pass_k=2, seed=42)
            rb_rows = _load_jsonl(ok_dir / "role_b_teacher_harvest.jsonl")
            self.assertEqual(len(rb_rows), 2)
            for row in rb_rows:
                bd = score_tech_v2_completion(
                    row["messages"][-1]["content"],
                    editable_files=row["editable_files"],
                    allowlist_paths=row["allowlist_paths"],
                    hardware_profile=row["hardware_profile"],
                    verification_code=row["verification_code"],
                )
                self.assertTrue(bd.tests_passed, msg=f"RLVR oracle failed: {bd}")
                self.assertEqual(bd.total_reward, 1.0)


if __name__ == "__main__":
    unittest.main()
