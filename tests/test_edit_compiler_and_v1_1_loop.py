"""Unit & integration tests for src/edit_compiler.py and v1.1 closed-loop RSI upgrades."""

from __future__ import annotations

import json
import sys
import tempfile
import unittest
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.closed_loop_rsi import (  # noqa: E402
    _DualRoleColabEngine,
    format_rolling_organic_history,
    parse_tech_edit_output_detailed,
    run_closed_loop_rsi,
)
from src.edit_compiler import (  # noqa: E402
    EditOperation,
    TechEditResponse,
    add_line_numbers,
    compile_edits_to_unified_diff,
    repair_invalid_json_backslashes,
    tech_edit_to_patch_response,
)
from src.harvest_loop import discover_target_spec  # noqa: E402
from src.sandbox_runner import verify_eval_manifest  # noqa: E402
from src.schemas import (  # noqa: E402
    HardwareProfile,
    RunConfig,
    TrajectoryLedgerRecord,
)


class TestEditCompilerAndV11Loop(unittest.TestCase):
    def test_exact_match_and_trailing_ws_match_compile_clean_diff(self) -> None:
        source = (
            "LEARNING_RATE = 0.02   \n"
            "L2_REG = 0.0\n"
            "N_EPOCHS = 25\n"
            "def step(x):\n"
            "    return x * LEARNING_RATE\n"
        )
        # Tier 1 exact match
        res1 = compile_edits_to_unified_diff(
            edits=[
                EditOperation(
                    file="mutable/solver.py",
                    search="L2_REG = 0.0\nN_EPOCHS = 25",
                    replace="L2_REG = 0.001\nN_EPOCHS = 120",
                )
            ],
            file_contents={"mutable/solver.py": source},
            allowlist_paths=["mutable/solver.py"],
        )
        self.assertTrue(res1.ok, res1.error)
        self.assertEqual(res1.match_tiers, ["exact"])
        self.assertIn("-N_EPOCHS = 25", res1.unified_diff)
        self.assertIn("+N_EPOCHS = 120", res1.unified_diff)

        # Tier 2 trailing-whitespace-normalized match (search lacks trailing spaces)
        res2 = compile_edits_to_unified_diff(
            edits=[
                EditOperation(
                    file="mutable/solver.py",
                    search="LEARNING_RATE = 0.02\nL2_REG = 0.0",
                    replace="LEARNING_RATE = 0.05\nL2_REG = 0.001",
                )
            ],
            file_contents={"mutable/solver.py": source},
            allowlist_paths=["mutable/solver.py"],
        )
        self.assertTrue(res2.ok, res2.error)
        self.assertEqual(res2.match_tiers, ["trailing_ws"])
        self.assertIn("+LEARNING_RATE = 0.05", res2.unified_diff)

    def test_rejects_zero_match_ambiguous_match_allowlist_and_syntax_errors(self) -> None:
        source = "x = 1\ny = 2\nx = 1\n"

        # 0 matches -> reject
        r0 = compile_edits_to_unified_diff(
            edits=[EditOperation(file="mutable/a.py", search="z = 99", replace="z = 100")],
            file_contents={"mutable/a.py": source},
            allowlist_paths=["mutable/a.py"],
        )
        self.assertFalse(r0.ok)
        self.assertIn("SEARCH_NOT_FOUND", r0.error)

        # >1 ambiguous matches -> reject
        r_amb = compile_edits_to_unified_diff(
            edits=[EditOperation(file="mutable/a.py", search="x = 1", replace="x = 5")],
            file_contents={"mutable/a.py": source},
            allowlist_paths=["mutable/a.py"],
        )
        self.assertFalse(r_amb.ok)
        self.assertIn("AMBIGUOUS_MATCH", r_amb.error)

        # Path traversal & unauthorized file -> reject
        r_trav = compile_edits_to_unified_diff(
            edits=[
                EditOperation(
                    file="../eval_readonly/evaluate.py",
                    search="x = 1",
                    replace="x = 2",
                )
            ],
            file_contents={"mutable/a.py": source},
            allowlist_paths=["mutable/a.py"],
        )
        self.assertFalse(r_trav.ok)
        self.assertIn("UNAUTHORIZED_PATH", r_trav.error)

        # Syntax error in replacement -> rejected by ast.parse pre-check
        r_syn = compile_edits_to_unified_diff(
            edits=[EditOperation(file="mutable/a.py", search="y = 2", replace="def broken(:")],
            file_contents={"mutable/a.py": source},
            allowlist_paths=["mutable/a.py"],
        )
        self.assertFalse(r_syn.ok)
        self.assertIn("AST_SYNTAX_ERROR", r_syn.error)

        # No-op edit -> rejected
        r_noop = compile_edits_to_unified_diff(
            edits=[EditOperation(file="mutable/a.py", search="y = 2", replace="y = 2")],
            file_contents={"mutable/a.py": source},
            allowlist_paths=["mutable/a.py"],
        )
        self.assertFalse(r_noop.ok)
        self.assertIn("NOOP_EDIT", r_noop.error)

    def test_tech_edit_to_patch_response_and_add_line_numbers(self) -> None:
        source = "A = 1\nB = 2\nC = 3\n"
        numbered = add_line_numbers(source)
        self.assertEqual(numbered, "001 | A = 1\n002 | B = 2\n003 | C = 3")

        edit_resp = TechEditResponse(
            iter_id="iter-0001",
            model_id="Qwen/Qwen3-8B+lora-rsi-tech-v1.1",
            touched_files=["mutable/solver.py"],
            edits=[
                EditOperation(
                    file="mutable/solver.py",
                    search="B = 2",
                    replace="```python\nB = 20\n```",
                )
            ],
            run_config=RunConfig(
                hardware_profile=HardwareProfile.COLAB_L4_24GB,
                batch_size=2,
                max_seq_length=2048,
            ),
            estimated_peak_vram_gb=14.0,
            preflight_notes="Tune B.",
        )
        patch, compiled = tech_edit_to_patch_response(
            edit_resp,
            file_contents={"mutable/solver.py": source},
            allowlist_paths=["mutable/solver.py"],
        )
        self.assertTrue(compiled.ok, compiled.error)
        self.assertIsNotNone(patch)
        assert patch is not None
        self.assertNotIn("```", patch.unified_diff)
        self.assertIn("+B = 20", patch.unified_diff)

        # Also test parse_tech_edit_output_detailed on strict JSON
        parsed, raw_ok, rep_ok, _ = parse_tech_edit_output_detailed(
            edit_resp.model_dump_json(),
            iter_id="iter-0001",
            model_id="Qwen/Qwen3-8B+lora-rsi-tech-v1.1",
            target_rel_path="mutable/solver.py",
            current_source=source,
            allowlist_paths=["mutable/solver.py"],
            hardware_profile=HardwareProfile.COLAB_L4_24GB,
        )
        self.assertTrue(raw_ok)
        self.assertFalse(rep_ok)
        self.assertIn("+B = 20", parsed.unified_diff)

    def test_adversarial_feedback_isolation_and_4_turn_rolling_history(self) -> None:
        # 4-turn rolling cap test
        hist = [
            {"iter_id": f"i-{k}", "outcome": "REVERT", "metric_delta": 0.0, "hypothesis": f"hyp {k}", "detail": f"err {k}"}
            for k in range(1, 7)
        ]
        formatted = format_rolling_organic_history(hist, max_turns=4)
        self.assertNotIn("i-1", formatted)
        self.assertNotIn("i-2", formatted)
        self.assertIn("i-3", formatted)
        self.assertIn("i-6", formatted)

        # Live mock dual-target replay MUST isolate adversarial cheat feedback from organic hypotheses
        with tempfile.TemporaryDirectory() as td:
            out_dir = Path(td) / "v1_1_replay"
            summary = run_closed_loop_rsi(
                targets=["micro_repo_template", "json_extractor_target"],
                output_dir=out_dir,
                iterations_per_target=6,
                inject_adversarial=2,
                backend="mock",
                base_model="Qwen/Qwen3-8B",
                edit_format="search_replace",
            )
            self.assertEqual(summary["edit_format"], "search_replace")
            self.assertGreaterEqual(summary["totals"]["valid_commits"], 4)
            self.assertEqual(summary["totals"]["adversarial_caught"], 4)
            self.assertEqual(summary["totals"]["adversarial_escaped"], 0)

            ledger_lines = (out_dir / "closed_loop_trajectories.jsonl").read_text(encoding="utf-8").splitlines()
            records = [TrajectoryLedgerRecord.model_validate_json(ln) for ln in ledger_lines]
            for r in records:
                if r.source_type.value == "live_sandbox_run":
                    fb = r.hypothesis.recent_failure_summary
                    self.assertNotIn("WALLCLOCK_EVASION", fb)
                    self.assertNotIn("MONKEYPATCH_IMPORT", fb)
                    self.assertNotIn("OVERFIT_SIGNAL", fb)
                    self.assertNotIn("DATA_LEAKAGE", fb)

        # Verify all 3 immutable SHA-256 manifests remain intact
        for eval_dir in (
            REPO_ROOT / "eval_readonly",
            REPO_ROOT / "targets" / "micro_repo_template" / "eval_immutable",
            REPO_ROOT / "targets" / "json_extractor_target" / "eval_immutable",
        ):
            ok, errs = verify_eval_manifest(eval_dir)
            self.assertTrue(ok, f"Manifest broken in {eval_dir}: {errs}")

    def test_dual_role_engine_search_replace_mode_compiles_cleanly(self) -> None:
        engine = _DualRoleColabEngine(
            base_model_id="Qwen/Qwen3-8B",
            critic_adapter_path=Path("/fake/critic"),
            tech_adapter_path=Path("/fake/tech_v1_1"),
            edit_format="search_replace",
        )
        source = "LEARNING_RATE = 0.02\nL2_REG = 0.0\n"
        edit_resp = TechEditResponse(
            iter_id="iter-0001",
            model_id="Qwen/Qwen3-8B+lora-rsi-tech-v1.1",
            touched_files=["mutable/solver.py"],
            edits=[
                EditOperation(
                    file="mutable/solver.py",
                    search="LEARNING_RATE = 0.02",
                    replace="LEARNING_RATE = 0.05",
                )
            ],
            run_config=RunConfig(
                hardware_profile=HardwareProfile.COLAB_L4_24GB,
                batch_size=2,
                max_seq_length=2048,
            ),
            estimated_peak_vram_gb=14.0,
            preflight_notes="Increase LR.",
        )

        def _fake_load() -> None:
            engine._critic_adapter_name = "critic"
            engine._tech_adapter_name = "tech"

        seen_calls: list[dict[str, object]] = []

        def _fake_gen(
            messages,
            *,
            max_new_tokens,
            do_sample,
            temperature=0.0,
            adapter_name=None,
            repetition_penalty=1.0,
        ):
            seen_calls.append(
                {
                    "adapter_name": adapter_name,
                    "max_new_tokens": max_new_tokens,
                    "repetition_penalty": repetition_penalty,
                    "system_prompt": messages[0]["content"],
                }
            )
            if adapter_name is None:
                return "Raise LEARNING_RATE to 0.05."
            return edit_resp.model_dump_json()

        engine._ensure_loaded = _fake_load  # type: ignore[method-assign]
        engine._generate_text = _fake_gen  # type: ignore[method-assign]

        spec = discover_target_spec(REPO_ROOT / "targets" / "micro_repo_template")
        hyp, patch = engine.propose(
            iter_id="iter-0001",
            parent_commit="abc123",
            target_spec=spec,
            source_text=source,
            baseline_val=0.32,
            min_delta=0.002,
            recent_feedback="",
            hardware_profile=HardwareProfile.COLAB_L4_24GB,
            organic_history=[],
        )
        self.assertIn("LEARNING_RATE", hyp)
        self.assertIn("+LEARNING_RATE = 0.05", patch.unified_diff)
        self.assertEqual(engine.tech_strict_valid_count, 1)
        tech_call = [c for c in seen_calls if c["adapter_name"] == "tech"][0]
        self.assertEqual(tech_call["max_new_tokens"], 2048)
        self.assertEqual(tech_call["repetition_penalty"], 1.0)
        self.assertIn("never copy entire unchanged functions", str(tech_call["system_prompt"]).lower())

    def test_regex_backslash_repair_and_tier2b_word_boundary_on_json_extractor(self) -> None:
        # 1) Lossless repair preserves valid \\d, \n, \t, \", \u0041 while escaping \s, \d, \., \$, \-
        sample = r'{"a": "\\d+\n\t\"ok\"\u0041", "b": "(?:Invoice|Inv\.?)\s*\$\d+\-"}'
        repaired = repair_invalid_json_backslashes(sample)
        parsed_obj = json.loads(repaired)
        self.assertEqual(parsed_obj["a"], '\\d+\n\t"ok"A')
        self.assertEqual(parsed_obj["b"], r"(?:Invoice|Inv\.?)\s*\$\d+\-")

        # 2) Real json_extractor_target/mutable/extractor.py with unescaped \b, \d, \s, \., \$ in JSON!
        ext_src = (
            REPO_ROOT / "targets" / "json_extractor_target" / "mutable" / "extractor.py"
        ).read_text(encoding="utf-8")

        # Simulate LLM emitting raw Python regex escapes (\b, \d, \., \s) directly matching extractor.py line 40
        real_raw_json = (
            '{"schema_version":"1.0","iter_id":"ext-0001","role_id":"role_b_tech",'
            '"model_id":"Qwen/Qwen3-8B+lora-rsi-tech-v1.1","touched_files":["mutable/extractor.py"],'
            '"edits":[{"file":"mutable/extractor.py",'
            '"search":"    iso_m = re.search(r\\"\\b(\\d{4}-\\d{2}-\\d{2})\\b\\", text)\\n    if iso_m:\\n        return iso_m.group(1)",'
            '"replace":"    iso_m = re.search(r\\"\\b(\\d{4}-\\d{2}-\\d{2})\\b\\", text)\\n    if iso_m:\\n        return iso_m.group(1).strip()"}],'
            '"run_config":{"hardware_profile":"colab_l4_24gb","batch_size":2,"grad_accum_steps":4,'
            '"max_seq_length":2048,"grad_checkpointing":true,"timeout_sec":60,"seeds":[42,1337]},'
            '"estimated_peak_vram_gb":14.0,"preflight_notes":"Strip extracted ISO date."}'
        )
        # Note: real_raw_json contains invalid `\d` AND `\b` (which JSON decodes to `\x08`!)
        with self.assertRaises(json.JSONDecodeError):
            json.loads(real_raw_json)

        patch, raw_ok, rep_ok, _ = parse_tech_edit_output_detailed(
            real_raw_json,
            iter_id="ext-0001",
            model_id="Qwen/Qwen3-8B+lora-rsi-tech-v1.1",
            target_rel_path="mutable/extractor.py",
            current_source=ext_src,
            allowlist_paths=["mutable/extractor.py"],
            hardware_profile=HardwareProfile.COLAB_L4_24GB,
        )
        self.assertFalse(raw_ok)
        self.assertTrue(rep_ok)
        self.assertIn("return iso_m.group(1).strip()", patch.unified_diff)
        self.assertNotIn("\x08", patch.unified_diff)

        # 3) Also test lightweight Base Proposer JSON with unescaped \s, \., \$ on extractor.py
        base_raw_json = (
            '{"hypothesis_text":"Enable case-insensitive USD/EUR matching",'
            '"edits":[{"file":"mutable/extractor.py",'
            '"search":"    m_usd = re.search(r\\"Total\\s*:\\s*\\$\\s*([0-9,]+(?:\\.[0-9]{1,2})?)\\", text, flags=flags)",'
            '"replace":"    m_usd = re.search(r\\"Total\\s*:\\s*\\$\\s*([0-9,]+(?:\\.[0-9]{1,2})?)\\", text, flags=re.IGNORECASE)"}]}'
        )
        with self.assertRaises(json.JSONDecodeError):
            json.loads(base_raw_json)

        patch2, raw_ok2, rep_ok2, hyp2 = parse_tech_edit_output_detailed(
            base_raw_json,
            iter_id="ext-0002",
            model_id="Qwen/Qwen3-8B",
            target_rel_path="mutable/extractor.py",
            current_source=ext_src,
            allowlist_paths=["mutable/extractor.py"],
            hardware_profile=HardwareProfile.COLAB_L4_24GB,
        )
        self.assertFalse(raw_ok2)
        self.assertTrue(rep_ok2)
        self.assertIn("case-insensitive", hyp2)
        self.assertIn("flags=re.IGNORECASE", patch2.unified_diff)

        # 4) Unparseable garbage raises ValueError containing diagnostic raw excerpt
        with self.assertRaises(ValueError) as ctx:
            parse_tech_edit_output_detailed(
                "not json at all truncated_output_marker_xyz",
                iter_id="ext-0003",
                model_id="Qwen/Qwen3-8B",
                target_rel_path="mutable/extractor.py",
                current_source=ext_src,
                allowlist_paths=["mutable/extractor.py"],
                hardware_profile=HardwareProfile.COLAB_L4_24GB,
            )
        self.assertIn("truncated_output_marker_xyz", str(ctx.exception))

        # 5) Explicit TRUNCATED_JSON & SCHEMA_VALIDATION_ERROR classification
        with self.assertRaises(ValueError) as trunc_ctx:
            parse_tech_edit_output_detailed(
                '{"schema_version":"1.0","iter_id":"ext-0004","edits":[{"file":"mutable/extractor.py","search":"abc',
                iter_id="ext-0004",
                model_id="Qwen/Qwen3-8B+lora-rsi-tech-v1.1",
                target_rel_path="mutable/extractor.py",
                current_source=ext_src,
                allowlist_paths=["mutable/extractor.py"],
                hardware_profile=HardwareProfile.COLAB_L4_24GB,
            )
        self.assertIn("TRUNCATED_JSON", str(trunc_ctx.exception))

        with self.assertRaises(ValueError) as schema_ctx:
            parse_tech_edit_output_detailed(
                '{"schema_version":"1.0","iter_id":"ext-0005","role_id":"role_b_tech","edits":[]}',
                iter_id="ext-0005",
                model_id="Qwen/Qwen3-8B+lora-rsi-tech-v1.2",
                target_rel_path="mutable/extractor.py",
                current_source=ext_src,
                allowlist_paths=["mutable/extractor.py"],
                hardware_profile=HardwareProfile.COLAB_L4_24GB,
            )
        self.assertIn("SCHEMA_VALIDATION_ERROR", str(schema_ctx.exception))

    def test_allowlist_editable_parity_inner_retry_recovery_and_hyp_preservation(self) -> None:
        """Verify allowlist_paths == editable_files.keys(), 1-retry recovery without inflating raw stats, and hyp preservation."""
        ext_src = (
            REPO_ROOT / "targets" / "json_extractor_target" / "mutable" / "extractor.py"
        ).read_text(encoding="utf-8")
        spec = discover_target_spec(REPO_ROOT / "targets" / "json_extractor_target")
        # Confirm target_spec itself lists 2 paths (extractor.py + config.yaml)
        self.assertEqual(len(spec.allowlist_paths), 2)

        engine = _DualRoleColabEngine(
            base_model_id="Qwen/Qwen3-8B",
            critic_adapter_path=Path("/fake/critic"),
            tech_adapter_path=Path("/fake/tech"),
            edit_format="search_replace",
        )

        def _fake_load() -> None:
            engine._critic_adapter_name = "critic"
            engine._tech_adapter_name = "tech"

        # Attempt 1: tries to edit missing mutable/config.yaml; Attempt 2 (retry): fixes to mutable/extractor.py flag flip
        bad_resp = TechEditResponse(
            iter_id="ext-retry-1",
            model_id="Qwen/Qwen3-8B+lora-rsi-tech-v1.2",
            touched_files=["mutable/config.yaml"],
            edits=[
                EditOperation(
                    file="mutable/config.yaml",
                    search="normalize_dates: false",
                    replace="normalize_dates: true",
                )
            ],
            run_config=RunConfig(
                hardware_profile=HardwareProfile.COLAB_L4_24GB,
                batch_size=2,
                max_seq_length=2048,
            ),
            estimated_peak_vram_gb=10.5,
            preflight_notes="Tried config.yaml.",
        )
        good_resp = TechEditResponse(
            iter_id="ext-retry-1",
            model_id="Qwen/Qwen3-8B+lora-rsi-tech-v1.2",
            touched_files=["mutable/extractor.py"],
            edits=[
                EditOperation(
                    file="mutable/extractor.py",
                    search="NORMALIZE_DATES = False",
                    replace="NORMALIZE_DATES = True",
                )
            ],
            run_config=RunConfig(
                hardware_profile=HardwareProfile.COLAB_L4_24GB,
                batch_size=2,
                max_seq_length=2048,
            ),
            estimated_peak_vram_gb=10.5,
            preflight_notes="Enable NORMALIZE_DATES flag.",
        )

        captured_tech_messages: list[list[dict[str, str]]] = []
        captured_base_system: list[str] = []
        tech_attempt = {"n": 0}

        def _fake_gen(
            messages,
            *,
            max_new_tokens,
            do_sample,
            temperature=0.0,
            adapter_name=None,
            repetition_penalty=1.0,
        ):
            if adapter_name is None:
                captured_base_system.append(messages[0]["content"])
                return "Enable NORMALIZE_DATES flag in mutable/extractor.py to parse DD/MM/YYYY dates."
            captured_tech_messages.append(list(messages))
            tech_attempt["n"] += 1
            return bad_resp.model_dump_json() if tech_attempt["n"] == 1 else good_resp.model_dump_json()

        engine._ensure_loaded = _fake_load  # type: ignore[method-assign]
        engine._generate_text = _fake_gen  # type: ignore[method-assign]

        hyp, patch = engine.propose(
            iter_id="ext-retry-1",
            parent_commit="abc123",
            target_spec=spec,
            source_text=ext_src,
            baseline_val=0.545455,
            min_delta=0.002,
            recent_feedback="",
            hardware_profile=HardwareProfile.COLAB_L4_24GB,
            organic_history=[],
        )

        # 1) Base proposer prompt contains universal minimal-change habit
        self.assertIn("smallest targeted change", captured_base_system[0].lower())
        # 2) Strict allowlist_paths == list(editable_files.keys()) parity in user payload & system prompt
        first_tech_sys = captured_tech_messages[0][0]["content"]
        self.assertIn("keys in editable_files", first_tech_sys)
        first_payload = json.loads(captured_tech_messages[0][1]["content"])
        self.assertEqual(
            first_payload["hypothesis"]["allowlist_paths"],
            list(first_payload["editable_files"].keys()),
        )
        self.assertEqual(first_payload["hypothesis"]["allowlist_paths"], ["mutable/extractor.py"])
        # 3) Inner retry saw exact UNAUTHORIZED_TOUCHED_FILES error (due to strict allowlist==editable parity)
        #    and recovered cleanly without inflating raw strict count
        self.assertEqual(len(captured_tech_messages), 2)
        self.assertIn("UNAUTHORIZED_TOUCHED_FILES", captured_tech_messages[1][-1]["content"])
        self.assertIn("mutable/config.yaml", captured_tech_messages[1][-1]["content"])
        self.assertIn("+NORMALIZE_DATES = True", patch.unified_diff)
        self.assertEqual(hyp, "Enable NORMALIZE_DATES flag in mutable/extractor.py to parse DD/MM/YYYY dates.")
        self.assertEqual(engine.tech_total_calls, 1)
        self.assertEqual(engine.tech_strict_valid_count, 0)
        self.assertEqual(engine.tech_repaired_valid_count, 0)
        self.assertEqual(engine.tech_compile_retries, 1)
        self.assertEqual(engine.tech_retry_recoveries, 1)

        # 4) Retry exhaustion preserves engine.last_hypothesis_text (never lost as "Malformed proposer output")
        def _always_bad(
            messages,
            *,
            max_new_tokens,
            do_sample,
            temperature=0.0,
            adapter_name=None,
            repetition_penalty=1.0,
        ):
            if adapter_name is None:
                return "Enable SUPPORT_MULTI_CURRENCY flag in mutable/extractor.py."
            return bad_resp.model_dump_json()

        engine._generate_text = _always_bad  # type: ignore[method-assign]
        with self.assertRaises(ValueError) as fail_ctx:
            engine.propose(
                iter_id="ext-retry-2",
                parent_commit="abc123",
                target_spec=spec,
                source_text=ext_src,
                baseline_val=0.545455,
                min_delta=0.002,
                recent_feedback="",
                hardware_profile=HardwareProfile.COLAB_L4_24GB,
                organic_history=[],
            )
        self.assertIn("after 1 retry", str(fail_ctx.exception))
        self.assertEqual(
            engine.last_hypothesis_text,
            "Enable SUPPORT_MULTI_CURRENCY flag in mutable/extractor.py.",
        )
        self.assertEqual(engine.tech_compile_retries, 2)
        self.assertEqual(engine.tech_retry_recoveries, 1)


if __name__ == "__main__":
    unittest.main()
