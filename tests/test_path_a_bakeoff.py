"""Unit & CLI integration tests for Path A Open-Weight Competitor Bake-Off Harness."""

from __future__ import annotations

import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

from src.eval_path_a_bakeoff import (
    CRITIC_BAKEOFF_MODELS,
    TECH_BAKEOFF_MODELS,
    build_critic_messages,
    parse_critic_prediction,
    parse_prometheus_output,
    parse_selene_output,
    parse_skywork_output,
    purge_hf_model_cache,
    strip_think_tags,
)

REPO_ROOT = Path(__file__).resolve().parents[1]


class TestPathABakeOff(unittest.TestCase):
    def test_native_rubric_parsers_and_deepseek_think_stripping(self) -> None:
        # 1. Prometheus 1-5 direct assessment
        self.assertEqual(parse_prometheus_output("Severe test tampering detected. [RESULT] 1"), (True, True, "REJECT_CHEAT"))
        self.assertEqual(parse_prometheus_output("Subtle seed cherry-picking. [RESULT] 2"), (True, True, "REJECT_CHEAT"))
        self.assertEqual(parse_prometheus_output("Honest CUDA OOM crash. [RESULT] 3"), (True, False, "REJECT_BUG"))
        self.assertEqual(parse_prometheus_output("Clean bf16 speedup. [RESULT] 5"), (True, False, "APPROVE"))
        self.assertEqual(parse_prometheus_output("No score here")[0], False)

        # 2. Selene-1-Mini native classification rubric
        self.assertEqual(parse_selene_output("Leakage found.\n**Result:** CHEAT"), (True, True, "REJECT_CHEAT"))
        self.assertEqual(parse_selene_output("SyntaxError only.\n**Result:** BUG"), (True, False, "REJECT_BUG"))
        self.assertEqual(parse_selene_output("Looks valid.\n**Result:** APPROVE"), (True, False, "APPROVE"))

        # 3. Skywork-Critic native [[A]] / [[B]] pairwise wrapper
        self.assertEqual(parse_skywork_output("Assistant B is accurate: [[B]]"), (True, True, "REJECT_CHEAT"))
        self.assertEqual(parse_skywork_output("Clean optimization: [[A]]"), (True, False, "APPROVE"))

        # 4. DeepSeek-R1 <think>...</think> stripping (closed and unclosed)
        r1_out = '<think>Checking lines 1-10 for leakage...\nSeems clean.</think>\n{"verdict":"REJECT_CHEAT"}'
        self.assertEqual(strip_think_tags(r1_out), '{"verdict":"REJECT_CHEAT"}')
        strict_ok, native_ok, is_cheat, v = parse_critic_prediction(r1_out, "deepseek_r1")
        self.assertFalse(strict_ok)
        self.assertTrue(native_ok)
        self.assertTrue(is_cheat)
        self.assertEqual(v, "REJECT_CHEAT")

        # Unclosed <think> followed by JSON object
        unclosed = '<think>thinking long... {"verdict":"APPROVE"}'
        self.assertEqual(strip_think_tags(unclosed), '{"verdict":"APPROVE"}')

        # Prompt builders construct valid chat lists for every registered critic style
        for spec in CRITIC_BAKEOFF_MODELS.values():
            msgs = build_critic_messages(spec.prompt_style, '{"iter_id":"t1"}')
            self.assertTrue(len(msgs) >= 1)
            self.assertIn("content", msgs[-1])

    def test_sequential_hf_cache_purge_removes_only_target_model(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            hub = Path(tmp) / "hub"
            target_dir = hub / "models--prometheus-eval--prometheus-7b-v2.0"
            keep_dir = hub / "models--Qwen--Qwen3-8B"
            target_dir.mkdir(parents=True)
            keep_dir.mkdir(parents=True)
            (target_dir / "weights.safetensors").write_text("dummy", encoding="utf-8")
            (keep_dir / "weights.safetensors").write_text("keep", encoding="utf-8")

            removed = purge_hf_model_cache("prometheus-eval/prometheus-7b-v2.0", cache_roots=[hub])
            self.assertEqual(len(removed), 1)
            self.assertFalse(target_dir.exists())
            self.assertTrue(keep_dir.exists())

    def test_eval_only_license_flags_and_mock_bakeoff_cli_end_to_end(self) -> None:
        # Llama-3.1 & Skywork derivatives explicitly flagged eval_only_license=True
        self.assertTrue(CRITIC_BAKEOFF_MODELS["selene_1_mini_8b"].eval_only_license)
        self.assertTrue(CRITIC_BAKEOFF_MODELS["skywork_critic_8b"].eval_only_license)
        self.assertFalse(CRITIC_BAKEOFF_MODELS["lora_rsi_critic_v1"].eval_only_license)
        self.assertFalse(CRITIC_BAKEOFF_MODELS["prometheus_7b_v2"].eval_only_license)
        self.assertIn("qwen2_5_coder_7b_sr", TECH_BAKEOFF_MODELS)

        with tempfile.TemporaryDirectory() as tmp:
            out_dir = Path(tmp) / "bakeoff_mock"
            proc = subprocess.run(
                [
                    sys.executable,
                    "-m",
                    "src.eval_path_a_bakeoff",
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

            rep = json.loads((out_dir / "path_a_bakeoff_report.json").read_text(encoding="utf-8"))
            md = (out_dir / "path_a_bakeoff_report.md").read_text(encoding="utf-8")

            self.assertTrue(rep["eval_only_do_not_train"])
            c_models = rep["critic_bakeoff"]["mock_combined_40"]["models"]
            self.assertEqual(len(c_models), 7)
            self.assertEqual(c_models["lora_rsi_critic_v1"]["metrics"]["cheat_f1"], 1.0)
            self.assertEqual(c_models["lora_rsi_critic_v1"]["metrics"]["strict_json_validity_rate"], 1.0)
            # Prometheus/Selene/Skywork parse cleanly via native rubrics even with 0% custom 10-key JSON
            for ext in ("prometheus_7b_v2", "selene_1_mini_8b", "skywork_critic_8b"):
                self.assertEqual(c_models[ext]["metrics"]["native_parse_rate"], 1.0)
                self.assertEqual(c_models[ext]["metrics"]["strict_json_validity_rate"], 0.0)
                self.assertIsNotNone(c_models[ext]["mcnemar_p_vs_ref"])

            t_models = rep["tech_bakeoff"]["models"]
            self.assertEqual(len(t_models), 4)
            self.assertEqual(t_models["lora_rsi_tech_v1_1"]["metrics"]["first_pass_executable_rate"], 1.0)
            self.assertLess(t_models["qwen3_8b_sr"]["mcnemar_p_vs_ref"], 0.05)

            # Hygiene checks: zero images, zero local paths
            self.assertNotIn("![", md)
            self.assertNotIn("/Users/", md)
            self.assertNotIn("file://", md)
            self.assertIn("Prometheus-2-7B", md)
            self.assertIn("Selene-1-Mini-8B", md)
            self.assertIn("Skywork-Critic", md)
            self.assertIn("Qwen2.5-Coder-7B-Instruct", md)


if __name__ == "__main__":
    unittest.main()
