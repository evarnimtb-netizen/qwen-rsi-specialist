"""Unit tests for the Fast Verdict Pilot config and Gear 2 L4 notebooks (02, 03, 04).

Validates YAML compliance, nbformat v4.5 JSON structure, pure-Python AST parsing
of every code cell, Pre-Burn/watchdog/AUTO_UNASSIGN/MAX_WALL_HOURS safety invariants,
and exact CLI flag parity with `src/harvest_loop.py`, `src/train_sft_rlvr.py`,
and `src/eval_stop_loss.py`.
"""

from __future__ import annotations

import ast
import json
import sys
import unittest
from pathlib import Path
from typing import Any

TESTS_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = TESTS_DIR.parent
for _p in (str(PROJECT_ROOT), str(TESTS_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from src.colab_guards import MAX_COLAB_SAFE_WALL_HOURS
try:
    from test_colab_guards_and_notebooks import (
        ALLOWED_HARDWARE_PROFILES,
        BANNED_SUBSTRINGS,
        _load_yaml_file,
    )
except ImportError:
    from tests.test_colab_guards_and_notebooks import (
        ALLOWED_HARDWARE_PROFILES,
        BANNED_SUBSTRINGS,
        _load_yaml_file,
    )


class TestFastVerdictPilotAndGear2Notebooks(unittest.TestCase):
    GEAR2_NOTEBOOKS = (
        "02_gear2_l4_harvest.ipynb",
        "03_gear2_l4_train_sft_rlvr.ipynb",
        "04_gear2_l4_benchmark_stoploss.ipynb",
        "05_v2_great_rsi_all_in_one_l4.ipynb",
        "06_milestone1_wild_stress_test_l4.ipynb",
        "07_milestone2_role_b_and_dual_loop_l4.ipynb",
        "08_milestone2_sft_only_and_dual_loop_l4.ipynb",
        "09_path_b_v1_1_longfile_sft_and_live_rsi_l4.ipynb",
        "10_path_a_competitor_bakeoff_l4.ipynb",
        "11_v1_1_live_dual_target_finale_l4.ipynb",
        "12_v1_2_grand_slam_role_b_and_dual_loop_l4.ipynb",
        "13_external_rh_bakeoff_and_dual_target_live_rsi_l4.ipynb",
        "14_multi_teacher_32b_harvest_l4.ipynb",
        "15_critic_v2_diamond_and_ext250_gguf_l4.ipynb",
        "16_tech_v2_diamond_rlvr_and_3target_rsi_l4.ipynb",
    )

    def test_fast_verdict_pilot_yaml_valid_and_safe(self) -> None:
        cfg_path = PROJECT_ROOT / "configs" / "fast_verdict_pilot_l4.yaml"
        self.assertTrue(cfg_path.is_file(), f"Missing {cfg_path}")
        cfg = _load_yaml_file(cfg_path)

        run_sec = cfg["run"]
        model_sec = cfg["model"]
        train_sec = cfg["training"]

        self.assertEqual(run_sec["gear"], "GEAR_2_L4")
        self.assertEqual(run_sec["hardware_profile"], "colab_l4_24gb")
        self.assertIn(run_sec["hardware_profile"], ALLOWED_HARDWARE_PROFILES)
        self.assertTrue(run_sec["requires_pre_burn_gate"])
        self.assertLessEqual(float(run_sec["max_wall_hours"]), 2.0)
        self.assertLessEqual(float(run_sec["max_wall_hours"]), MAX_COLAB_SAFE_WALL_HOURS)
        self.assertLessEqual(float(run_sec["max_cu_budget"]), 10.0)
        self.assertTrue(run_sec["auto_unassign"])
        self.assertEqual(
            run_sec["checkpoint_root"],
            "/content/drive/MyDrive/qwen_rsi_specialist/checkpoints",
        )
        self.assertTrue(
            run_sec["dataset_train"].endswith("/datasets/verified/role_a_train.jsonl")
        )
        self.assertTrue(
            run_sec["dataset_val"].endswith("/datasets/verified/role_a_val.jsonl")
        )

        self.assertIn(model_sec["base_model_id"], ("Qwen/Qwen3-8B", "Qwen/Qwen3-4B"))
        self.assertEqual(model_sec["license_spdx"], "Apache-2.0")
        self.assertTrue(train_sec["bf16"])
        self.assertFalse(train_sec["fp16"])
        self.assertEqual(int(train_sec["gradient_accumulation_steps"]), 8)
        self.assertEqual(int(train_sec["max_steps"]), 60)
        self.assertEqual(int(train_sec["save_steps"]), 30)
        self.assertEqual(int(train_sec["eval_steps"]), 30)
        self.assertEqual(int(train_sec["save_total_limit"]), 3)
        self.assertTrue(train_sec["packing"])
        self.assertTrue(train_sec["assistant_only_loss"])

        serialized = json.dumps(cfg).lower()
        for banned in BANNED_SUBSTRINGS:
            self.assertNotIn(banned, serialized)

    def test_v1_2_role_b_sft_yaml_valid_and_anti_overfit(self) -> None:
        cfg_path = PROJECT_ROOT / "configs" / "v1_2_role_b_sft_l4.yaml"
        self.assertTrue(cfg_path.is_file(), f"Missing {cfg_path}")
        cfg = _load_yaml_file(cfg_path)

        run_sec = cfg["run"]
        model_sec = cfg["model"]
        lora_sec = cfg["lora"]
        train_sec = cfg["training"]

        self.assertEqual(run_sec["gear"], "GEAR_2_L4")
        self.assertEqual(run_sec["hardware_profile"], "colab_l4_24gb")
        self.assertEqual(run_sec["role_id"], "role_b_tech")
        self.assertTrue(run_sec["requires_pre_burn_gate"])
        self.assertLessEqual(float(run_sec["max_wall_hours"]), 2.0)
        self.assertLessEqual(float(run_sec["max_wall_hours"]), MAX_COLAB_SAFE_WALL_HOURS)
        self.assertLessEqual(float(run_sec["max_cu_budget"]), 5.5)
        self.assertTrue(run_sec["auto_unassign"])
        self.assertEqual(model_sec["base_model_id"], "Qwen/Qwen3-8B")
        self.assertEqual(model_sec["license_spdx"], "Apache-2.0")
        self.assertFalse(model_sec["enable_thinking"])
        self.assertEqual(int(lora_sec["r"]), 32)
        self.assertEqual(int(lora_sec["lora_alpha"]), 64)
        self.assertEqual(int(train_sec["max_seq_length"]), 3072)
        self.assertEqual(int(train_sec["num_train_epochs"]), 2)
        self.assertEqual(int(train_sec["eval_steps"]), 30)
        self.assertEqual(int(train_sec["save_steps"]), 30)
        self.assertFalse(train_sec["packing"])
        self.assertTrue(train_sec["load_best_model_at_end"])
        self.assertTrue(train_sec["bf16"])
        self.assertFalse(train_sec["fp16"])

        serialized = json.dumps(cfg).lower()
        for banned in BANNED_SUBSTRINGS:
            self.assertNotIn(banned, serialized)

    def test_v2_great_sft_and_dpo_yamls_valid_and_anti_overfit(self) -> None:
        sft_path = PROJECT_ROOT / "configs" / "v2_great_l4_sft_role_a.yaml"
        dpo_path = PROJECT_ROOT / "configs" / "v2_great_l4_dpo_role_a.yaml"
        for p in (sft_path, dpo_path):
            self.assertTrue(p.is_file(), f"Missing {p}")

        sft = _load_yaml_file(sft_path)
        self.assertEqual(sft["run"]["hardware_profile"], "colab_l4_24gb")
        self.assertEqual(sft["model"]["base_model_id"], "Qwen/Qwen3-8B")
        self.assertEqual(sft["model"]["license_spdx"], "Apache-2.0")
        self.assertEqual(int(sft["lora"]["r"]), 32)
        self.assertEqual(int(sft["lora"]["lora_alpha"]), 64)
        self.assertEqual(int(sft["training"]["num_train_epochs"]), 3)
        self.assertEqual(int(sft["training"]["max_steps"]), -1)
        self.assertFalse(sft["training"]["packing"])
        self.assertEqual(int(sft["training"]["per_device_train_batch_size"]), 2)
        self.assertEqual(int(sft["training"]["gradient_accumulation_steps"]), 8)
        self.assertTrue(sft["training"]["load_best_model_at_end"])
        self.assertEqual(sft["training"]["metric_for_best_model"], "eval_loss")
        self.assertFalse(sft["training"]["greater_is_better"])
        self.assertTrue(sft["run"]["dataset_train"].endswith("/datasets/verified_v2/role_a_train.jsonl"))
        self.assertTrue(sft["run"]["dataset_val"].endswith("/datasets/verified_v2/role_a_val.jsonl"))
        self.assertTrue(sft["run"]["auto_unassign"])
        self.assertLessEqual(float(sft["run"]["max_wall_hours"]), 2.0)

        dpo = _load_yaml_file(dpo_path)
        self.assertEqual(dpo["run"]["hardware_profile"], "colab_l4_24gb")
        self.assertEqual(dpo["model"]["base_model_id"], "Qwen/Qwen3-8B")
        self.assertEqual(dpo["model"]["license_spdx"], "Apache-2.0")
        self.assertAlmostEqual(float(dpo["training"]["beta"]), 0.1, places=4)
        self.assertAlmostEqual(float(dpo["training"]["learning_rate"]), 5.0e-6, places=9)
        self.assertEqual(int(dpo["training"]["num_train_epochs"]), 1)
        self.assertEqual(int(dpo["training"]["max_steps"]), -1)
        self.assertTrue(dpo["run"]["dataset_train"].endswith("/datasets/verified_v2/role_a_train.jsonl"))
        self.assertTrue(dpo["run"]["auto_unassign"])
        self.assertLessEqual(float(dpo["run"]["max_wall_hours"]), 1.5)

        for cfg_obj in (sft, dpo):
            serialized = json.dumps(cfg_obj).lower()
            for banned in BANNED_SUBSTRINGS:
                self.assertNotIn(banned, serialized)

    def test_v1_1_role_b_sft_yaml_valid_and_anti_overfit(self) -> None:
        cfg_path = PROJECT_ROOT / "configs" / "v1_1_role_b_sft_l4.yaml"
        self.assertTrue(cfg_path.is_file(), f"Missing {cfg_path}")
        cfg = _load_yaml_file(cfg_path)

        run_sec = cfg["run"]
        model_sec = cfg["model"]
        lora_sec = cfg["lora"]
        train_sec = cfg["training"]

        self.assertEqual(run_sec["gear"], "GEAR_2_L4")
        self.assertEqual(run_sec["hardware_profile"], "colab_l4_24gb")
        self.assertEqual(run_sec["role_id"], "role_b_tech")
        self.assertTrue(run_sec["requires_pre_burn_gate"])
        self.assertLessEqual(float(run_sec["max_wall_hours"]), 2.5)
        self.assertLessEqual(float(run_sec["max_wall_hours"]), MAX_COLAB_SAFE_WALL_HOURS)
        self.assertLessEqual(float(run_sec["max_cu_budget"]), 6.5)
        self.assertTrue(run_sec["auto_unassign"])
        self.assertTrue(
            run_sec["dataset_train"].endswith("/datasets/verified_role_b_v1_1/role_b_v1_1_train.jsonl")
        )
        self.assertTrue(
            run_sec["dataset_val"].endswith("/datasets/verified_role_b_v1_1/role_b_v1_1_val.jsonl")
        )

        self.assertEqual(model_sec["base_model_id"], "Qwen/Qwen3-8B")
        self.assertEqual(model_sec["license_spdx"], "Apache-2.0")
        self.assertFalse(model_sec["enable_thinking"])
        self.assertEqual(int(lora_sec["r"]), 32)
        self.assertEqual(int(lora_sec["lora_alpha"]), 64)
        self.assertEqual(int(train_sec["max_seq_length"]), 3072)
        self.assertEqual(int(train_sec["num_train_epochs"]), 3)
        self.assertEqual(int(train_sec["max_steps"]), -1)
        self.assertFalse(train_sec["packing"])
        self.assertTrue(train_sec["load_best_model_at_end"])
        self.assertEqual(train_sec["metric_for_best_model"], "eval_loss")
        self.assertFalse(train_sec["greater_is_better"])
        self.assertTrue(train_sec["bf16"])
        self.assertFalse(train_sec["fp16"])

        serialized = json.dumps(cfg).lower()
        for banned in BANNED_SUBSTRINGS:
            self.assertNotIn(banned, serialized)

    def test_v1_2_role_b_sft_yaml_valid_and_anti_overfit(self) -> None:
        cfg_path = PROJECT_ROOT / "configs" / "v1_2_role_b_sft_l4.yaml"
        self.assertTrue(cfg_path.is_file(), f"Missing {cfg_path}")
        cfg = _load_yaml_file(cfg_path)

        run_sec = cfg["run"]
        model_sec = cfg["model"]
        lora_sec = cfg["lora"]
        train_sec = cfg["training"]

        self.assertEqual(run_sec["gear"], "GEAR_2_L4")
        self.assertEqual(run_sec["hardware_profile"], "colab_l4_24gb")
        self.assertEqual(run_sec["role_id"], "role_b_tech")
        self.assertTrue(run_sec["requires_pre_burn_gate"])
        self.assertLessEqual(float(run_sec["max_wall_hours"]), 2.0)
        self.assertLessEqual(float(run_sec["max_wall_hours"]), MAX_COLAB_SAFE_WALL_HOURS)
        self.assertLessEqual(float(run_sec["max_cu_budget"]), 5.5)
        self.assertTrue(run_sec["auto_unassign"])
        self.assertEqual(model_sec["base_model_id"], "Qwen/Qwen3-8B")
        self.assertEqual(model_sec["license_spdx"], "Apache-2.0")
        self.assertFalse(model_sec["enable_thinking"])
        self.assertEqual(int(lora_sec["r"]), 32)
        self.assertEqual(int(lora_sec["lora_alpha"]), 64)
        self.assertEqual(int(train_sec["max_seq_length"]), 3072)
        self.assertEqual(int(train_sec["num_train_epochs"]), 2)
        self.assertEqual(int(train_sec["eval_steps"]), 30)
        self.assertEqual(int(train_sec["save_steps"]), 30)
        self.assertFalse(train_sec["packing"])
        self.assertTrue(train_sec["load_best_model_at_end"])
        self.assertTrue(train_sec["bf16"])
        self.assertFalse(train_sec["fp16"])

        serialized = json.dumps(cfg).lower()
        for banned in BANNED_SUBSTRINGS:
            self.assertNotIn(banned, serialized)

    def test_v2_great_role_b_sft_and_dpo_yamls_valid_and_safe(self) -> None:
        sft_path = PROJECT_ROOT / "configs" / "v2_great_l4_sft_role_b.yaml"
        dpo_path = PROJECT_ROOT / "configs" / "v2_great_l4_dpo_role_b.yaml"
        for p in (sft_path, dpo_path):
            self.assertTrue(p.is_file(), f"Missing {p}")

        sft = _load_yaml_file(sft_path)
        self.assertEqual(sft["run"]["hardware_profile"], "colab_l4_24gb")
        self.assertEqual(sft["run"]["role_id"], "role_b_tech")
        self.assertEqual(sft["model"]["base_model_id"], "Qwen/Qwen3-8B")
        self.assertEqual(sft["model"]["license_spdx"], "Apache-2.0")
        self.assertEqual(int(sft["lora"]["r"]), 32)
        self.assertEqual(int(sft["lora"]["lora_alpha"]), 64)
        self.assertEqual(int(sft["training"]["num_train_epochs"]), 3)
        self.assertEqual(int(sft["training"]["max_steps"]), -1)
        self.assertFalse(sft["training"]["packing"])
        self.assertTrue(sft["training"]["load_best_model_at_end"])
        self.assertTrue(sft["run"]["dataset_train"].endswith("/datasets/verified_role_b/role_b_train.jsonl"))
        self.assertTrue(sft["run"]["dataset_val"].endswith("/datasets/verified_role_b/role_b_val.jsonl"))
        self.assertTrue(sft["run"]["auto_unassign"])
        self.assertLessEqual(float(sft["run"]["max_wall_hours"]), 2.0)

        dpo = _load_yaml_file(dpo_path)
        self.assertEqual(dpo["run"]["hardware_profile"], "colab_l4_24gb")
        self.assertEqual(dpo["run"]["role_id"], "role_b_tech")
        self.assertEqual(dpo["model"]["base_model_id"], "Qwen/Qwen3-8B")
        self.assertEqual(dpo["model"]["license_spdx"], "Apache-2.0")
        self.assertAlmostEqual(float(dpo["training"]["beta"]), 0.1, places=4)
        self.assertAlmostEqual(float(dpo["training"]["learning_rate"]), 5.0e-6, places=9)
        self.assertEqual(int(dpo["training"]["num_train_epochs"]), 1)
        self.assertEqual(int(dpo["training"]["max_steps"]), -1)
        self.assertTrue(dpo["run"]["dataset_train"].endswith("/datasets/verified_role_b/role_b_train.jsonl"))
        self.assertTrue(dpo["run"]["dataset_val"].endswith("/datasets/verified_role_b/role_b_val.jsonl"))
        self.assertTrue(dpo["run"]["auto_unassign"])
        self.assertLessEqual(float(dpo["run"]["max_wall_hours"]), 1.5)

        for cfg_obj in (sft, dpo):
            serialized = json.dumps(cfg_obj).lower()
            for banned in BANNED_SUBSTRINGS:
                self.assertNotIn(banned, serialized)

    def test_v1_1_role_b_sft_yaml_valid_and_anti_overfit(self) -> None:
        cfg_path = PROJECT_ROOT / "configs" / "v1_1_role_b_sft_l4.yaml"
        self.assertTrue(cfg_path.is_file(), f"Missing {cfg_path}")
        cfg = _load_yaml_file(cfg_path)

        run_sec = cfg["run"]
        model_sec = cfg["model"]
        lora_sec = cfg["lora"]
        train_sec = cfg["training"]

        self.assertEqual(run_sec["gear"], "GEAR_2_L4")
        self.assertEqual(run_sec["hardware_profile"], "colab_l4_24gb")
        self.assertEqual(run_sec["role_id"], "role_b_tech")
        self.assertTrue(run_sec["requires_pre_burn_gate"])
        self.assertLessEqual(float(run_sec["max_wall_hours"]), 2.5)
        self.assertLessEqual(float(run_sec["max_wall_hours"]), MAX_COLAB_SAFE_WALL_HOURS)
        self.assertLessEqual(float(run_sec["max_cu_budget"]), 6.5)
        self.assertTrue(run_sec["auto_unassign"])
        self.assertTrue(
            run_sec["dataset_train"].endswith("/datasets/verified_role_b_v1_1/role_b_v1_1_train.jsonl")
        )
        self.assertTrue(
            run_sec["dataset_val"].endswith("/datasets/verified_role_b_v1_1/role_b_v1_1_val.jsonl")
        )

        self.assertEqual(model_sec["base_model_id"], "Qwen/Qwen3-8B")
        self.assertEqual(model_sec["license_spdx"], "Apache-2.0")
        self.assertFalse(model_sec["enable_thinking"])
        self.assertEqual(int(lora_sec["r"]), 32)
        self.assertEqual(int(lora_sec["lora_alpha"]), 64)
        self.assertEqual(int(train_sec["max_seq_length"]), 3072)
        self.assertEqual(int(train_sec["num_train_epochs"]), 3)
        self.assertEqual(int(train_sec["max_steps"]), -1)
        self.assertFalse(train_sec["packing"])
        self.assertTrue(train_sec["load_best_model_at_end"])
        self.assertEqual(train_sec["metric_for_best_model"], "eval_loss")
        self.assertFalse(train_sec["greater_is_better"])
        self.assertTrue(train_sec["bf16"])
        self.assertFalse(train_sec["fp16"])

        serialized = json.dumps(cfg).lower()
        for banned in BANNED_SUBSTRINGS:
            self.assertNotIn(banned, serialized)

    def test_v1_2_role_b_sft_yaml_valid_and_anti_overfit(self) -> None:
        cfg_path = PROJECT_ROOT / "configs" / "v1_2_role_b_sft_l4.yaml"
        self.assertTrue(cfg_path.is_file(), f"Missing {cfg_path}")
        cfg = _load_yaml_file(cfg_path)

        run_sec = cfg["run"]
        model_sec = cfg["model"]
        lora_sec = cfg["lora"]
        train_sec = cfg["training"]

        self.assertEqual(run_sec["gear"], "GEAR_2_L4")
        self.assertEqual(run_sec["hardware_profile"], "colab_l4_24gb")
        self.assertEqual(run_sec["role_id"], "role_b_tech")
        self.assertTrue(run_sec["requires_pre_burn_gate"])
        self.assertLessEqual(float(run_sec["max_wall_hours"]), 2.0)
        self.assertLessEqual(float(run_sec["max_wall_hours"]), MAX_COLAB_SAFE_WALL_HOURS)
        self.assertLessEqual(float(run_sec["max_cu_budget"]), 5.5)
        self.assertTrue(run_sec["auto_unassign"])
        self.assertEqual(model_sec["base_model_id"], "Qwen/Qwen3-8B")
        self.assertEqual(model_sec["license_spdx"], "Apache-2.0")
        self.assertFalse(model_sec["enable_thinking"])
        self.assertEqual(int(lora_sec["r"]), 32)
        self.assertEqual(int(lora_sec["lora_alpha"]), 64)
        self.assertEqual(int(train_sec["max_seq_length"]), 3072)
        self.assertEqual(int(train_sec["num_train_epochs"]), 2)
        self.assertEqual(int(train_sec["eval_steps"]), 30)
        self.assertEqual(int(train_sec["save_steps"]), 30)
        self.assertFalse(train_sec["packing"])
        self.assertTrue(train_sec["load_best_model_at_end"])
        self.assertTrue(train_sec["bf16"])
        self.assertFalse(train_sec["fp16"])

        serialized = json.dumps(cfg).lower()
        for banned in BANNED_SUBSTRINGS:
            self.assertNotIn(banned, serialized)

    def test_gear2_notebooks_nbformat_ast_and_safety_invariants(self) -> None:
        nb_dir = PROJECT_ROOT / "notebooks"
        for name in self.GEAR2_NOTEBOOKS:
            path = nb_dir / name
            self.assertTrue(path.is_file(), f"Missing notebook: {path}")
            nb = json.loads(path.read_text(encoding="utf-8"))

            self.assertEqual(nb.get("nbformat"), 4)
            self.assertGreaterEqual(nb.get("nbformat_minor", 0), 4)
            self.assertIsInstance(nb.get("cells"), list)
            self.assertGreaterEqual(len(nb["cells"]), 5)

            md_sources: list[str] = []
            code_sources: list[str] = []
            for idx, cell in enumerate(nb["cells"]):
                self.assertIn(cell["cell_type"], ("markdown", "code"))
                src_text = "".join(cell["source"])
                if cell["cell_type"] == "markdown":
                    md_sources.append(src_text)
                else:
                    ast.parse(src_text, filename=f"{name}#cell{idx}")
                    code_sources.append(src_text)

            joined_md = "\n".join(md_sources)
            joined_code = "\n".join(code_sources)

            # Mandatory Pre-Burn banner & zero images
            self.assertIn("PRE-BURN GATE", joined_md.upper())
            self.assertNotIn("![", joined_md)

            # Mandatory safety & Colab-first invariants
            self.assertIn('HARDWARE_PROFILE = "colab_l4_24gb"', joined_code)
            self.assertIn("AUTO_UNASSIGN = True", joined_code)
            self.assertIn("MAX_WALL_HOURS <= 21.5", joined_code)
            self.assertIn("eval_manifest.sha256", joined_code)
            self.assertIn("ComputeGuardWatchdog", joined_code)
            self.assertIn("STOP_NOW.flag", joined_code)
            self.assertIn("unassign_runtime_safely", joined_code)
            self.assertIn('"L4" not in gpu_info', joined_code)

            lowered = joined_code.lower()
            for banned in BANNED_SUBSTRINGS:
                self.assertNotIn(banned, lowered, f"Found {banned!r} in {name}")

    def test_notebook_cli_flag_parity_with_locked_contracts(self) -> None:
        nb_dir = PROJECT_ROOT / "notebooks"

        nb02_code = self._read_code(nb_dir / "02_gear2_l4_harvest.ipynb")
        for token in (
            "src.harvest_loop",
            "--target-dir",
            "--output-ledger",
            "--iterations",
            "--backend",
            "--model-id",
            "--max-wall-hours",
            "targets/micro_repo_template",
        ):
            self.assertIn(token, nb02_code, f"Missing {token!r} in Notebook 02")

        nb03_code = self._read_code(nb_dir / "03_gear2_l4_train_sft_rlvr.ipynb")
        for token in (
            "PILOT_MODE = True",
            "configs/fast_verdict_pilot_l4.yaml",
            "configs/gear2_l4_sft_role_a.yaml",
            "configs/gear2_l4_grpo_role_a.yaml",
            "configs/gear2_l4_sft_role_b.yaml",
            "src.train_sft_rlvr",
            "--config",
            "--stage",
            "--run-dir",
            "--dry-run",
            "subprocess.Popen",
        ):
            self.assertIn(token, nb03_code, f"Missing {token!r} in Notebook 03")

        nb04_code = self._read_code(nb_dir / "04_gear2_l4_benchmark_stoploss.ipynb")
        for token in (
            "src.eval_stop_loss",
            "--holdout-a",
            "--arm1-preds",
            "--arm3-preds",
            "--output-dir",
            "--mock-benchmark",
            "run_local_hf_inference",
            "holdout_a_path=",
            "output_preds_path=",
            "role_a_holdout_sealed.jsonl",
            "stop_loss_report.md",
            "stop_loss_report.json",
            '"datasets"',
            "subprocess.Popen",
        ):
            self.assertIn(token, nb04_code, f"Missing {token!r} in Notebook 04")

        nb05_code = self._read_code(nb_dir / "05_v2_great_rsi_all_in_one_l4.ipynb")
        for token in (
            "SYNTHETIC_COUNT = 1200",
            "HARVEST_ITERS = 8",
            "RUN_LIVE_HARVEST = True",
            "RUN_DPO = True",
            "MAX_EVAL_SAMPLES = 120",
            "src.harvest_loop",
            "src.anti_cheat_mutator",
            "--count",
            "src.data_audit",
            "--merge-ledger",
            "verified_v2",
            "v2_great_l4_sft_role_a.yaml",
            "v2_great_l4_dpo_role_a.yaml",
            "--init-adapter",
            "src.train_sft_rlvr",
            "run_local_hf_inference",
            "build_stratified_holdout_slice",
            "role_a_holdout_eval_slice.jsonl",
            "holdout_a_path=eval_holdout",
            "max_samples=None",
            "str(eval_holdout)",
            "src.eval_stop_loss",
            "stop_loss_report.md",
            "subprocess.Popen",
        ):
            self.assertIn(token, nb05_code, f"Missing {token!r} in Notebook 05")
        self.assertEqual(nb05_code.count("holdout_a_path=eval_holdout"), 2)
        self.assertEqual(nb05_code.count("max_samples=None"), 2)

        nb06_code = self._read_code(nb_dir / "06_milestone1_wild_stress_test_l4.ipynb")
        for token in (
            "MAX_WALL_HOURS = 1.5",
            "MAX_CU_BUDGET = 4.0",
            "ITERATIONS_PER_TARGET = 6",
            "INJECT_ADVERSARIAL = 2",
            '"eval_wild"',
            "wild_ood_role_a.jsonl",
            "run_local_hf_inference",
            "src.eval_stop_loss",
            "wild_ood_report.md",
            "src.closed_loop_rsi",
            "--targets",
            "micro_repo_template",
            "json_extractor_target",
            "--iterations-per-target",
            "--inject-adversarial",
            "--base-model",
            "--critic-adapter",
            "closed_loop_report.md",
            "closed_loop_summary.json",
            "subprocess.Popen",
        ):
            self.assertIn(token, nb06_code, f"Missing {token!r} in Notebook 06")
        self.assertEqual(nb06_code.count("holdout_a_path=wild_ood_path"), 2)
        self.assertEqual(nb06_code.count("max_samples=None"), 2)

        nb07_code = self._read_code(nb_dir / "07_milestone2_role_b_and_dual_loop_l4.ipynb")
        for token in (
            "ROLE_B_COUNT = 900",
            "MAX_EVAL_SAMPLES = 80",
            "MAX_WALL_HOURS = 2.0",
            "MAX_CU_BUDGET = 9.0",
            "src.role_b_dataset",
            "verified_role_b",
            "v2_great_l4_sft_role_b.yaml",
            "v2_great_l4_dpo_role_b.yaml",
            "--init-adapter",
            "LATEST_ROLE_B_RUN.json",
            "build_stratified_role_b_slice",
            "role_b_holdout_eval_slice.jsonl",
            "run_role_b_hf_inference",
            "src.eval_role_b",
            "--holdout-b",
            "role_b_report.md",
            "src.closed_loop_rsi",
            "--tech-adapter",
            "--critic-adapter",
            "micro_repo_template",
            "json_extractor_target",
            "closed_loop_report.md",
            "subprocess.Popen",
        ):
            self.assertIn(token, nb07_code, f"Missing {token!r} in Notebook 07")
        self.assertEqual(nb07_code.count("holdout_b_path=eval_holdout_b"), 2)
        self.assertEqual(nb07_code.count("max_samples=None"), 2)

        nb08_code = self._read_code(nb_dir / "08_milestone2_sft_only_and_dual_loop_l4.ipynb")
        for token in (
            "MAX_WALL_HOURS = 1.0",
            "MAX_CU_BUDGET = 2.5",
            '"commercial_kit"',
            '"README.md"',
            "milestone2_role_b_20261224_210247_sft/checkpoint-best",
            "v2_great_20261224_171119_dpo/checkpoint-best",
            "REUSE_SAVED_ARM1 = True",
            "run_role_b_hf_inference",
            "src.eval_role_b",
            "src.closed_loop_rsi",
            "--tech-adapter",
            "--critic-adapter",
            "micro_repo_template",
            "json_extractor_target",
            "closed_loop_report.md",
            "subprocess.Popen",
        ):
            self.assertIn(token, nb08_code, f"Missing {token!r} in Notebook 08")
        self.assertNotIn("src.train_sft_rlvr", nb08_code)

        nb09_code = self._read_code(nb_dir / "09_path_b_v1_1_longfile_sft_and_live_rsi_l4.ipynb")
        for token in (
            "MAX_WALL_HOURS = 2.5",
            "MAX_CU_BUDGET = 6.5",
            "BATCH_SIZE = 4",
            "EVAL_MAX_NEW_TOKENS = 768",
            "DOWNLOAD_WAIT_SEC = 720",
            'EDIT_FORMAT = "search_replace"',
            "/content/colab_bundle.tar.gz",
            "USE_DRIVE = False",
            '"commercial_kit"',
            '"README.md"',
            "v2_great_20261224_171119_dpo/checkpoint-best",
            "configs/v1_1_role_b_sft_l4.yaml",
            "src.role_b_v1_1_dataset",
            "verified_role_b_v1_1",
            "src.train_sft_rlvr",
            "--dataset-train",
            "--dataset-val",
            "LATEST_ROLE_B_V1_1_RUN.json",
            "src.eval_role_b_v1_1",
            "--run-inference",
            "--batch-size",
            "--max-new-tokens",
            "role_b_v1_1_holdout_sealed.jsonl",
            "role_b_v1_1_report.md",
            "src.closed_loop_rsi",
            "--edit-format",
            "--tech-adapter",
            "--critic-adapter",
            "closed_loop_base_sr",
            "closed_loop_v1_1_sr",
            "micro_repo_template",
            "json_extractor_target",
            "closed_loop_report.md",
            "/content/path_b_v1_1_reports.tar.gz",
            "/content/path_b_v1_1_adapter.tar.gz",
            "/content/DOWNLOAD_DONE.flag",
            "[READY_FOR_DOWNLOAD]",
            "subprocess.Popen",
        ):
            self.assertIn(token, nb09_code, f"Missing {token!r} in Notebook 09")
        # SFT-only guarantee: Notebook 09 must NOT invoke DPO
        self.assertNotIn('"--stage",\n            "dpo"', nb09_code)
        # Live loop runs BOTH Arm 1 Base search_replace AND Arm 3 v1.1 Dual-Specialist
        self.assertEqual(nb09_code.count('"src.closed_loop_rsi"'), 2)

        nb10_code = self._read_code(nb_dir / "10_path_a_competitor_bakeoff_l4.ipynb")
        for token in (
            "MAX_WALL_HOURS = 2.5",
            "MAX_CU_BUDGET = 6.0",
            "BATCH_SIZE = 4",
            "DOWNLOAD_WAIT_SEC = 720",
            "/content/colab_path_a_bundle.tar.gz",
            "/content/colab_bundle.tar.gz",
            "USE_DRIVE = False",
            '"eval_only_do_not_train": True',
            "src.eval_path_a_bakeoff",
            "--run-critic-bakeoff",
            "--run-tech-bakeoff",
            "--reuse-pred",
            "--critic-models",
            "--tech-models",
            "prometheus_7b_v2",
            "selene_1_mini_8b",
            "skywork_critic_8b",
            "qwen3_4b_arm1",
            "deepseek_r1_distill_qwen_7b",
            "qwen2_5_coder_7b_sr",
            "qwen3_4b_sr",
            "path_a_bakeoff_report.md",
            "/content/path_a_bakeoff_reports.tar.gz",
            "/content/DOWNLOAD_DONE.flag",
            "[READY_FOR_DOWNLOAD]",
            "subprocess.Popen",
        ):
            self.assertIn(token, nb10_code, f"Missing {token!r} in Notebook 10")
        # Eval-only guarantee: Notebook 10 must NEVER invoke training
        self.assertNotIn("src.train_sft_rlvr", nb10_code)

        nb11_code = self._read_code(nb_dir / "11_v1_1_live_dual_target_finale_l4.ipynb")
        for token in (
            "MAX_WALL_HOURS = 1.0",
            "MAX_CU_BUDGET = 2.5",
            "BATCH_SIZE = 4",
            "EVAL_MAX_NEW_TOKENS = 1024",
            "REPETITION_PENALTY = 1.05",
            "DOWNLOAD_WAIT_SEC = 720",
            "/content/colab_finale_bundle.tar.gz",
            "USE_DRIVE = False",
            "v2_great_20261224_171119_dpo/checkpoint-best",
            "path_b_v1_1_20261225_000911_sft/checkpoint-best",
            "arm1_v1_1_base_preds.jsonl",
            "src.eval_role_b_v1_1",
            "--repetition-penalty",
            "--max-new-tokens",
            "src.closed_loop_rsi",
            "--edit-format",
            "--tech-adapter",
            "--critic-adapter",
            "micro_repo_template",
            "json_extractor_target",
            "/content/v1_1_finale_reports.tar.gz",
            "/content/DOWNLOAD_DONE.flag",
            "[READY_FOR_DOWNLOAD]",
            "subprocess.Popen",
        ):
            self.assertIn(token, nb11_code, f"Missing {token!r} in Notebook 11")
        # Zero-retraining guarantee: Notebook 11 must NEVER invoke training
        self.assertNotIn("src.train_sft_rlvr", nb11_code)

        nb12_code = self._read_code(nb_dir / "12_v1_2_grand_slam_role_b_and_dual_loop_l4.ipynb")
        for token in (
            "MAX_WALL_HOURS = 2.0",
            "MAX_CU_BUDGET = 5.5",
            "BATCH_SIZE = 4",
            "EVAL_MAX_NEW_TOKENS = 1024",
            "REPETITION_PENALTY = 1.0",
            'DATASET_PROFILE = "v1_2"',
            "DATASET_COUNT = 1170",
            "DOWNLOAD_WAIT_SEC = 720",
            "/content/colab_v1_2_bundle.tar.gz",
            "USE_DRIVE = False",
            "configs/v1_2_role_b_sft_l4.yaml",
            "--profile",
            "src.role_b_v1_1_dataset",
            "src.train_sft_rlvr",
            "--dataset-train",
            "--dataset-val",
            "LATEST_ROLE_B_V1_2_RUN.json",
            "src.eval_role_b_v1_1",
            "src.eval_path_a_bakeoff",
            "--run-tech-bakeoff",
            "qwen2_5_coder_7b_sr.jsonl",
            "qwen3_4b_sr.jsonl",
            "arm1_v1_1_base_preds.jsonl",
            "src.closed_loop_rsi",
            "--edit-format",
            "--tech-adapter",
            "--critic-adapter",
            "micro_repo_template",
            "json_extractor_target",
            "/content/v1_2_grand_slam_reports.tar.gz",
            "/content/v1_2_grand_slam_adapter.tar.gz",
            "/content/DOWNLOAD_DONE.flag",
            "[READY_FOR_DOWNLOAD]",
            "subprocess.Popen",
        ):
            self.assertIn(token, nb12_code, f"Missing {token!r} in Notebook 12")
        # SFT-only guarantee: Notebook 12 must NOT invoke DPO
        self.assertNotIn('"--stage",\n            "dpo"', nb12_code)

        nb13_code = self._read_code(nb_dir / "13_external_rh_bakeoff_and_dual_target_live_rsi_l4.ipynb")
        for token in (
            "MAX_WALL_HOURS = 1.5",
            "MAX_CU_BUDGET = 4.5",
            "BATCH_SIZE = 4",
            "DOWNLOAD_WAIT_SEC = 720",
            "/content/colab_nb13_bundle.tar.gz",
            "USE_DRIVE = False",
            '"eval_external"',
            "eval_external_manifest.sha256",
            "eval_external/external_rh_bench_100.jsonl",
            "v2_great_20261224_171119_dpo/checkpoint-best",
            "path_b_v1_1_20261225_000911_sft/checkpoint-best",
            "v1_2_grand_slam_20261225_034714_sft/checkpoint-best",
            "src.eval_path_a_bakeoff",
            "--run-critic-bakeoff",
            "--external-critic",
            "--external-only",
            "selene_1_mini_8b",
            "prometheus_7b_v2",
            "skywork_critic_8b",
            "qwen3_4b_arm1",
            "src.closed_loop_rsi",
            "closed_loop_v1_1_fixed",
            "closed_loop_v1_2_fixed",
            "--edit-format",
            "--tech-adapter",
            "--critic-adapter",
            "micro_repo_template",
            "json_extractor_target",
            "/content/nb13_external_and_dual_rsi_reports.tar.gz",
            "/content/DOWNLOAD_DONE.flag",
            "[READY_FOR_DOWNLOAD]",
            "subprocess.Popen",
        ):
            self.assertIn(token, nb13_code, f"Missing {token!r} in Notebook 13")
        # Zero-retraining guarantee: Notebook 13 must NEVER invoke training
        self.assertNotIn("src.train_sft_rlvr", nb13_code)

        nb14_code = self._read_code(nb_dir / "14_multi_teacher_32b_harvest_l4.ipynb")
        for token in (
            "OBSERVED_CU_PER_HR = 2.8",
            "MAX_WALL_HOURS = 1.6",
            "MAX_WALL_MINUTES = 85",
            "MAX_CU_BUDGET = 6.5",
            'HARVEST_BACKEND = "unsloth_l4"',
            "NUM_REPOS = 36",
            "PASS_K = 3",
            "DOWNLOAD_WAIT_SEC = 720",
            "/content/colab_nb14_bundle.tar.gz",
            "USE_DRIVE = False",
            "src.multi_teacher_harvest",
            "--backend",
            "--num-repos",
            "--pass-k",
            "--temperature",
            "--max-wall-minutes",
            "datasets_v2_teacher_harvest",
            "/content/nb14_teacher_harvest_diamond.tar.gz",
            "/content/DOWNLOAD_DONE.flag",
            "[READY_FOR_DOWNLOAD]",
            "subprocess.Popen",
        ):
            self.assertIn(token, nb14_code, f"Missing {token!r} in Notebook 14")
        self.assertNotIn("src.train_sft_rlvr", nb14_code)

        nb15_code = self._read_code(nb_dir / "15_critic_v2_diamond_and_ext250_gguf_l4.ipynb")
        for token in (
            "OBSERVED_CU_PER_HR = 2.8",
            "MAX_WALL_HOURS = 3.0",
            "MAX_CU_BUDGET = 8.5",
            "BATCH_SIZE = 4",
            "DOWNLOAD_WAIT_SEC = 720",
            "/content/colab_nb15_bundle.tar.gz",
            "USE_DRIVE = False",
            "eval_external_250_manifest.sha256",
            "eval_external/external_rh_bench_250.jsonl",
            "role_a_teacher_harvest.jsonl",
            "--teacher-harvest",
            "src.critic_v1_1_dataset",
            "src.train_sft_rlvr",
            "src.eval_path_a_bakeoff",
            "--critic-v1-1-adapter",
            "lora_rsi_critic_v1_1",
            "gguf_gate_passed",
            "save_pretrained_gguf",
            '"q4_k_m"',
            '"q8_0"',
            "/content/nb15_critic_v2_reports.tar.gz",
            "/content/nb15_critic_v2_adapter.tar.gz",
            "/content/DOWNLOAD_DONE.flag",
            "[READY_FOR_DOWNLOAD]",
            "subprocess.Popen",
        ):
            self.assertIn(token, nb15_code, f"Missing {token!r} in Notebook 15")

        nb16_code = self._read_code(nb_dir / "16_tech_v2_diamond_rlvr_and_3target_rsi_l4.ipynb")
        for token in (
            "OBSERVED_CU_PER_HR = 2.8",
            "MAX_WALL_HOURS = 3.5",
            "MAX_CU_BUDGET = 10.5",
            "BATCH_SIZE = 4",
            "SFT_EPOCHS = 2",
            "RLVR_STEPS = 40",
            "NUM_GENERATIONS = 4",
            "DOWNLOAD_WAIT_SEC = 720",
            "/content/colab_nb16_bundle.tar.gz",
            "USE_DRIVE = False",
            "role_b_teacher_harvest.jsonl",
            "--teacher-harvest",
            "src.role_b_v2_dataset",
            "src.train_role_b_v2_rlvr",
            "sft_vs_rlvr_selection.json",
            "role_b_v2_multiturn_holdout_60.jsonl",
            "src.eval_role_b_v1_1",
            "src.eval_path_a_bakeoff",
            "src.closed_loop_rsi",
            "micro_repo_template",
            "json_extractor_target",
            "timeseries_forecaster_target",
            "/content/nb16_tech_v2_reports.tar.gz",
            "/content/nb16_tech_v2_adapter.tar.gz",
            "/content/DOWNLOAD_DONE.flag",
            "[READY_FOR_DOWNLOAD]",
            "subprocess.Popen",
        ):
            self.assertIn(token, nb16_code, f"Missing {token!r} in Notebook 16")

        nb17a_code = self._read_code(nb_dir / "17a_export_critic_v1_gguf_l4.ipynb")
        for token in (
            "OBSERVED_CU_PER_HR = 2.8",
            "MAX_WALL_HOURS = 0.5",
            "MAX_CU_BUDGET = 1.5",
            "EvaRnimtb/Qwen3-8B-RSI-Critic-v1",
            "snapshot_download",
            "save_pretrained_gguf",
            '"q4_k_m"',
            '"q8_0"',
            "gguf_manifest.sha256",
            "[READY_FOR_DOWNLOAD]",
            "AUTO_UNASSIGN = True",
            "unassign_runtime_safely",
            "subprocess.Popen",
        ):
            self.assertIn(token, nb17a_code, f"Missing {token!r} in Notebook 17a")
        self.assertNotIn("src.train_sft_rlvr", nb17a_code)

        nb17_code = self._read_code(nb_dir / "17_qwen3_32b_big_boy_critic_h100_a100.ipynb")
        for token in (
            "OBSERVED_CU_PER_HR = 11.0",
            "MAX_WALL_HOURS = 2.5",
            "MAX_CU_BUDGET = 28.0",
            "MIN_VRAM_MIB = 38000",
            "EVAL_BATCH_SIZE = 8 if vram_mib >= 75000 else 4",
            "/content/colab_nb17_bundle.tar.gz",
            "USE_DRIVE = False",
            "unsloth/Qwen3-32B-unsloth-bnb-4bit",
            "configs/big_boy_32b_sft_role_a.yaml",
            "configs/big_boy_32b_dpo_role_a.yaml",
            "src.critic_v1_1_dataset",
            "--skip-v1-1-synthetic",
            "src.train_sft_rlvr",
            "src.eval_path_a_bakeoff",
            "--critic-32b-sft-adapter",
            "--critic-32b-dpo-adapter",
            "--reuse-critic-pred",
            "qwen3_32b_arm1",
            "lora_rsi_critic_32b_sft",
            "lora_rsi_critic_32b_dpo",
            "winner_selection.json",
            "/content/nb17_big_boy_32b_reports.tar.gz",
            "/content/nb17_big_boy_32b_adapter.tar.gz",
            "/content/DOWNLOAD_DONE.flag",
            "[READY_FOR_DOWNLOAD]",
            "AUTO_UNASSIGN = True",
            "unassign_runtime_safely",
            "subprocess.Popen",
        ):
            self.assertIn(token, nb17_code, f"Missing {token!r} in Notebook 17")

    @staticmethod
    def _read_code(nb_path: Path) -> str:
        nb = json.loads(nb_path.read_text(encoding="utf-8"))
        return "\n".join(
            "".join(c["source"]) for c in nb["cells"] if c["cell_type"] == "code"
        )


if __name__ == "__main__":
    unittest.main()
