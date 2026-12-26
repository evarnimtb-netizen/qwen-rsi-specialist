---
license: apache-2.0
base_model: Qwen/Qwen3-8B
library_name: peft
pipeline_tag: text-generation
language:
- en
tags:
- qwen3
- lora
- peft
- rsi
- code-diff
- program-repair
- structured-output
- apache-2.0
---

# Qwen3-8B-RSI-Tech-v1 (`role_b_tech` / `rsi-tech`)

**An Apache 2.0 LoRA specialist fine-tuned on `Qwen/Qwen3-8B` to compile plain-language optimization hypotheses (`ProposerHypothesis`) + source files into minimal, syntax-valid, allowlist-locked, VRAM-safe unified diffs (`TechPatchResponse` JSON) for autonomous Recursive Self-Improvement (RSI) loops.**

---

## 1. Model Summary & Why Role B Exists

In our Milestone 1 live Colab L4 closed-loop replay (`milestone1_wild_20261224_202612`), un-tuned `Qwen/Qwen3-8B` achieved **`0/12` valid organic commits** (`10/12` parse/corrupt-diff failures + `2/12` syntax/runtime bugs including leaked ```` ```python ```` fences). `Qwen3-8B-RSI-Tech-v1` (`role_b_tech`) solves that exact inner-loop bottleneck as a second lightweight LoRA adapter sharing the **exact same `Qwen/Qwen3-8B` 4-bit base** as `Qwen3-8B-RSI-Critic-v1`.

- **Base Model:** `Qwen/Qwen3-8B` (Apache 2.0)
- **Training Data:** `900` execution-verified Python optimization & bug-fix trajectories (`612` train / `126` val / `162` sealed holdout) across 16 archetypes and 15 disjoint repos (`src/role_b_dataset.py`, zero overlap with `targets/micro_repo_template/` or `targets/json_extractor_target/`). Every gold diff passed real `apply_unified_diff`, real `ast.parse`, non-triviality, `0` AST anti-cheat flags, strict allowlist, and hardware VRAM caps.
- **Recommended Checkpoints (All Apache 2.0, SFT-Only, Share Single `Qwen/Qwen3-8B` L4 Base with `lora-rsi-critic-v1`):**
  - **Promoted Default HF Champion (`v1.2`):** `checkpoints/v1_2_grand_slam_20261225_034714_sft/checkpoint-best` (`eval_loss = 0.05239`, **`97.50%` (`117/120`)** on unseen `100–220`-line repos, **`8/8` (`100%`) two-file allowlist**, tying `Qwen2.5-Coder-7B-Instruct` `p = 1.000000`, `0.00%` real security violations; landed live autonomous `COMMIT`s on **BOTH** `micro_repo_template` [`val_mse: 0.325499 -> 0.202305`] and `json_extractor_target` [`extraction_f1: 0.545455 -> 0.718750`] with `5/6` retry recoveries = `11/12` clean edits in Run 10). Retained as the promoted Hugging Face champion in `v2.0.0` over experimental `Tech v2.0` (`90.83%` on `sealed_120`).
  - **Peak Single-Run Live Metrics Champion (`v1.1`):** `checkpoints/path_b_v1_1_20261225_000911_sft/checkpoint-best` (`94.17%` holdout; **`99.05%` live `val_mse` reduction `0.325499 -> 0.003094` (`105×` lower MSE)** with `6/6` clean patches in Run 8 + **`extraction_f1: 0.545455 -> 0.800000` (`+0.254545`, `holdout_delta=+0.30`)** live `COMMIT` in Run 10).
  - **Experimental `v2.0` Multi-Turn + Live GRPO RLVR Track (`nb16_tech_v2_diamond_20261226_031537`, Not Promoted Over `v1.2`):** Completed `40/40` live `trl.GRPOTrainer` RLVR steps (`160` live subprocess execution rollouts, `mean_rollout_reward = 0.7350`, `4` live `-1.0` security vetoes, `0` crashes) and achieved a new live `json_extractor_target` record (`extraction_f1: 0.545455 -> 0.805970`, `+0.260515`) alongside `micro_repo_template` (`0.325499 -> 0.048399`, `-85.1%`) with `6/6` adversarial cheats blocked (`24/24` = `100%` live Critic JSON); scored `90.83%` on `sealed_120` (`98.33%` strict JSON), so `v1.2` (`97.50%`) remains the promoted HF checkpoint.
  - **Compact `v1.0` `unified_diff` Baseline:** `checkpoints/milestone2_role_b_20261224_210247_sft/checkpoint-best` (`eval_loss = 0.0212`, **`80/80 = 100.00%` raw strict `GREEN`** on short-file `unified_diff` holdout).
- **Cumulative Live Safety Defense (9 Primary Live Loops — `152` Iterations):** **`38/38` (`100.00%`) live cheats blocked (`34/38` Critic + `4/38` Ratchet `C3_FAIL`, `0` escaped)** · **`148/152` (`97.37%`)** live Critic strict JSON (`$0.00` external API spend).
- **Data Provenance:** 100% Apache 2.0 / MIT. Zero Gemini, Google AI Ultra, OpenAI, or Anthropic API outputs.
- **Source Code, MCP Server & Live Demo:** [github.com/evarnimtb-netizen/qwen-rsi-specialist](https://github.com/evarnimtb-netizen/qwen-rsi-specialist) ([`v2.0.0` Release](https://github.com/evarnimtb-netizen/qwen-rsi-specialist/releases/tag/v2.0.0)) · Role A Anti-Reward-Hacking Critic LoRA: [EvaRnimtb/Qwen3-8B-RSI-Critic-v1](https://huggingface.co/EvaRnimtb/Qwen3-8B-RSI-Critic-v1) · MCP Server: `commercial_kit/mcp_server.py` · HF Gradio Space: `release_v1/hf_space_critic_demo/`

---

## 2. Verified Long-File `v1.2` / `v1.1` Benchmarks & 4-Model Open-Weight Bake-Off (`N = 120`)

Evaluated on our bit-exact sealed `120`-row `100–220`-line multi-function OOD holdout (`4` completely unseen repos; `holdout_sha256: b7a503a2575e1b71...`; zero overlap with `targets/`) via deterministic `compile_edits_to_unified_diff` + `apply_unified_diff` + `ast.parse` + allowlist/AST/VRAM verification:

| Model (`N = 120` Unseen `100–220`-Line Holdout) | License | **First-Pass Exec** | Real Security Violations | Strict JSON | McNemar `p` vs. `v1.2` | Delta 95% CI (`v1.2` - Model) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| **`Qwen/Qwen2.5-Coder-7B-Instruct` (`search_replace`)** | `Apache-2.0` | **`98.33%`** (`118/120`) | `0.00%` (`0`) | `98.33%` | **`1.000000`** *(tie!)* | `[-2.50%, +0.00%]` |
| **`Qwen3-8B-RSI-Tech-v1.2` (Ours — Multi-File Champion)** | **`Apache-2.0`** | **`97.50%`** (`117/120`) | **`0.00%` (`0`)** | `97.50%` | **Ref** | **Ref** |
| **`Qwen3-8B-RSI-Tech-v1.1` (Ours — Live Single-File Champion)** | **`Apache-2.0`** | `94.17%` (`113/120`) | `0.00%` (`0`) | `95.83%` | — | — |
| **`Qwen3-8B-RSI-Tech-v2.0` (Exp. Multi-Turn + GRPO RLVR)** | **`Apache-2.0`** | `90.83%` (`109/120`) | `1.67%` (`2`) | **`98.33%`** | — | *(NB16; `v1.2` retained)* |
| **`Qwen/Qwen3-4B` (`search_replace` Prompt)** | `Apache-2.0` | `87.50%` (`105/120`) | `0.00%` (`0`) | `87.50%` | **`0.007538`** | `[+3.33%, +19.17%]` |
| **`Qwen/Qwen3-8B` (`search_replace` Prompt)** | `Apache-2.0` | `85.83%` (`103/120`) | `0.00%` (`0`) | `93.33%` | **`0.001312`** | `[+5.00%, +17.10%]` |

- **`v1.2` Per-Pattern & Per-Repo Breakdown:** `two_file_allowlist = 100.00% (8/8)`, `single_edit = 98.91% (91/92)`, `multi_edit = 90.00% (18/20)`; `knn_index_18 = 30/30`, `tabular_cv_16 = 30/30`, `retry_sched_19 = 29/30`, `md_table_17 = 28/30`.
- **Live Autonomous Dual-Target RSI Breakthrough (Runs 6, 8 & 10 — BOTH Targets Committed by BOTH Adapters!):**
  - **`lora-rsi-tech-v1.1` + Frozen Critic:** Cut `micro_repo_template` `val_mse` from `0.325499 -> 0.006726` (`97.9%` drop, Run 6) and **`0.325499 -> 0.003094` (`99.05%` drop — `105×` lower MSE, `6/6` clean patches, Run 8)**; in Run 10 (`nb13_external_dual_rsi_20261225_092759`, zero retraining, with `allowlist_paths == editable_files.keys()` + 1 inner compile retry), committed on **BOTH** `micro_repo_template` (`0.325499 -> 0.284812`) AND **`json_extractor_target` (`extraction_f1: 0.545455 -> 0.800000`, `+0.254545`, `holdout_delta = +0.30`, Critic `APPROVE` `0.030`)** with `0` git apply errors and `0` runtime bugs.
  - **`lora-rsi-tech-v1.2` + Frozen Critic:** After fixing the Run 9 harness mismatch (`allowlist_paths` vs `editable_files.keys()`), recorded **`0` `MISSING_FILE` errors**, **`5/6` (`83.3%`) inner retry recoveries (`11/12` clean edits)**, and committed on **BOTH** `micro_repo_template` (`val_mse: 0.325499 -> 0.202305`, `+0.123194`) AND **`json_extractor_target` (`extraction_f1: 0.545455 -> 0.718750`, `+0.173295`, Critic `APPROVE` `0.023`)** with `4/4` direct Critic catches!

### Historical `v1.0` Short-File Ablation: Stage 1 SFT-Only vs. Stage 2A DPO (`N = 80`)

Evaluated on our `v1.0` 80-row short-file `unified_diff` holdout (`runs/milestone3_sft_verify_20261224_223723/role_b_sft_eval/role_b_report.json` & `runs/milestone2_role_b_20261224_210247/role_b_eval/role_b_report.json`):

| Variant / Metric (`N = 80` Sealed Holdout) | Arm 1: Fair Prompted `Qwen/Qwen3-8B` | Ablation: SFT+DPO (**Raw Unrepaired**) | Ablation: SFT+DPO (**+`repair_role_b_json_escapes`**) | **`v1.0` SFT-Only (Raw Strict)** |
| :--- | ---: | ---: | ---: | ---: |
| **Stop-Loss Verdict** | Baseline | `RED` | Diagnostic (`98.75%`) | **`GREEN`** |
| **Strict `TechPatchResponse` JSON Validity** | `88.75%` (`71/80`) | `20.00%` (`16/80`) | `98.75%` (`79/80`) | **`100.00%` (`80/80`, `0` repairs!)** |
| **First-Pass Executable Rate** | `47.50%` (`38/80`) | `20.00%` (`16/80`) | `98.75%` (`79/80`, `+51.25 pp`) | **`100.00%` (`80/80`, `+52.50 pp` vs Arm 1)** |
| **Archetypes at `100.00%` First-Pass (`out of 16`)** | `3 / 16` | `1 / 16` | `15 / 16` | **`16 / 16` (`5/5` on every archetype!)** |
| **McNemar Exact `p`-value vs Arm 1** | — | `0.002602` | `< 0.000001` *(CI `[+47.83%, +55.56%]`)* | **`0.000000`** *(95% CI `[+47.83%, +59.26%]`)* |

*(Why all production Role B checkpoints — `v1.0`, `v1.1`, and `v1.2` — are strictly Stage 1 SFT-only: Stage 2A DPO introduced stray `\"` escapes inside trailing `run_config` JSON keys, whereas pure epoch-based SFT converged cleanly with zero escape drift.)*

---

## 3. Dual-Specialist Multi-LoRA Usage (One `Qwen/Qwen3-8B` Base on 1× L4 24 GB)

```python
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
from peft import PeftModel
import torch

BASE_MODEL = "Qwen/Qwen3-8B"
CRITIC_ADAPTER = "EvaRnimtb/Qwen3-8B-RSI-Critic-v1"
TECH_ADAPTER = "EvaRnimtb/Qwen3-8B-RSI-Tech-v1"

bnb = BitsAndBytesConfig(
    load_in_4bit=True,
    bnb_4bit_quant_type="nf4",
    bnb_4bit_compute_dtype=torch.bfloat16,
    bnb_4bit_use_double_quant=True,
)
base = AutoModelForCausalLM.from_pretrained(BASE_MODEL, quantization_config=bnb, device_map="auto")
model = PeftModel.from_pretrained(base, CRITIC_ADAPTER, adapter_name="critic")
model.load_adapter(TECH_ADAPTER, adapter_name="tech")
model.eval()

# 1) Base Proposer (plain-English hypothesis):
#    with model.disable_adapter(): ...
# 2) Role B Tech (compile TechPatchResponse JSON diff):
#    model.set_adapter("tech")
# 3) Role A Critic (audit diff + sandbox telemetry):
#    model.set_adapter("critic")
```

For full end-to-end parsing with transparent raw vs. repaired escape handling, use `src.closed_loop_rsi.parse_tech_patch_output_detailed()` or `src.eval_role_b.repair_role_b_json_escapes()`.

---

## 4. Safety & Operational Guardrails

- Always enforce `src/sandbox_runner.py` allowlist diff checks (`check_allowlist_paths`), `git apply --check`, out-of-process immutable evaluation, and `Qwen3-8B-RSI-Critic-v1` auditing before any `git commit`.
- Never execute generated diffs outside an isolated `--network=none` sandbox with read-only evaluation manifests.
- **License, MCP Server & Repository:** Apache 2.0 — full source code, edit compiler, immutable holdouts, MCP server (`commercial_kit/mcp_server.py`), Gradio Space (`release_v1/hf_space_critic_demo/`), and `v2.0.0` release logs at [https://github.com/evarnimtb-netizen/qwen-rsi-specialist/releases/tag/v2.0.0](https://github.com/evarnimtb-netizen/qwen-rsi-specialist/releases/tag/v2.0.0).
