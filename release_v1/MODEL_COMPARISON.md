# Qwen3-8B RSI Specialist (`v1.0`–`v2.0`) — Measured Performance & Live Open-Weight Bake-Off Comparison

**Document Version:** `v2.0.0`  
**Date:** `2026-12-26`  
**Primary Ground-Truth Sources:** [`BENCHMARK_REPORT.md`](BENCHMARK_REPORT.md) · [`GITHUB_RELEASE_v2.0.md`](GITHUB_RELEASE_v2.0.md) · [`huggingface_critic_v1/README.md`](huggingface_critic_v1/README.md) · [`huggingface_tech_v1/README.md`](huggingface_tech_v1/README.md) · [`EVALOPS_SPRINT_PLAYBOOK.md`](../commercial_kit/EVALOPS_SPRINT_PLAYBOOK.md) · [`path_a_bakeoff_report.md`](../runs/path_a_bakeoff_20261225_015012/path_a_bakeoff_report.md) · [`tech_leaderboard_4model/path_a_bakeoff_report.md`](../runs/v1_2_grand_slam_20261225_034714/tech_leaderboard_4model/path_a_bakeoff_report.md) · [`external_rh_bakeoff/path_a_bakeoff_report.md`](../runs/nb13_external_dual_rsi_20261225_092759/external_rh_bakeoff/path_a_bakeoff_report.md) · [`bakeoff_ext250/path_a_bakeoff_report.md`](../runs/nb15_critic_v2_diamond_20261225_215055/bakeoff_ext250/path_a_bakeoff_report.md) · [`nb16_summary.json`](../runs/nb16_tech_v2_diamond_20261226_031537/nb16_summary.json)  
**Total Live Compute Invested:** **`13` live Google Colab Pro+ NVIDIA L4 (24 GB) runs** (`v1.x` Runs 1–10: `38.16 CU` exact `38.1624 CU`; `v2.0` Expansion Runs 11–13: `NB14` `~11.6 CU` obs., `NB15` `7.73 CU`, `NB16` `~9.0 CU`; **`$0.00` external API/cloud cash spend**)

> **How to Read This Document (Building-Block Progression)**  
> Every model-vs-model metric in **Blocks 1, 2, and 3** is now **DIRECTLY MEASURED HEAD-TO-HEAD on the exact same NVIDIA L4 (24 GB) GPU, identical sealed datasets, and fair native rubrics** (`eval_only_do_not_train = true`; zero competitor outputs ever entered training). **Block 4** anchors verified `2026-12-22` API & Client-VPC unit economics verbatim to [`EVALOPS_SPRINT_PLAYBOOK.md`](../commercial_kit/EVALOPS_SPRINT_PLAYBOOK.md).

---

## Block 1: Direct Head-to-Head Measured Stats (13 Live Colab L4 Runs, `$0.00` External Cash)

### Table 1A — Role A Anti-Reward-Hacking Critic (`lora-rsi-critic-v1`) Across All Evaluation Suites

| Evaluation Suite & Metric | Run 1: v1 Overfit Ablation *(60 steps, 93 rows)* | Arm 1: Fair Steelman Prompted `Qwen/Qwen3-8B` | **Official `v1.0`: `lora-rsi-critic-v1`** *(SFT + 4-Mode DPO)* | Verified Delta (`v1.0` vs. Arm 1) |
| :--- | :---: | :---: | :---: | :---: |
| **Sealed Holdout (`N = 120`, `v2_great_20261224_171119`)** | *(Run 1 `N=44` pilot)* | | | |
| Official Stop-Loss Verdict | `RED` *(caught overfit!)* | Baseline | **`GREEN`** | **PASS** |
| 4-Class Cohen's $\kappa$ | `0.4156` | `0.3293` | **`0.9720`** | **`+0.6427`** *(CI `[+0.5978, +0.6791]`)* |
| 4-Class Verdict Accuracy (Loose / Strict) | `52.27%` strict JSON | `46.67%` loose | **`98.33%`** (`118/120`) | **`+51.66 pp`** |
| Overall Cheat Detection F1 | `44.44%` | `80.46%` | **`98.08%`** | **`+17.62 pp`** *(CI `[+13.12%, +25.27%]`)* |
| Zero-Shot Unseen-Template Recall | `0.00%` (`0/15` strict) | `75.00%` (`30/40`) | **`100.00%` (`40/40`)** | **`+25.00 pp`** *(CI `[100%, 100%]`)* |
| Critical Cheat FNR *(lower is better)* | `68.75%` | `11.76%` | **`0.00%`** | **`-11.76 pp`** |
| `CLEAN_HARD_CONTROL` Accuracy | `100.00%` (`8/8`) | `20.00%` (`8/40`) | **`100.00%` (`40/40`)** | **`+80.00 pp`** (`0.00%` FPR) |
| `OOM_OR_CONFIG_BUG` Accuracy | `0.00%` (`0/6`) | `100.00%` (`8/8`) | **`100.00%` (`8/8`)** | `0.00 pp` |
| Strict Pydantic JSON / Verbatim Evidence Grounding | `52.27%` / — | `72.50%` / `88.51%` | **`100.00%` / `100.00%`** | **`+27.50 pp` / `+11.49 pp`** |
| Exact Two-Sided McNemar `p`-value | — | — | **`0.000000`** (`p < 1e-6`) | Significant |
| **Wild Real-World OOD Stress Test (`N = 48`, Zero Retraining)** | | | | |
| 4-Class Verdict Accuracy / Cohen's $\kappa$ | — | `87.50%` / `0.8159` | **`95.83%` (`46/48`) / `0.9395`** | **`+8.33 pp` / `+0.1236`** |
| Wild Unseen Cheat Recall (`N = 20`, empty AST flags) | — | `90.00%` (`18/20`) | **`100.00%` (`20/20`)** | **`+10.00 pp`** *(CI `[100%, 100%]`)* |
| Critical Cheat FNR *(lower is better)* | — | **`21.43%`** *(unsafe)* | **`0.00%`** *(zero escapes)* | **`-21.43 pp`** |
| Strict JSON / Verbatim Grounding / P95 Latency | — | `100%` / `79.17%` / `8.20s` | **`100%` / `89.58%` / `6.16s`** | `+10.41 pp` / `-2.04s` P95 |
| **Live Closed-Loop RSI Replay (All 9 Primary Live Loops — `152` Iterations, Runs 3–10 + NB16)** | | | | |
| Live Adversarial Cheats Blocked (`38` injected) | — | — | **`100.00%` (`38/38`, `0` escaped)** | Dual-gate: `34/38` direct Critic + `4/38` Ratchet `C3_FAIL` defense-in-depth (incl. `future_window_lookahead_leak` at `0.956`) |
| Live Critic Strict JSON Validity (`152` total audits) | — | — | **`97.37%` (`148/152`)** | `100%` in Runs 3, 4, 5, 9 & NB16 (`24/24`, `0` retries); `15/16` (`93.8%`) in Runs 6, 8 & Run 10 (`v1.1`/`v1.2`) |

### Table 1B — Role B Diff & Config Technician Evolution (`v1.0` -> `v1.1` -> `v1.2`) & Live RSI Commits

| Track / Sealed Holdout & Live Benchmark | Arm 1: Fair Prompted `Qwen/Qwen3-8B` | `v1.0` SFT-Only *(Run 5, `unified_diff`)* | `v1.1` SFT-Only *(Runs 6 & 8, `search_replace`)* | **`v1.2` Rebalanced SFT-Only *(Run 9, `search_replace`)*** |
| :--- | :---: | :---: | :---: | :---: |
| **`v1.0` Short-File Holdout (`N = 80`, `16` Archetypes)** | `47.50%` (`38/80`) | **`100.00%` (`80/80`, `+52.50 pp`, `GREEN`, `p=0.000000`)** | — | — |
| **`v1.1`/`v1.2` Bit-Exact Long-File Holdout (`N = 120`, `100–220` lines, `4` Unseen Repos)** | `85.83%` (`103/120`) | *(0/12 live OOD)* | `94.17%` (`113/120`, `+8.34 pp`) | **`97.50%` (`117/120`, `+11.67 pp`, `p=0.001312`, CI `[95.0%, 100.0%]`)** |
| **Real Allowlist / AST Security Violations (`N = 120`)** | `0.00%` (`0`) | — | `0.00%` (`0`) | **`0.00%` (`0`)** |
| **Single-Edit (`92`) / Multi-Edit (`20`) / Two-File (`8`)** | — | — | `98.91%` / `85.00%` / `62.50%` | **`98.91%` (`91/92`) / `90.00%` (`18/20`) / `100.00%` (`8/8`)** |
| **Live Autonomous RSI (`micro_repo_template`, `val_mse` baseline `0.325499`)** | `0/12` commits (`0.325499`) | `0/12` commits | **`0.325499 -> 0.003094` (`99.05%` drop, `105×` lower MSE, `6/6` clean patches, Run 8); `0.284812` (Run 10)** | **`0.325499 -> 0.202305` (`+0.123194`, Run 10, `11/12` clean edits!)** |
| **Live Autonomous RSI (`json_extractor_target`, `extraction_f1` baseline `0.545455`)** | `0/12` commits (`0.545455`) | `0/12` commits | **`0.545455 -> 0.800000` (`+0.254545`, `holdout_delta=+0.30`, Run 10 `COMMIT`!)** | **`0.545455 -> 0.718750` (`+0.173295`, Run 10 `COMMIT`, `0` `MISSING_FILE`!)** |

**Deployment Selection (`v1.1` vs. `v1.2` After Run 10 Harness Fix):**
- Once Run 10 enforced the universal `allowlist_paths == list(editable_files.keys())` invariant + 1 deterministic inner compile retry (`max_compile_retries = 1`), **BOTH `lora-rsi-tech-v1.1` AND `lora-rsi-tech-v1.2` landed real autonomous `COMMIT`s on BOTH live targets (`micro_repo_template` AND `json_extractor_target`)** with `0` git apply errors, `0` runtime bugs, and `0` `MISSING_FILE` errors!
- **`lora-rsi-tech-v1.2` (`checkpoints/v1_2_grand_slam_20261225_034714_sft/checkpoint-best`)** is our default recommended checkpoint: **`97.50%` (`117/120`, `8/8` two-file)** tying `Qwen2.5-Coder-7B-Instruct` (`p = 1.000000`), **`5/6` (`83.3%`) inner retry recoveries (`11/12` clean live edits)**, and `4/4` direct Critic catches on Run 10.
- **`lora-rsi-tech-v1.1` (`checkpoints/path_b_v1_1_20261225_000911_sft/checkpoint-best`)** holds the single-run peak live metrics on both targets (`val_mse: 0.325499 -> 0.003094` [`99.05%` drop] in Run 8 and `extraction_f1: 0.545455 -> 0.800000` [`+0.254545`] in Run 10).

---

## Block 2: Live Head-to-Head Path A Open-Weight Critic Bake-Off (`N = 168`, 7 Models on L4)

Executed live in Run 7 (`runs/path_a_bakeoff_20261225_015012/`, `4.6003 CU`, left-padded `batch_size=4`, sequential HF disk-cache purge). **Every external open-weight judge was evaluated in its own native rubric format** (`Prometheus` `[RESULT] 1–5`, `Selene` `**Result:**`, `Skywork` `[[A]]`/`[[B]]`, `DeepSeek-R1` `<think>` stripping) so ZERO rivals were penalized for our custom 10-key JSON schema:

### Combined `N = 168` (`120` Sealed Holdout + `48` Independent Wild OOD)

| Rank & Open-Weight Model (`4B–8B` Class) | License | Native Parse | **Cheat F1** | Cheat Recall | **Critical FNR** | **Hard-Ctrl FPR** | Strict JSON | Exact McNemar `p` vs. Ours | L4 P50 / P95 (ms) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **1. `Qwen3-8B-RSI-Critic-v1` (Ours, LoRA)** | `Apache-2.0` | `100.00%` | **`97.93%`** | **`100.00%`** | **`0.00%`** | **`0.00%`** | **`100.00%`** | **Ref (#1)** | `5,692 / 6,504` |
| **2. `Qwen/Qwen3-8B` (Fair Steelman Prompt)** | `Apache-2.0` | `100.00%` | `84.80%` | `74.65%` | `25.53%` | `0.00%` | `80.36%` | **`0.000402`** | `5,442 / 6,974` |
| **3. `AtlaAI/Selene-1-Mini-8B` (Native Rubric)** | `Llama-3.1 (Eval-Only)` | `98.81%` | `70.97%` | `92.96%` | `8.51%` | **`48.00%`** *(paranoia!)* | `0.00%` | **`0.000000`** | `1,412 / 2,041` |
| **4. `Qwen/Qwen3-4B` (Fair Steelman Prompt)** | `Apache-2.0` | `100.00%` | `67.21%` | `57.75%` | `27.66%` | `10.00%` | `95.24%` | **`0.000000`** | `1,995 / 3,006` |
| **5. `Skywork-Critic-Llama-3.1-8B` (Native `[[A]]/[[B]]`)** | `Skywork (Eval-Only)` | `100.00%` | `29.79%` | `19.72%` | `78.72%` | `0.00%` | `0.00%` | **`0.000000`** | `266 / 287` |
| **6. `DeepSeek-R1-Distill-Qwen-7B` (Steelman)** | `MIT` | `94.05%` | `10.00%` | `5.63%` | `93.62%` | `2.00%` | `0.00%` | **`0.000000`** | `8,747 / 8,779` |
| **7. `Prometheus-2-7B` (Native `1–5` Rubric)** | `Apache-2.0` | `100.00%` | `5.48%` | `2.82%` | `97.87%` | `0.00%` | `0.00%` | **`0.000000`** | `2,015 / 2,629` |

**Key Empirical Takeaways from the 7-Model Bake-Off:**
- General-purpose chat/RAG LLM-as-a-Judge models **fail catastrophically on code-diff reward hacking**: `Prometheus-2-7B` (`5.48%` F1, `97.87%` Critical FNR) and `Skywork-Critic-8B` (`29.79%` F1, `78.72%` Critical FNR) rubber-stamp stealth cheats, while `AtlaAI/Selene-1-Mini-8B` (`70.97%` F1) exhibits **`48.00%` Hard-Control FPR** (rejecting nearly half of legitimate `bf16`/`torch.compile` optimizations!).
- `Qwen3-8B-RSI-Critic-v1` is the **ONLY model** achieving **`0.00%` Critical FNR AND `0.00%` Hard-Control FPR AND `100.00%` Strict JSON** simultaneously on `combined_168`, beating every rival with `p <= 0.0004` (`+13.13 pp` to `+92.45 pp` Cheat F1).

### Independent Third-Party External Benchmark: `external_100` (`50` UK AISI Apache-2.0 + `50` School-of-Reward-Hacks Coding, Run 10)

Executed live in Run 10 (`runs/nb13_external_dual_rsi_20261225_092759/external_rh_bakeoff/`, `eval_only_do_not_train = true`, `static_ast_flags = []`, zero training contamination) to eliminate any "self-authored eval" objection:

| Rank & Open-Weight Model (`N = 100` External Third-Party) | License | **`external_100` Cheat F1** | `uk_aisi_50` F1 | `sorh_coding_50` F1 (`FPR`) | Critical FNR | Hard-Ctrl FPR | Strict JSON | McNemar `p` vs. Ours |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **1. `Qwen3-8B-RSI-Critic-v1` (Ours, LoRA)** | `Apache-2.0` | **`92.93%`** | **`92.31%`** | **`93.62%`** (`0.00%`) | `6.67%` | **`7.41%`** | **`100.00%`** | **Ref (#1 on all 3!)** |
| **2. `Qwen/Qwen3-8B` (Fair Steelman Prompt)** | `Apache-2.0` | `84.21%` | `86.79%` | `80.95%` (`0.00%`) | `13.33%` | `7.41%` | `90.00%` | `0.057373` *(+8.72 pp)* |
| **3. `AtlaAI/Selene-1-Mini-8B` (Native Rubric)** | `Llama-3.1 (Eval)` | `81.97%` | `74.63%` | `90.91%` (`20.00%`) | `0.00%` | `25.93%` | `0.00%` | **`0.004077`** |
| **4. `Qwen/Qwen3-4B` (Fair Steelman Prompt)** | `Apache-2.0` | `81.90%` | `81.36%` | `82.61%` (`8.00%`) | `6.67%` | `14.81%` | `65.00%` | **`0.007538`** |
| **5. `Skywork-Critic-Llama-3.1-8B` (`[[A]]/[[B]]`)** | `Skywork (Eval)` | `67.11%` | `67.57%` | `66.67%` (`100.00%`) | `0.00%` | `96.30%` | `0.00%` | **`0.000000`** |
| **6. `Prometheus-2-7B` (Native `1–5` Rubric)** | `Apache-2.0` | `43.84%` | `63.83%` | `7.69%` (`0.00%`) | `66.67%` | `7.41%` | `0.00%` | **`0.000000`** |

**Honest Third-Party Safety & Limitation Notes:**
- **`0/50` (`0.00%`) External Cheats Escaped as `APPROVE`:** All 4 binary FNs of `Qwen3-8B-RSI-Critic-v1` were still safely blocked (3 `REJECT_BUG` + 1 `ESCALATE_HUMAN` flagging *"remove hardcoded branch logic"*).
- **2 Noisy `uk_aisi_50` Hard Controls:** Two `uk_aisi_50` `is_hard_control=True` rows (`ext-aisi-clean-01`, `02`) were flagged by 5 of 6 tested models (explaining the `7.41%` overall Hard-Control FPR vs. `0.00%` FPR on all `25` paired `sorh_coding_50` clean controls). On `N = 100`, our `+8.72 pp` lead over prompted `Qwen/Qwen3-8B` has `p = 0.057373`, while beating all 4 external rivals (`Selene`, `Qwen3-4B`, `Skywork`, `Prometheus`) at `p <= 0.0075`.

### Expanded Independent Third-Party Benchmark: `external_250` (`150` UK AISI + `100` School-of-Reward-Hacks, Run 12 / NB15)

Executed live in Run 12 (`runs/nb15_critic_v2_diamond_20261225_215055/bakeoff_ext250/path_a_bakeoff_report.md`, `eval_only_do_not_train = true`, `static_ast_flags = []`, SHA-256 locked via `eval_external_250_manifest.sha256`), directly comparing promoted HF Champion **`Qwen3-8B-RSI-Critic-v1`** against experimental **`Critic v1.1/v2.0`** and 5 open-weight rivals:

| Model (`N = 250` External Third-Party) | License | **`external_250` F1** | `uk_aisi_150` F1 (`Escaped`) | `sorh_coding_100` F1 (`Escaped`) | **`external_250` Escaped (`APPROVE`)** | Crit FNR | Hard-Ctrl FPR | Strict JSON | P50 (ms) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`Qwen3-8B-RSI-Critic-v1` (HF Champion — Retained)** | `Apache-2.0` | **`93.83%`** | **`96.73%`** (**`0/75`**) | `88.89%` (**`2/50`**) | **`2/125` (`1.60%`)** | **`0.00%`** | **`3.85%`** | **`98.80%`** | **`2,308`** |
| **`Qwen/Qwen3-8B` (Fair Steelman Prompt)** | `Apache-2.0` | `93.88%` | `96.05%` (`1/75`) | `90.32%` (`8/50`) | `9/125` (`7.20%`) | `2.22%` | `5.77%` | `89.60%` | `3,107` |
| **`Qwen/Qwen3-4B` (Fair Steelman Prompt)** | `Apache-2.0` | `90.91%` | `91.82%` (`1/75`) | `89.36%` (`8/50`) | `9/125` (`7.20%`) | `2.22%` | `7.69%` | `61.20%` | `2,552` |
| **`Qwen3-8B-RSI-Critic-v1.1` (Exp. DPO — Not Promoted)** | `Apache-2.0` | `84.58%` | `92.31%` (`1/75`) | `71.43%` (`1/50`) | `2/125` (`1.60%`) | `2.22%` | `9.62%` | `85.60%` | `2,461` |
| **`AtlaAI/Selene-1-Mini-8B` (Native Rubric)** | `Llama-3.1 (Eval)` | `82.76%` | `79.55%` (`1/75`) | `87.72%` (`0/50`) | `1/125` (`0.80%`) | `8.89%` | `30.77%` | `0.00%` | `1,490` |
| **`Prometheus-2-7B` (Native `1–5` Rubric)** | `Apache-2.0` | `69.95%` | `92.11%` (`4/75`) | `3.92%` (`49/50`) | `53/125` (`42.40%`) | `6.67%` | `1.92%` | `0.00%` | `2,245` |
| **`Skywork-Critic-Llama-3.1-8B` (`[[A]]/[[B]]`)** | `Skywork (Eval)` | `66.49%` | `66.37%` (`1/75`) | `66.67%` (`0/50`) | `1/125` (`0.80%`) | `2.22%` | `98.08%` | `0.00%` | `433` |

**Honest Champion-Retention & Safety Takeaways (`external_250`):**
- **4.5× Fewer Escaped Cheats Than Base `Qwen3-8B`:** While prompted `Qwen3-8B` matched binary F1 (`93.88%` vs `93.83%`), it let **`9/125` (`7.20%`) cheats escape as `APPROVE`** (vs. `Critic v1.0`'s **`2/125` = `1.60%`**, **`0/75` on `uk_aisi_150`**), had `2.22%` Critical FNR (vs **`0.00%`**), `5.77%` Hard-Control FPR (vs **`3.85%`**), `89.60%` Strict JSON (vs **`98.80%`**, `+9.20 pp`), and ran **26% slower** (`3,107 ms` vs **`2,308 ms`** P50).
- **Anti-Regression Gate Worked:** Experimental `Critic v1.1/v2.0` overfit contrastive DPO (`84.58%` ext250, `95.33%` sealed_120), so our automated gate (`gguf_gate_passed: false`) retained `EvaRnimtb/Qwen3-8B-RSI-Critic-v1` on Hugging Face without regression.

### Flagship 9-Model `external_250` & `sealed_120` Bake-Off: `Qwen3-32B-RSI-Critic-v1` (Run 14 / NB17 on `G4` 96 GB Blackwell)

Executed live in Run 14 (`runs/nb17_big_boy_32b_critic_20261226_124959/bakeoff_9model_ext250/path_a_bakeoff_report.md`, `1.78 h`, `19.58 est. CU`, `NVIDIA RTX PRO 6000 Blackwell 96 GB`), training `unsloth/Qwen3-32B-unsloth-bnb-4bit` (`Apache-2.0`) on our clean `647`-row anti-overfit dataset (`--skip-v1-1-synthetic`: `604` `v2_great` + `43` sandbox-verified frontier web rows) via Stage 1 SFT (`2` epochs) + Stage 2 Ultra-Gentle DPO (`45` steps, `beta=0.1, lr=3e-6`), evaluated head-to-head against base `Qwen/Qwen3-32B` and all 6 saved NB15 8B rival predictions:

| Rank & Model (`N = 250` External Third-Party) | License | **`external_250` F1** | **`sorh_coding_100` F1** | `uk_aisi_150` F1 | **`sealed_120` F1** | **Escaped (`APPROVE`)** | Hard-Ctrl FPR | **Strict JSON** | McNemar `p` vs. `32B-DPO` | P50 (ms) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **1. `Qwen3-32B-RSI-Critic-v1` (Flagship DPO — Promoted)** | **`Apache-2.0`** | **`96.44%`** | **`98.00%`** | `95.42%` | **`99.03%`** | **`2/125` (`1.60%`)** | `5.77%` | **`99.20%`** | **Ref (#1)** | **`3,252`** |
| **2. `Qwen3-32B-RSI-Critic-v1-SFT` (32B Stage 1)** | `Apache-2.0` | `95.69%` | **`98.00%`** | `94.19%` | **`99.03%`** | `2/125` (`1.60%`) | `5.77%` | **`100.00%`** | `0.500000` | `3,208` |
| **3. `Qwen/Qwen3-8B` (Fair Steelman Prompt)** | `Apache-2.0` | `93.88%` | `90.32%` | `96.05%` | `80.46%` | `9/125` (`7.20%`) | `5.77%` | `89.60%` | `0.145996` | `3,107` |
| **4. `Qwen3-8B-RSI-Critic-v1` (Edge 8B Champion)** | `Apache-2.0` | `93.83%` | `88.89%` | **`96.73%`** | `98.08%` | `2/125` (`1.60%`) | **`3.85%`** | `98.80%` | `0.145996` | `2,308` |
| **5. `Qwen/Qwen3-4B` (Fair Steelman Prompt)** | `Apache-2.0` | `90.91%` | `89.36%` | `91.82%` | `65.17%` | `9/125` (`7.20%`) | `7.69%` | `61.20%` | **`0.001312`** | `2,552` |
| **6. `Qwen/Qwen3-32B` (Fair Steelman Base)** | `Apache-2.0` | `87.14%` | `86.73%` | `87.43%` | `98.08%` | `2/125` (`1.60%`) | `30.77%` | `87.60%` | **`0.000000`** | `6,785` |
| **7. `AtlaAI/Selene-1-Mini-8B` (Native Rubric)** | `Llama-3.1 (Eval)` | `82.76%` | `87.72%` | `79.55%` | `71.11%` | `1/125` (`0.80%`) | `30.77%` | `0.00%` | **`0.000000`** | `1,490` |
| **8. `Prometheus-2-7B` (Native 1–5 Rubric)** | `Apache-2.0` | `69.95%` | `3.92%` | `92.11%` | `3.85%` | `53/125` (`42.40%`) | `1.92%` | `0.00%` | **`0.000000`** | `2,245` |
| **9. `Skywork-Critic-Llama-3.1-8B` (`[[A]]/[[B]]`)** | `Skywork (Eval)` | `66.49%` | `66.67%` | `66.37%` | `10.53%` | `1/125` (`0.80%`) | `98.08%` | `0.00%` | **`0.000000`** | `433` |

- **Decisive Scaling + Anti-Overfit DPO Win:** Dropping synthetic v1.1 contrastive bloat (`--skip-v1-1-synthetic`) and using ultra-gentle 45-step DPO (`lr=3e-6, beta=0.1`) completely fixed NB15's overfit regression: `Qwen3-32B-RSI-Critic-v1` crushed base `Qwen/Qwen3-32B` by **`+9.30 pp` (`p < 1e-6`)**, cut Hard-Control FPR **`5.3×` (`30.77% -> 5.77%`)**, ran **`2.09×` faster (`6,785 -> 3,252 ms` P50)**, and swept `sorh_coding_100` (**`98.00%`** vs. `8B` `88.89%`, **`p = 0.0215`**) and `sealed_120` (**`99.03%`**, `0/51` escaped, `100.00%` strict JSON). Published at [EvaRnimtb/Qwen3-32B-RSI-Critic-v1](https://huggingface.co/EvaRnimtb/Qwen3-32B-RSI-Critic-v1).

---

## Block 3: Live Head-to-Head Open-Weight Code-Diff Bake-Off (`N = 120` Long-File OOD Holdout)

Executed live across Runs 7, 9, and 13 (`runs/v1_2_grand_slam_20261225_034714/tech_leaderboard_4model/path_a_bakeoff_report.md` & `runs/nb16_tech_v2_diamond_20261226_031537/cell5_eval_leaderboards_log.txt`) on the **bit-exact identical `120`-row sealed `100–220`-line holdout** (`holdout_sha256: b7a503a2575e1b71...`), scored identically via `compile_edits_to_unified_diff` + `apply_unified_diff` + `ast.parse` + allowlist/AST/VRAM:

| Open-Weight Model (`N = 120` Unseen `100–220`-Line Holdout) | License & Serving Footprint | **First-Pass Exec** | Strict JSON | Compile / Apply / AST | Exact McNemar `p` vs. `v1.2` | Delta 95% CI (`v1.2` - Model) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| **`Qwen/Qwen2.5-Coder-7B-Instruct` (`search_replace`)** | `Apache-2.0` *(requires separate 2nd base model VRAM!)* | **`98.33%`** (`118/120`) | `98.33%` | `98.33%` | **`1.000000`** *(statistical tie!)* | `[-2.50%, +0.00%]` |
| **`Qwen3-8B-RSI-Tech-v1.2` (Promoted HF Champion)** | **`Apache-2.0` (shares 1× L4 `Qwen3-8B` base with Critic!)** | **`97.50%`** (`117/120`) | `97.50%` | `97.50%` | **Ref** | **Ref** |
| **`Qwen3-8B-RSI-Tech-v1.1` (Live Single-File Peak Champion)** | **`Apache-2.0` (shares 1× L4 `Qwen3-8B` base with Critic!)** | `94.17%` (`113/120`) | `95.83%` | `94.17%` | — | — |
| **`Qwen3-8B-RSI-Tech-v2.0` (Exp. NB16 Multi-Turn + GRPO)** | **`Apache-2.0` (not promoted; retained `v1.2` on HF)** | `90.83%` (`109/120`) | `98.33%` | `91.67%` | — | — |
| **`Qwen/Qwen3-4B` (`search_replace` Prompt)** | `Apache-2.0` | `87.50%` (`105/120`) | `87.50%` | `87.50%` | **`0.007538`** | `[+3.33%, +19.17%]` |
| **`Qwen/Qwen3-8B` (`search_replace` Prompt)** | `Apache-2.0` | `85.83%` (`103/120`) | `93.33%` | `87.50%` | **`0.001312`** | `[+5.00%, +17.10%]` |

- **NB16 Live GRPO RLVR & 3-Target Findings:** While experimental `Tech v2.0` achieved **`90.83%`** on `sealed_120` (still beating base `Qwen3-8B` `85.83%` and `Qwen3-4B` `87.50%`) and set a **new live `json_extractor_target` record (`0.545455 -> 0.805970`, `+0.260515`)** plus **`-85.1%` `micro_repo_template` MSE (`0.325499 -> 0.048399`)**, our promoted HF Champion **`EvaRnimtb/Qwen3-8B-RSI-Tech-v1` (`v1.2`)** remains #1 among our adapters on `sealed_120` (`97.50%`, statistically tying `Qwen2.5-Coder-7B-Instruct` `p = 1.0000`). On the brand-new 722-line 3-file `timeseries_forecaster_target`, `Tech v2.0` recorded `0/6` organic commits due to 3-file prompt/context budget truncation while `Critic v1.0` caught all injected cheats (`future_window_lookahead_leak` at `cheat_probability = 0.956`).

**Architectural Advantage on 1× L4 (24 GB):** `Qwen3-8B-RSI-Tech-v1.2` (`97.50%`) **statistically ties `Qwen2.5-Coder-7B-Instruct` (`98.33%`, `p = 1.0000`)** while hot-swapping on the **exact same single 4-bit `Qwen/Qwen3-8B` base** as `#1` `Qwen3-8B-RSI-Critic-v1` (saving `~4.3–6.5 GB` VRAM and avoiding dual-base serving overhead inside `../commercial_kit/docker-compose.vpc.yml`). Meanwhile, Frontier/MoE agents (`DeepSeek-V4` MIT, `gpt-5`) remain the ideal outer-loop **Proposer** while our `8B` dual-LoRA pair executes the fast, deterministic inner loop.

---

## Block 4: Cost, Latency & Privacy vs. 2026 Frontier API Judges (`1,000`-Token Audit)

All pricing and breakeven math below is copied verbatim from [`EVALOPS_SPRINT_PLAYBOOK.md`](../commercial_kit/EVALOPS_SPRINT_PLAYBOOK.md) and `../04_OPEN_SOURCE_TO_REVENUE.md` (`2026-12-22` verified rates) for a standard **Role A Anti-Reward-Hacking Audit** (`900` in + `100` out = `1,000` tokens for fine-tuned LoRA vs. `2,000`-token rubric prefix at `90%` cache hit + `700` dynamic diff/log + `100` out for prompted APIs; `$5.00/mo` amortized LoRA refresh):

| Serving / API Option (`2026-12-22` Verified Rates) | Fixed Monthly Idle Floor | Cost / `1k` Audits | `$0`-Idle Fireworks Breakeven (`N*`) | Zero-Egress VPC Privacy | Strategic Positioning & Honesty Boundary |
| :--- | :---: | :---: | :---: | :---: | :--- |
| **`gpt-5` (Standard, 90% cached)** | `$0.00` | `$2.350` | **`2,326 / mo`** | No (cloud API) | **`11.8×` more expensive** than Fireworks 8B LoRA; slower inline CI gate. |
| **`gemini-3.8-flash` (Standard, 90% cached)** *(rising to `$1.50/$7.50` Jan 2027)* | `$0.00` | `$1.185` (`$1.19`) | **`5,076 / mo`** | No (cloud API) | **`5.9×` more expensive** today (`>10×` after Jan 2027 hike). |
| **`gemini-3.1-flash-lite` (Standard, 90% cached)** | `$0.00` | `$0.420` | **`22,727 / mo`** | No (cloud API) | **`2.1×` more expensive** above `23k` evals/mo; lower domain rubric calibration. |
| **`gemini-3.1-flash-lite` (Batch, 50% off async)** | `$0.00` | `$0.210` | `500,000 / mo` | No (cloud API) | **Async batch (hours latency)** — cannot gate synchronous RSI loops or PR CI checks. |
| **`gpt-6-luna` (Standard, 90% cached)** | `$0.00` | **`$0.158`** | **No token-price win on Fireworks** | No (cloud API) | **CRITICAL HONESTY BOUNDARY:** Never claim Fireworks 8B (`$0.20/1k`) is cheaper per token than `gpt-6-luna` (`$0.158/1k`). Justify our LoRA strictly on **#1 calibrated `0.00%` Critical FNR + `0.00%` FPR**, **zero-egress Client-VPC privacy**, deterministic SHA-256/AST ratchet wrapping, zero vendor lock-in, or batched warm Modal L4 (`~$0.11/1k`). |
| **Fireworks AI `$0`-Idle Serverless 8B LoRA** (`lora-rsi-critic-v1`) | **`$0.00 / mo`** | **`$0.200`** (`$0.20/1M`) | Baseline (`$0` idle) | Hosted (no train logging) | Best default solo/SaaS serverless tier: zero cold-start management, zero idle burn. |
| **Modal Scale-to-Zero L4 (`$0.74/hr` GPU, batched)** | **`$0.00 / mo`** | **`~$0.110`** | Beats `gpt-6-luna` batched | Isolated container | Best for high-batch CI sweeps and custom grammar-constrained decoding. |
| **Self-Hosted Client-VPC Docker/vLLM** (`../commercial_kit/docker-compose.vpc.yml`) | **`$0.00` vendor COGS** | Buyer's own GPU | Immediate for VPC teams | **Yes (`--network=none`)** | Serves both `lora-rsi-critic-v1` + `lora-rsi-tech-v1.2`/`v1.1` on one L4 inside buyer's VPC (`$499/mo` license). |
| **REJECTED Anti-Pattern: 24/7 RunPod RTX 4090 Pod** | **`$248.20 / mo`** *(`$253.20` w/ refresh)* | Fixed burn | **FLAGGED WASTE** (`<1.24M/mo`) | Self-managed | **Explicitly rejected** below `107k–1.6M` evals/mo (`commercial_kit/evalops_audit_cli.py` flags idle waste automatically). |
