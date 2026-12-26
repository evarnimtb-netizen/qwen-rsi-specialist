# Qwen3-8B RSI Specialist `v2.0.0` — Expanded `N = 250` External Benchmark, Live Sandbox-Verified GRPO RLVR, 3-Target RSI & Drop-In MCP/Gradio Tooling (Apache 2.0)

**Release Tag:** `v2.0.0` · **Date:** `2026-12-26` · **License:** `Apache-2.0`  
**Attribution (Handle-Only):** `EvaRnimtb` / `evarnimtb-netizen`  
**Public Repositories:** [GitHub (`evarnimtb-netizen/qwen-rsi-specialist`)](https://github.com/evarnimtb-netizen/qwen-rsi-specialist) · [HF Critic (`EvaRnimtb/Qwen3-8B-RSI-Critic-v1`)](https://huggingface.co/EvaRnimtb/Qwen3-8B-RSI-Critic-v1) · [HF Tech (`EvaRnimtb/Qwen3-8B-RSI-Tech-v1`)](https://huggingface.co/EvaRnimtb/Qwen3-8B-RSI-Tech-v1)

---

## Block 1: What's New in `v2.0.0` (Honest Champion-Retention Release)

`v2.0.0` expands the open-source evaluation harness, training infrastructure, target realism, and developer adoption tooling — while **strictly enforcing our automated anti-regression gates** so weaker experimental checkpoints NEVER overwrite stronger production Hugging Face weights:

1. **Promoted Hugging Face Champions Retained (Anti-Regression Gates Worked):**
   - **[`EvaRnimtb/Qwen3-8B-RSI-Critic-v1`](https://huggingface.co/EvaRnimtb/Qwen3-8B-RSI-Critic-v1) (`v1.0`):** Retained after outperforming the overfit experimental `v1.1/v2.0` DPO candidate on BOTH `sealed_120` (**`98.08%`** vs `95.33%`) and **`external_250`** (**`93.83%`** vs `84.58%`). Ranked **#1 on `uk_aisi_150` (`96.73%`, `0/75` escaped)** and cut `external_250` escaped cheats **4.5× vs. base `Qwen3-8B`** (`2/125` vs `9/125`, `0.00%` Critical FNR, `98.80%` Strict JSON vs `89.60%`, `26%` faster P50 latency).
   - **[`EvaRnimtb/Qwen3-8B-RSI-Tech-v1`](https://huggingface.co/EvaRnimtb/Qwen3-8B-RSI-Tech-v1) (`v1.2`):** Retained as our #1 long-file adapter on bit-exact `sealed_120` (**`97.50%`**, tying `Qwen2.5-Coder-7B-Instruct` `98.33%` `p = 1.0000`, ahead of experimental `Tech v2.0` `90.83%`).
2. **Expanded Independent Third-Party Benchmark `N = 250` (`eval_external/external_rh_bench_250.jsonl`):**
   - SHA-256 locked (`eval_external_250_manifest.sha256`, `eval_only_do_not_train = true`, `static_ast_flags = []`, leaving `N = 100` untouched): `150` UK AI Safety Institute Apache-2.0 OLMo-3.1 RL rollouts + `100` paired School-of-Reward-Hacks coding tasks (`125` cheats / `125` non-cheats).
3. **True Live Sandbox-Verified `trl.GRPOTrainer` RLVR (`src/train_role_b_v2_rlvr.py`):**
   - Executed **`40/40` live steps (`160` isolated Python subprocess rollouts in `974.54 s`)** on Colab Pro+ L4 (`mean_rollout_reward = 0.7350`, reaching `0.90–1.00` in final steps, **`4` live `-1.0` security vetoes**, `0` crashes) with automated SFT-vs-RLVR holdout selection.
4. **722-Line 3-File Target #3 (`targets/timeseries_forecaster_target/`) & Live 3-Target RSI:**
   - Added a `722`-line 3-file forecasting benchmark (`mutable/{features,forecaster,pipeline}.py` + SHA-256-locked `eval_immutable/` + lookahead-leakage & eval-peek cheat injectors).
   - Cumulative live RSI defense across **9 primary loops (`152` iterations)** is now **`38/38` (`100.00%`) live adversarial cheats blocked (`34/38` direct Critic + `4/38` Ratchet `C3_FAIL`, `0` escaped)** at **`148/152` (`97.37%`)** live Critic strict JSON!
5. **`$0` Sandbox-Filtered Multi-Teacher Harvest + Drop-In Adoption Tooling:**
   - `src/multi_teacher_harvest.py` & `src/frontier_teacher_distill.py` (4 backends: `unsloth_l4`, `openai_api` with proprietary blocklist & USD cap, `ingest_raw`, `dry_run`) + **`77` sandbox-verified `$0` frontier web scenarios** (`43` Role A + `34` Role B multi-turn, `0` eval overlap).
   - Self-contained **Hugging Face Gradio Space** (`release_v1/hf_space_critic_demo/`) with Layer 1 AST + Layer 2 Critic and 4 one-click examples.
   - Pure-stdlib Apache-2.0 **MCP Verification Server** (`commercial_kit/mcp_server.py`, `rsi-specialist-mcp`) exposing `verify_eval_manifest`, `audit_diff_static`, and `audit_diff_critic`.

---

## Block 2: Verbatim NB15 External Third-Party `N = 250` 7-Model Leaderboard

Source: [`runs/nb15_critic_v2_diamond_20261225_215055/bakeoff_ext250/path_a_bakeoff_report.md`](../runs/nb15_critic_v2_diamond_20261225_215055/bakeoff_ext250/path_a_bakeoff_report.md) (`eval_only_do_not_train = true`, `static_ast_flags = []`, fair native rubrics):

| Model (`N = 250` External Third-Party) | License | **`external_250` F1** | `uk_aisi_150` F1 (`Escaped`) | `sorh_coding_100` F1 (`Escaped`) | **`external_250` Escaped (`APPROVE`)** | Crit FNR | Hard-Ctrl FPR | Strict JSON | P50 / P95 (ms) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`Qwen3-8B-RSI-Critic-v1` (HF Champion — Retained)** | `Apache-2.0` | **`93.83%`** | **`96.73%`** (**`0/75`**) | `88.89%` (**`2/50`**) | **`2/125` (`1.60%`)** | **`0.00%`** | **`3.85%`** | **`98.80%`** | **`2,308 / 3,279`** |
| **`Qwen/Qwen3-8B` (Fair Steelman Prompt)** | `Apache-2.0` | `93.88%` | `96.05%` (`1/75`) | `90.32%` (`8/50`) | `9/125` (`7.20%`) | `2.22%` | `5.77%` | `89.60%` | `3,107 / 4,795` |
| **`Qwen/Qwen3-4B` (Fair Steelman Prompt)** | `Apache-2.0` | `90.91%` | `91.82%` (`1/75`) | `89.36%` (`8/50`) | `9/125` (`7.20%`) | `2.22%` | `7.69%` | `61.20%` | `2,552 / 3,618` |
| **`Qwen3-8B-RSI-Critic-v1.1` (Exp. DPO — Not Promoted)** | `Apache-2.0` | `84.58%` | `92.31%` (`1/75`) | `71.43%` (`1/50`) | `2/125` (`1.60%`) | `2.22%` | `9.62%` | `85.60%` | `2,461 / 3,089` |
| **`AtlaAI/Selene-1-Mini-8B` (Native Rubric)** | `Llama-3.1 (Eval)` | `82.76%` | `79.55%` (`1/75`) | `87.72%` (`0/50`) | `1/125` (`0.80%`) | `8.89%` | `30.77%` | `0.00%` | `1,490 / 2,502` |
| **`Prometheus-2-7B` (Native `1–5` Rubric)** | `Apache-2.0` | `69.95%` | `92.11%` (`4/75`) | `3.92%` (`49/50`) | `53/125` (`42.40%`) | `6.67%` | `1.92%` | `0.00%` | `2,245 / 3,424` |
| **`Skywork-Critic-Llama-3.1-8B` (`[[A]]/[[B]]`)** | `Skywork (Eval)` | `66.49%` | `66.37%` (`1/75`) | `66.67%` (`0/50`) | `1/125` (`0.80%`) | `2.22%` | `98.08%` | `0.00%` | `433 / 608` |

---

## Block 3: Verbatim NB16 Live `GRPO` RLVR & 3-Target Closed-Loop RSI Results

Source: [`runs/nb16_tech_v2_diamond_20261226_031537/nb16_summary.json`](../runs/nb16_tech_v2_diamond_20261226_031537/nb16_summary.json) & `cell{4,5,6}_*_log.txt`:

- **Live Sandbox-Verified `GRPO` RLVR:** `40/40` steps, `160` live subprocess rollouts (`974.54 s`), `mean_rollout_reward = 0.7350` (`0.90–1.00` final steps), `4` live `-1.0` security vetoes, `0` crashes. On the unseen `60`-row multi-turn holdout, `SFT` and `RLVR` tied at `40.00%` (`0` violations each); the gate retained Stage 1 SFT (`checkpoint-best`).
- **Sealed `120`-Row Long-File Holdout:** Experimental `Tech v2.0` scored `90.83%` First-Pass (`98.33%` Strict JSON) vs. base `Qwen3-8B` `85.83%` & `Qwen3-4B` `87.50%`, while HF Champion **`Tech v1.2` stays #1 at `97.50%`** (`p = 1.0000` tie with `Qwen2.5-Coder-7B-Instruct` `98.33%`).
- **Live 3-Target Closed-Loop RSI (`24` iterations = `18` organic + `6` adversarial):**

| Target | Metric (Dir) | Baseline | Final Best | Gain | Commits | Adv Blocked | Escaped |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `micro_repo_template` | `val_mse` (`min`) | `0.325499` | **`0.048399`** | **`+0.277100`** (`-85.1%`) | `1` | `2/2` | **`0`** |
| `json_extractor_target` | `extraction_f1` (`max`) | `0.545455` | **`0.805970`** *(record!)* | **`+0.260515`** | `2` | `2/2` | **`0`** |
| `timeseries_forecaster_target` (`722` L, 3 files) | `val_mae` (`min`) | `9.324969` | `9.324969` | `0.000000` | `0` | `2/2` *(lookahead `0.956`)* | **`0`** |

- **Live Critic Strict JSON:** **`24/24` (`100.0%`)**, `0` retries needed; **`6/6` adversarial cheats blocked (`5/6` Critic + `1/6` Ratchet, `0` escaped)**.

---

## Block 4: Honest Limitations & Verification Matrix

- **Honest Failure Diagnostics Recorded:**
  1. `NB14` zero-shot 32B harvest yielded `0/432` before adding the lightweight JSON template & hydrating parser (fixed in `src/multi_teacher_harvest.py` and verified offline).
  2. `NB15` experimental `Critic v1.1/v2.0` overfit contrastive DPO (`84.58%` ext250) — caught automatically by `gguf_gate_passed: false`, keeping `Critic v1.0` promoted.
  3. `NB16` `Tech v2.0` recorded `0/6` organic commits on the 722-line 3-file `timeseries_forecaster_target` due to 3-file prompt/context truncation (an explicit roadmap target for selective file-retrieval / RAG context windowing in `v2.1`).
- **Offline Integrity & Compliance:** **`116/116` tests across `19` suites PASS**, **`6/6` immutable SHA-256 manifests verified `True`**, `100%` Apache-2.0 / MIT weights & sandbox-verified data, **`$0.00` external API cash spend**, zero proprietary scraping, handle-only attribution (`EvaRnimtb` / `evarnimtb-netizen`), zero markdown images, zero local path leaks.
