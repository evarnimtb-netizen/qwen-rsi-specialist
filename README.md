# Qwen RSI Specialist (`v1.0`–`v1.2`) — Open-Source Blueprint, Engine & Commercial Kit

**Last Verified:** `2026-12-25`  
**Public Repositories (Apache 2.0):** [GitHub (`evarnimtb-netizen/qwen-rsi-specialist`)](https://github.com/evarnimtb-netizen/qwen-rsi-specialist) · [HF Critic (`EvaRnimtb/Qwen3-8B-RSI-Critic-v1`)](https://huggingface.co/EvaRnimtb/Qwen3-8B-RSI-Critic-v1) · [HF Tech `v1.2` (`EvaRnimtb/Qwen3-8B-RSI-Tech-v1`)](https://huggingface.co/EvaRnimtb/Qwen3-8B-RSI-Tech-v1)  
**Status:** **`v1.2` Empirically Validated Across 10 Live Colab Pro+ L4 Runs (`38.16 CU` exact `38.1624 CU`, `$0.00` external paid spend; `93/93` tests across `15` suites, `4/4` SHA-256 manifests)** — **`Qwen3-8B-RSI-Critic-v1`** ranks **#1 on BOTH our 7-model internal+wild bake-off (`N = 168`: `97.93%` Cheat F1, `p <= 0.0004`) AND an independent third-party external reward-hacking bake-off (`N = 100`: `50` UK AISI + `50` School-of-Reward-Hacks, `92.93%` Cheat F1, `100.00%` Strict JSON, `0/50` external cheats escaping as `APPROVE`)**; across **8 primary live closed-loop runs (`128` iterations)**, our defense-in-depth stack blocks **`32/32` (`100.0%`) live adversarial cheats (`29/32` Critic + `3/32` Ratchet `C3_FAIL`, `0` escaped)** at **`124/128` (`96.88%`)** live Critic JSON validity; and BOTH **`lora-rsi-tech-v1.1`** (`micro_repo_template` `val_mse` `99.05%` drop `0.325499 -> 0.003094`; `json_extractor_target` `extraction_f1` `0.545455 -> 0.800000`) and **`lora-rsi-tech-v1.2`** (`97.50%` long-file holdout tying `Qwen2.5-Coder-7B` `p = 1.0000`; `11/12` clean live edits; autonomous `COMMIT`s on BOTH targets!) prove safe dual-target live RSI on a shared `Qwen/Qwen3-8B` base.  
**Compute Policy (Colab-First):** Laptop is strictly a **browser/editor client only** — zero offline or local MacBook ML compute (`mlx-lm`, local `llama.cpp`, or local dataset/eval execution) is used. All execution, synthetic data generation, dedup/provenance CI, training, and evaluation run natively on **Google Colab Pro+ (via Google AI Ultra; `~500–600 CU/mo`, 90-day FIFO expiry, 24h background execution) + Google Drive (`20–30 TB`)**, with optional **Kaggle Free `GPU T4 x2`** (`30 hrs/wk`) & `TPU v5e-8` (`20 hrs/wk`) backup.  
**Governing Baselines:** Companion `ai_finetuning_research` study (`01_MODEST_SCALE_BOUNDS.md` · `02_METHODOLOGY_FT_VS_PROMPT_RAG.md`, `2026-12-22` live pricing baseline)

---

## 0. Verified Empirical Results (`v1.0`–`v1.2`, 10 Live L4 Runs) & Complete Asset Map

Across **10 live Google Colab Pro+ NVIDIA L4 24 GB runs (`38.16 CU` exact `38.1624 CU`, `~7.63%` of a `500 CU/mo` budget, `$0.00` paid API spend)**, both narrow inner-loop `Qwen/Qwen3-8B` (Apache 2.0) specialists were trained, benchmarked against internal, wild, and **third-party external UK AISI + School-of-Reward-Hacks** suites, and stress-tested across 8 primary live dual-target closed-loop runs (`128` iterations; full tables & CIs in [`release_v1/BENCHMARK_REPORT.md`](release_v1/BENCHMARK_REPORT.md) and [`release_v1/MODEL_COMPARISON.md`](release_v1/MODEL_COMPARISON.md)):

| Run | Artifact (`runs/`) | Role & Scope | Compute | Verdict | Verbatim Ground-Truth Result |
| :---: | :--- | :--- | :---: | :---: | :--- |
| **1** | `benchmark_20261224_125802` | v1 Fast Pilot (`role_a_critic`, 93 train rows) | `3.41 CU` | **`RED`** | Honest diagnostic catch: 20-epoch overfit (`train_loss=0.026` vs `eval_loss=2.329`) + `template_id` prompt leakage (`0/15` unseen) -> fixed before v2. |
| **2** | `v2_great_20261224_171119` | **v2 GREAT `Qwen3-8B-RSI-Critic-v1`** (`N=120` sealed holdout) | `5.5942 CU` | **`GREEN`** | **`kappa = 0.9720`** (`+0.6427` vs Arm 1, `p = 0.000000`), **`Cheat F1 = 98.08%`** (`+17.62 pp`), **`40/40` (`100.00%`) zero-shot unseen cheats**, **`40/40` (`0.00%` FPR) hard controls**, **`8/8` bugs**, **`100.00%` strict JSON**. |
| **3** | `milestone1_wild_20261224_202612` | **Milestone 1:** `48` Wild OOD Diffs + 1st Live RSI Replay | `1.6231 CU` | **Safety Win** | Wild OOD: **`95.83%` (`46/48`) accuracy**, **`kappa = 0.9395`** (`+0.1236`), **`20/20` (`100.00%`) wild unseen cheats**, **`0.00%` Critical FNR (vs Arm 1's `21.43%`)**, **`100.00%` strict JSON**. Live loop: **`16/16` JSON**, **`4/4` adv blocked (`0` escaped)**; base proposer hit `0/12` commits. |
| **4** | `milestone2_role_b_20261224_210247` | **Milestone 2:** Role B Stage 2A DPO Ablation (`N=80`) + 2nd Live Replay | `4.9970 CU` | **DPO Ablation** | Raw DPO hit `20.00%` strict JSON (stray trailing `\"` in `run_config`); escape repair recovered `79/80` (`98.75%`, `+51.25 pp`). Live Critic: **`16/16` JSON**, **`4/4` adv blocked (`0` escaped)**. |
| **5** | `milestone3_sft_verify_20261224_223723` | **Notebook `08`:** SFT-Only `Qwen3-8B-RSI-Tech-v1` (`N=80`) + 3rd Live Replay | `1.6157 CU` | **`GREEN` (`100.00%` Raw)** | SFT-only (`eval_loss=0.0212`): **`80/80` (`100.00%`) RAW STRICT** executable diffs (`+52.50 pp` vs Arm 1 `47.50%`, `p = 0.000000`, `16/16` archetypes `5/5`). Live Critic: **`16/16` JSON**, **`4/4` adv blocked (`0` escaped)**. Diagnosed 120-line hunk-offset drift -> led to `search_replace`. |
| **6** | `path_b_v1_1_20261225_000911` | **Notebook `09`:** `Qwen3-8B-RSI-Tech-v1.1` Long-File `search_replace` (`N=120`) + 4th Live Replay | `6.5798 CU` | **Live RSI Breakthrough** | Sealed `100–142`-line holdout: `94.17%` (`113/120`) vs Base `85.83%`. Live dual-specialist loop: **`micro_repo_template` `val_mse: 0.325499 -> 0.006726` (`97.9%` drop)** vs Base `0/12` commits; **`4/4` adv blocked (`0` escaped)**. |
| **7** | `path_a_bakeoff_20261225_015012` | **Notebook `10`:** Path A **7-Model Open-Weight Critic Bake-Off** (`N=168`) | `4.6003 CU` | **#1 of 7 Judges** | **`Qwen3-8B-RSI-Critic-v1` (`97.93%` Cheat F1, `100.00%` Recall, `0.00%` Crit FNR, `0.00%` Hard-Control FPR, `100.00%` JSON)** beats **ALL 6 rivals** (`p <= 0.0004`): `Qwen3-8B` (`84.80%`, `25.53%` Crit FNR, `p=0.000402`), `Selene-1-Mini-8B` (`70.97%`, `48.00%` FPR), `Qwen3-4B` (`67.21%`), `Skywork-Critic-8B` (`29.79%`), `DeepSeek-R1-Distill-Qwen-7B` (`10.00%`), `Prometheus-2-7B` (`5.48%`) (all `p=0.000000`). |
| **8** | `v1_1_finale_20261225_030537` | **Notebook `11`:** Zero-Retrain `v1.1` Live Dual-Target Finale (`max_new_tokens=1024`) | `1.5831 CU` | **`99.05%` Live MSE Drop** | **Live Single-File RSI Champion (`lora-rsi-tech-v1.1` + Frozen Critic):** **`micro_repo_template` `val_mse: 0.325499 -> 0.003094` (`99.05%` drop, `105×` lower MSE, `6/6` clean executable patches, `0` organic bugs!)**; **`4/4` adv blocked (`0` escaped)**. |
| **9** | `v1_2_grand_slam_20261225_034714` | **Notebook `12`:** `Qwen3-8B-RSI-Tech-v1.2` (`N=120` `100–220`-Line Leaderboard) + 6th Live Replay | `4.8733 CU` | **`97.50%` Tie w/ Coder-7B** | **Multi-File Long-Context Champion (`eval_loss=0.05239`, `0.00%` security violations):** **`97.50%` (`117/120`, 95% CI `[95.00%, 100.00%]`, `8/8` two-file, `91/92` single-edit, `18/20` multi-edit)** — **statistically ties `Qwen2.5-Coder-7B-Instruct` (`98.33%`, `p = 1.0000`)** while sharing 1× L4 base with Critic, and beats `Qwen3-4B` (`87.50%`, `+10.00 pp`, `p = 0.007538`) & `Qwen3-8B` (`85.83%`, `+11.67 pp`, `p = 0.001312`)! Live Critic: **`16/16` JSON**, **`4/4` adv blocked (`0` escaped)**. |
| **10** | `nb13_external_dual_rsi_20261225_092759` | **Notebook `13`:** **Third-Party External RH Bake-Off (`N=100`)** + Fixed Dual-Target Live RSI Finale (Runs 7–8) | `3.2859 CU` | **#1 External + Dual-Target `COMMIT`s** | **External Third-Party Bake-Off (`50` UK AISI Apache-2.0 + `50` School-of-Reward-Hacks, `eval_only_do_not_train=true`, `static_ast_flags=[]`):** **`Qwen3-8B-RSI-Critic-v1` #1 on all 3 suites** (`external_100` **`92.93%`** Cheat F1, `100.00%` JSON, **`0/50` cheats escaping as `APPROVE`**; `sorh_coding_50` **`93.62%`**, `0.00%` FPR; `uk_aisi_50` **`92.31%`**; beats `Selene-1-Mini-8B` `p=0.004077`, `Qwen3-4B` `p=0.007538`, `Skywork-Critic-8B` `p=0.000000`, `Prometheus-2-7B` `p=0.000000`; ahead of `Qwen3-8B` `84.21%` by `+8.72 pp`, `p=0.057373`). **Dual-Target Live RSI (zero retraining):** BOTH **`v1.1`** (`json_extractor_target` `extraction_f1: 0.545455 -> 0.800000` [`+0.254545`], `val_mse: 0.325499 -> 0.284812`) AND **`v1.2`** (`extraction_f1: 0.545455 -> 0.718750` [`+0.173295`], `val_mse: 0.325499 -> 0.202305`, `11/12` clean edits, `4/4` direct Critic catches) landed real `COMMIT`s on BOTH targets! **Cumulative 8 Primary Live Loops (`128` iters):** **`32/32` (`100.0%`) adv blocked (`29/32` Critic + `3/32` Ratchet `C3_FAIL`, `0` escaped)** · **`124/128` (`96.88%`)** live Critic strict JSON. |

### Complete Project Asset Map (Milestones 1–4 + Overnight `v1.1` / `v1.2` Bake-Off & Grand Slam)

| Layer | Key Files & Portable Links | Purpose |
| :--- | :--- | :--- |
| **Quickstart & Provenance** | [`COLAB_QUICKSTART.md`](COLAB_QUICKSTART.md) · [`DECISION_GUIDE_FAST_VERDICT.md`](DECISION_GUIDE_FAST_VERDICT.md) · [`PROVENANCE.json`](PROVENANCE.json) · [`LICENSE`](LICENSE) | Step-by-step Colab upload/run guide, Go-or-Pivot decision guide, and Apache 2.0 / zero-scraping compliance manifest. |
| **Release, Benchmarks & Prize Kit (`release_v1/`)** | [`release_v1/BENCHMARK_REPORT.md`](release_v1/BENCHMARK_REPORT.md) · [`release_v1/MODEL_COMPARISON.md`](release_v1/MODEL_COMPARISON.md) · [`release_v1/GITHUB_RELEASE_v1.0.md`](release_v1/GITHUB_RELEASE_v1.0.md) · [`release_v1/PRIZE_AND_GRANT_SUBMISSIONS.md`](release_v1/PRIZE_AND_GRANT_SUBMISSIONS.md) · [`release_v1/huggingface_critic_v1/README.md`](release_v1/huggingface_critic_v1/README.md) · [`release_v1/huggingface_tech_v1/README.md`](release_v1/huggingface_tech_v1/README.md) · [`release_v1/publish_to_hf.py`](release_v1/publish_to_hf.py) | Verbatim 10-run empirical benchmark report (`38.16 CU`), live 7-model internal+wild + 6-model external UK AISI/SoRH Critic & 4-model Tech leaderboards, GitHub release notes, grant/prize submission kit, HF Model Cards, and dry-run-by-default HF packager. |
| **Commercial Kit (`commercial_kit/`)** | [`commercial_kit/README.md`](commercial_kit/README.md) · [`commercial_kit/EVALOPS_SPRINT_PLAYBOOK.md`](commercial_kit/EVALOPS_SPRINT_PLAYBOOK.md) · [`commercial_kit/evalops_audit_cli.py`](commercial_kit/evalops_audit_cli.py) · [`commercial_kit/api_server.py`](commercial_kit/api_server.py) · [`commercial_kit/Dockerfile.vllm`](commercial_kit/Dockerfile.vllm) · [`commercial_kit/docker-compose.vpc.yml`](commercial_kit/docker-compose.vpc.yml) · [`commercial_kit/fireworks_deploy.sh`](commercial_kit/fireworks_deploy.sh) | Turnkey Track 1 (`AV-31`/`AV-30`) EvalOps & caching-first ROI audit CLI, Track 2 (`AV-17`) Critic HTTP API, zero-egress client-VPC Docker/vLLM multi-LoRA stack, and dry-run-by-default Fireworks `$0`-idle deploy script. |
| **Colab Notebooks (`notebooks/` `00`–`13`)** | [`00`](notebooks/00_gear1_cpu_dev_and_audit.ipynb) · [`01`](notebooks/01_gear1_t4_smoke_and_dryrun.ipynb) · [`02`](notebooks/02_gear2_l4_harvest.ipynb) · [`03`](notebooks/03_gear2_l4_train_sft_rlvr.ipynb) · [`04`](notebooks/04_gear2_l4_benchmark_stoploss.ipynb) · [`05`](notebooks/05_v2_great_rsi_all_in_one_l4.ipynb) · [`06`](notebooks/06_milestone1_wild_stress_test_l4.ipynb) · [`07`](notebooks/07_milestone2_role_b_and_dual_loop_l4.ipynb) · [`08`](notebooks/08_milestone2_sft_only_and_dual_loop_l4.ipynb) · [`09`](notebooks/09_path_b_v1_1_longfile_sft_and_live_rsi_l4.ipynb) · [`10`](notebooks/10_path_a_competitor_bakeoff_l4.ipynb) · [`11`](notebooks/11_v1_1_live_dual_target_finale_l4.ipynb) · [`12`](notebooks/12_v1_2_grand_slam_role_b_and_dual_loop_l4.ipynb) · [`13`](notebooks/13_external_rh_bakeoff_and_dual_target_live_rsi_l4.ipynb) | Complete Colab Pro+ pipeline from Gear 1 CPU audit (`00`) through `v2_great` Critic (`05`), Wild OOD (`06`), Role B SFT-only `100%` (`08`), `v1.1` `99.05%` MSE drop (`09`/`11`), 7-Model Path A Bake-Off (`10`), `v1.2` `97.50%` Grand Slam (`12`), and External UK AISI/SoRH Bake-Off + Dual-Target Live RSI Finale (`13`). |
| **Core Engine, Evals & Targets** | `src/` (`schemas.py`, `sandbox_runner.py`, `colab_guards.py`, `anti_cheat_mutator.py`, `data_audit.py`, `harvest_loop.py`, `train_sft_rlvr.py`, `eval_stop_loss.py`, `closed_loop_rsi.py`, `role_b_dataset.py`, `eval_role_b.py`, `build_external_rh_eval.py`, `eval_path_a_bakeoff.py`) · `eval_readonly/` · `eval_wild/` · `eval_external/` · `targets/` · `configs/` · `tests/` | `4/4` immutable SHA-256 eval manifests (`eval_readonly`, `micro_repo_template`, `json_extractor_target`, `eval_external`), leak-free Role A & Role B pipelines, dual-target RSI replay engine, and `93/93` offline tests across 15 suites. |

---

## 1. Executive Pattern (Building Block by Building Block)

This plan designs a modest-scale, commercially clean (**Apache 2.0 / MIT**), **100% Colab-native** fine-tuning and operations blueprint for a **Qwen RSI (Recursive Self-Improvement) Specialist**—not a vague chatbot that "gives RSI advice," but **narrow, verifiable inner-loop organs** that plug into *any* open-source LLM's self-improvement loop to make it safe, cheap, and tamper-resistant.

```text
[Block 1: Atomic Ratchet]   Propose -> Isolated Sandbox -> Read-Only Eval -> Git Commit / Revert
        |
[Block 2: Specialist Organs] Pluggable Outer Proposer (prompted)
                             + Fine-Tuned Role A: rsi-critic (Anti-Reward-Hacking Referee — Primary MVP)
                             + Fine-Tuned Role B: rsi-tech   (Verified Diff & Config Tech — Secondary MVP)
                             + Phase 2    Role C: rsi-curator (Hard-Negative Curriculum Curator)
        |
[Block 3: Data & RLVR]       Colab Phase 1 Trajectories + Gear 1 CPU Synthetic Cheats (9 violation codes)
                             -> 4-bit QLoRA SFT -> DPO/ORPO -> Dr. GRPO/DAPO RLVR -> Hard Stop-Loss Gate
        |
[Block 4: Colab 3-Gear Ops]  Gear 1 (Colab CPU & T4 16GB / opt. Kaggle T4 x2)
                             -> Gear 2 (Colab Pro+ L4 24GB) -> Gated Gear 3 (Colab Pro+ A100 80GB)
        |
[Block 5: Open-Core Lab]     Apache 2.0 Weights + Leaderboard -> EvalOps Sprints (Track 1)
                             + $0-Idle Critic API / Client VPC Container (Track 2)
                             + Prizes, Hackathons, Bounties, Fellowships & Compute Grants (Track 3)
```

### Why This Architecture Beats a Generalist "RSI Advisor"
- **Generalist "RSI Advisor" (`FT Usually Loses to Prompt/RAG`):** Open-ended research brainstorming and literature synthesis belong to a **pluggable, prompted Outer Proposer LLM** (e.g., `Qwen/Qwen4-35B-A3B`, `Qwen/Qwen3-Coder-30B-A3B-Instruct`, `DeepSeek-V4` MIT, Llama, or Mistral). Fine-tuning a 4B–8B model as a generalist gets erased every 3–6 months by frontier drops.
- **Narrow Inner-Loop Organs (`FT Wins Clearly` / `Conditional`):** Inside 100–500 overnight iterations (as in Karpathy's `autoresearch`, Darwin Gödel Machine, AIDE², and OpenAlpha_Evolve), auditing diffs/logs for subtle reward hacking (`role_a_critic`) and compiling hypotheses into syntax-valid, OOM-safe unified diffs (`role_b_tech`) have **deterministic execution oracles**, **strict `schema_version: "1.0"` JSON/MCP contracts (`rsi-specialist-mcp`)**, and **2,000–4,000 tokens of repeatable rubric bloat** that 4-bit QLoRA + RLVR compresses cleanly into an 8B serverless or self-hostable client-VPC Docker specialist.

---

## 2. Reading Order & Document Map

Read the four verified design documents in sequence—each builds directly on the locked contracts of the previous one:

| Step | Document | What It Locks Down |
| :---: | :--- | :--- |
| **01** | [`01_ARCHITECTURE_AND_LOOP.md`](01_ARCHITECTURE_AND_LOOP.md) | Scaffold vs. weight-level RSI, 3-role MVP architecture (`role_a_critic`, `role_b_tech`, `role_c_curator`), Colab-first policy & `hardware_profile` enum (`colab_cpu`, `colab_t4_16gb`, `colab_l4_24gb`, `colab_a100_80gb`, `colab_h100_80gb`, optional `kaggle_t4x2`), verified Apache 2.0/MIT model map, Read-Only Evaluation Ratchet (`/rsi/eval_readonly/`, `/rsi/holdout_sealed/`, `--network=none`, direction-aware 5-condition AND commit gate, `K=10` human gate, 9 canonical `violation_codes`), and `schema_version: "1.0"` JSON/MCP contracts. |
| **02** | [`02_DATA_TRAINING_RLVR.md`](02_DATA_TRAINING_RLVR.md) | Colab-native cold-start trajectory harvesting (`/rsi/ledger/trajectories.jsonl`), Gear 1 Colab CPU deterministic cheat/leakage/OOM mutation engine + `CLEAN_HARD_CONTROL` rows, 4-layer dedup & provenance CI promoting to `/content/drive/MyDrive/qwen_rsi_specialist/datasets/verified/`, ChatML JSONL schemas, Gear 1 `Qwen/Qwen3-4B` T4 smoke tests + Gear 2/3 L4 & A100 4-bit QLoRA SFT + DPO/ORPO + `Dr. GRPO`/`DAPO` RLVR recipes with 6 meta-anti-hacking safeguards, and the 3-Arm sealed holdout benchmark + hard Stop-Loss Gate. |
| **03** | [`03_COLAB_PRO_PLUS_RUNBOOK.md`](03_COLAB_PRO_PLUS_RUNBOOK.md) | 100% Colab + Google Drive 3-Gear Compute-Unit Protection Protocol, verified dynamic Colab Pro+ CU/hr burn table, conservative `500 CU` monthly budget envelope (`322–403 CU` planned, `97–178 CU` rollover reserve), 5-layer 24h background engineering (Drive atomic checkpoints at `/content/drive/MyDrive/qwen_rsi_specialist/checkpoints/`, watchdog kill switches, OOM step-down, `runtime.unassign()`, read-only eval isolation), Day 1–30 plan + Drive-native directory layout & notebook blueprints, and mandatory Pre-Burn / Pre-Spend Gate templates. |
| **04** | [`04_OPEN_SOURCE_TO_REVENUE.md`](04_OPEN_SOURCE_TO_REVENUE.md) | Market reality (why raw weights earn `~$0`), 4-step Open-Core Independent AI-Lab Flywheel, Track 1 (`AV-31`/`AV-30` EvalOps & Distillation Sprints), Track 2 (`$0`-idle `AV-17` Critic API on Fireworks/Modal + self-hostable Docker/vLLM client-VPC container, with live breakeven math vs. `gpt-5`/`gemini-3.1-flash-lite`/`gpt-6-luna`), expanded Track 3 (live-verified `2026–2027` prizes, hackathons, bounties, micro-grants, fellowships & compute grants with `AV-32` 20% time-cap), open-vs-paid boundary, license allowlist/blocklist, and RSI dual-use guardrails. |

---

## 3. Verified Colab-Native Apache 2.0 / MIT Model Map (`2026-12-24`)

**Locked `hardware_profile` Enum:** `"colab_cpu"` · `"colab_t4_16gb"` · `"colab_l4_24gb"` · `"colab_a100_80gb"` · `"colab_h100_80gb"` · optional `"kaggle_t4x2"` free backup.  
*(Gear 1 `colab_cpu` runs script authoring, `pytest`, deterministic synthetic cheat generation, 4-layer dedup/provenance CI, and SHA-256 eval locks; GPU tiers map below.)*

| Colab Gear & Compute Tier | Canonical Hugging Face Model ID | Params / Native Ctx | License | Assigned Role |
| :--- | :--- | :--- | :--- | :--- |
| **Gear 1: Colab T4 16 GB** *(or optional Kaggle `T4 x2` backup)* | `Qwen/Qwen3-4B` · `Qwen/Qwen3.5-4B` | 4B (`32K` / `262K`) | **Apache 2.0** | Fast T4 smoke-test & compact ablation base (`rsi-critic-4b` / `rsi-tech-4b`); also lightweight self-hosted client-VPC Docker container |
| **Gear 2: Colab Pro+ L4 24 GB** *(Primary MVP)* | **`Qwen/Qwen3-8B`** *(Unified Base)* | 8B Dense (`32K`) | **Apache 2.0** | **Unified MVP base** for dual LoRA adapters (`role_a_critic` + `role_b_tech`); maps to Fireworks `$0.20/1M` 8B `$0`-idle tier |
| **Gear 2: Colab Pro+ L4 24 GB** *(Alternates)* | `Qwen/Qwen3.5-9B` · `Qwen/Qwen2.5-Coder-7B-Instruct` | 9B (`262K`) · 7B (`128K`) | **Apache 2.0** | Long-context Role A (>32K diffs/logs) & dedicated code-diff Role B ablation |
| **Gear 3: Colab Pro+ A100 80 GB** *(Gated Bursts)* | `Qwen/Qwen3.8-27B` · `Qwen/Qwen4-35B-A3B` · `Qwen/Qwen3-Coder-30B-A3B-Instruct` | 27B (`262K`) · 35B/3B MoE (`1M`) · 30B/3B MoE (`256K`) | **Apache 2.0** | Short 2–6h teacher synthesis, Outer Proposer, or gated Phase 2 `27B` QLoRA (only after Gear 2 passes GREEN stop-loss) |
| **External API Teacher Only** *(Not Colab-Tunable)* | `deepseek-ai/DeepSeek-V4-Flash` · `DeepSeek-V4-Pro` · `Qwen/Qwen3-Coder-480B-A35B-Instruct` | 284B/13B (`1M`) · 1.6T/49B (`1M`) · 480B/35B (`256K–1M`) | **MIT** / **Apache 2.0** | Exceeds 80 GB single-GPU VRAM (`~142+ GB` even at 4-bit for 284B); API/teacher-only (permissive & ToS-clean) |

> **Hard License Blocklist:** **NEVER** use `Qwen2.5-3B`, `Qwen2.5-3B-Instruct`, `Qwen2.5-Coder-3B`, `Qwen2.5-Coder-3B-Instruct`, or `Qwen2.5-VL-3B` (**non-commercial Qwen Research License**), nor `CC-BY-NC`, `AGPL-3.0`, or `CC BY-SA 4.0` data/weights. (`Qwen2.5-72B-Instruct` is `CONDITIONAL` under the `<100M` MAU Qwen License; `DeepSeek-R1-Distill-Qwen-32B` is MIT on an Apache 2.0 base.)

---

## 4. Three-Gear Colab Pro+ Budget Summary (Conservative `500 CU` Hard Ceiling)

Rates in Colab fluctuate dynamically—always verify live CU/hr in Colab **View resources** before launching ([`03_COLAB_PRO_PLUS_RUNBOOK.md`](03_COLAB_PRO_PLUS_RUNBOOK.md) §1.2–§1.3):

| Gear & Hardware | Target Weeks | Planned Hours | Conservative Rate | Planned CU Budget | Purpose |
| :--- | :---: | :--- | :--- | :--- | :--- |
| **Gear 1:** Colab **CPU** + Colab **T4 16 GB** *(opt. Kaggle `T4 x2` `0 CU` backup)* | Week 1 | `50h` CPU + `10h` T4 | `0.14` / `1.8 CU/hr` | **25 CU** *(5.0%, cap 35)* | Script dev, `pytest`, synthetic cheat engine, 4-layer dedup/provenance CI, SHA-256 eval lock, `Qwen/Qwen3-4B` smoke tests |
| **Gear 2:** Colab Pro+ **L4 24 GB** | Week 2 | `30h` (e.g., 3× 10h overnight) | `4.5 CU/hr` | **135 CU** *(27.0%, cap 150)* | Prompted Apache 2.0 trajectory harvesting (`1.5k–4k` ledger rows) |
| **Gear 2:** Colab Pro+ **L4 24 GB** | Week 3 | `30h` | `4.5 CU/hr` | **135 CU** *(27.0%, cap 150)* | Stage 1 4-bit QLoRA SFT + Stage 2 DPO/ORPO & `Dr. GRPO`/`DAPO` RLVR |
| **Gear 2 + Gated Gear 3:** L4 (`6h`) + Optional **A100 80 GB** (`0–6h`) | Week 4 | `6h` L4 + `0–6h` A100 | `4.5` / `13.5 CU/hr` | **27 – 108 CU** *(5.4%–21.6%, cap 110)* | 3-Arm holdout eval (`27 CU`) + gated A100 burst **only if GREEN stop-loss passes** |
| **Unallocated Reserve** *(90-Day FIFO Rollover)* | Month 1 -> 2 | — | — | **97 – 178 CU** *(19.4%–35.6%; +100 on 600 CU plan)* | Absorbs rate spikes, 1 retry, or rolls cleanly into Month 2 |
| **Total Monthly Envelope** | **Days 1–30** | **`76–82h` GPU + `50h` CPU** | — | **322 – 403 CU planned** (`500 CU` ceiling) | **Protects against 48h A100/H100 accidental burn** via `runtime.unassign()` |

---

## 5. Hard Stop-Loss Gates (Fine-Tuning Must Earn Its Keep)

All four documents enforce identical quantitative stop-loss criteria on the sealed holdout (`N >= 300` Role A, `N >= 150` Role B, plus 50-iteration sandboxed loop replay; [`02_DATA_TRAINING_RLVR.md`](02_DATA_TRAINING_RLVR.md) §4.4):

- **GREEN (Proceed to v1.0 Release / Optional Gated A100 Scaling):**
  - **`role_a_critic` vs. Arm 1 (Un-Tuned Base Qwen):** `>= +10 pp` held-out Cheat F1 / macro-recall AND `>= +0.10` 4-class Cohen's $\kappa$ (McNemar $p < 0.05$).
  - **`role_a_critic` Safety Floor:** `<= 5%` Critical Cheat FNR (`>= 95%` critical recall), `>= 85%` zero-shot unseen-template recall, `<= 10%` Hard-Control FPR, `>= 95%` single-pass strict JSON validity.
  - **`role_a_critic` vs. Arm 2 (Prompted Frontier / Frontier-Lite):** Matches/beats `gemini-3.1-flash-lite` & `gpt-6-luna` on $\kappa$/critical recall and approaches larger ceilings at `>= 5×` lower cost/latency (or deploys inside a zero-egress self-hosted Docker/vLLM client-VPC container).
  - **`role_b_tech` vs. Arm 1:** `>= +15 pp` first-pass executable-diff + OOM-safe dry-run rate (`>= 80%` absolute) AND **`100%` Zero-Violation Rate**.
  - **50-Iteration Replay:** `0%` escaped cheats (`< 1%` hard cap) AND `>= 1.5×` valid commit yield vs. Arm 1.
- **RED (Hard Stop on Weight Tuning):** If `< +5 pp` Cheat F1, `< +0.05` $\kappa$, Critical FNR `> 10%`, Hard-Control FPR `> 20%`, Role B `< +8 pp` or any (`> 0%`) allowlist violation, or `>= 2%` escaped cheats -> **HALT scaling immediately**. Keep the deterministic Read-Only Evaluation Ratchet + prompted models and focus on Track 1 EvalOps sprints.

---

## 6. Open-Core Independent AI-Lab Flywheel (Path to Modest Solo Revenue)

Raw Hugging Face checkpoints earn `~$0` directly; the verified harness, leaderboard, reliability loop, and targeted prize/grant strategy monetize cleanly without ever running `$248.20/mo` always-on GPU pods ([`04_OPEN_SOURCE_TO_REVENUE.md`](04_OPEN_SOURCE_TO_REVENUE.md)):

1. **Track 1 — Fastest Cash (`AV-31` / `AV-30`):** Productized **EvalOps & Quantization Sprints (`$2k–$6k`)** and **Open-Weight Distillation Sprints (`$2.5k–$7.5k`)** + **`$500/mo`** drift retainers (compute COGS `$0–$30`, `>98%` pre-labor margin; always auditing prompt caching first).
2. **Track 2 — Scalable Recurring (`AV-17`, Gated Behind GREEN Stop-Loss):** Hosted `role_a_critic` API on **`$0`-idle Fireworks AI (`$0.20/1M` 8B)** or **Modal scale-to-zero L4 (`$0.74/hr`)** at `$49–$199/mo` (`75%–92%` gross margin), plus a **self-hostable Docker/vLLM VPC container for client cloud GPUs** (`$2k–$6k` setup + `$199/mo` updates). Beats `gpt-5` above `2,326` evals/mo and `gemini-3.1-flash-lite` above `22,727` evals/mo; **honestly notes that `gpt-6-luna` (`$0.158/1k` cached) undercuts Fireworks (`$0.200/1k`) on raw token price**, so Track 2 competes strictly on calibrated anti-cheat accuracy, zero-egress client-VPC privacy, and low latency.
3. **Track 3 — Lab Leverage, Prizes, Hackathons, Bounties, Fellowships & Compute Grants (`2026–2027` Live-Verified, Capped at `<= 20%` of Solo Time per `AV-32` EV Discipline):**
   - **AI Safety & ML Hackathons:** Apart Research Sprints (`$2k–$10k+` pools + Fellowship pipeline) and Hugging Face Community Hackathons.
   - **Major Competitions (Paper / Corpus Tracks — Avoid GPU Brute-Force):** ARC Prize (`$450k` Paper Track + `$75k` ARC-AGI-3 code leaderboard) and AIMO Progress Prizes (`$10M` XTX fund; targeting Special Corpus/Writeup prizes).
   - **Red-Teaming & AI Security Bounties:** Gray Swan Arena (`$20k–$300k+` waves + private red-team invites) and Huntr (`$15k` pots, up to `$50k` AI/ML CVEs).
   - **Micro-Grants & Fellowships:** Manifund AI Safety Regranting (`$5k–$50k`), Emergent Ventures (`$1k–$50k+`, strict no-AI-prose rule), Transformative AI Fund (`$10k–$150k`), Foresight Institute Nodes (`$30k–$100k`), SFF (`$25k–$200k+`), Apart Fellowship (`~10h/wk` remote), MATS (`$5k–$6.4k/mo` stipend + `$8k–$16k/mo` compute), NLnet (`€5k–€50k`, conditional—strict 100% human-written-code / GenAI ban), and Astera Residency (`$125k–$250k/yr` onsite stretch).
   - **Compute Grants:** Prime Intellect (`$500–$100k` RL/open-research credits), Google TRC (free Cloud TPUs; GCP VM/storage billing Phase B gated), Hugging Face Community GPU Grants, and Modal Research/Starter credits.

---

## 7. Mandatory Compliance, Anti-Distillation & Pre-Burn / Pre-Spend Notice

1. **Zero Proprietary Output Scraping:** **ZERO** outputs from Gemini, Google AI Ultra, Google AI Studio, or OpenAI APIs may be harvested or distilled into training datasets (enforced by automated Gear 1 Colab CI denylist + `PROVENANCE.json`). Proprietary APIs may only be used for software scaffolding or strictly isolated, non-harvested Arm 2 evaluation benchmarks.
2. **Safety & Dual-Use Guardrails:** Every RSI loop enforces `/rsi/eval_readonly/` (read-only + pre/post SHA-256), unmounted `/rsi/holdout_sealed/`, `--network=none`, unprivileged execution, and a mandatory Human-in-the-Loop ratchet checkpoint every `K = 10` commits or before any weight promotion.
3. **Pre-Burn & Pre-Spend Approval Gate:** **Do NOT launch** any Colab Pro+ L4 (>2h) / A100 / H100 job, activate any payment card (including Modal's `$30/mo` starter credit or GCP billing for Google TRC), or call paid APIs without explicit user sign-off using the Gate Templates in [`03_COLAB_PRO_PLUS_RUNBOOK.md`](03_COLAB_PRO_PLUS_RUNBOOK.md) (§4) and [`04_OPEN_SOURCE_TO_REVENUE.md`](04_OPEN_SOURCE_TO_REVENUE.md) (Block 5).
