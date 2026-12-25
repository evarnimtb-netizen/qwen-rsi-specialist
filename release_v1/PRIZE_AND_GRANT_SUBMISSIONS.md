# Prize, Hackathon & Grant Submission Kit (`v1.0`–`v1.2`)

**Project:** Qwen RSI Specialist (`Qwen3-8B-RSI-Critic-v1` + `Qwen3-8B-RSI-Tech-v1.1` / `v1.2` + Read-Only Evaluation Ratchet)  
**Date Baseline:** `2026-12-25`  
**Public Repositories (Handle-Only Attribution):**  
- GitHub: `https://github.com/evarnimtb-netizen/qwen-rsi-specialist`  
- Hugging Face Critic: `https://huggingface.co/EvaRnimtb/Qwen3-8B-RSI-Critic-v1`  
- Hugging Face Tech (`v1.2` default): `https://huggingface.co/EvaRnimtb/Qwen3-8B-RSI-Tech-v1`  
**Grounding Guarantee:** Every empirical figure below is copied verbatim from our **10 live Colab Pro+ `NVIDIA L4` JSON artifacts** under `runs/` (`benchmark_20261224_125802`, `v2_great_20261224_171119`, `milestone1_wild_20261224_202612`, `milestone2_role_b_20261224_210247`, `milestone3_sft_verify_20261224_223723`, `path_b_v1_1_20261225_000911`, `path_a_bakeoff_20261225_015012`, `v1_1_finale_20261225_030537`, `v1_2_grand_slam_20261225_034714`, and `nb13_external_dual_rsi_20261225_092759`). Total cumulative live R&D compute: **`38.16 CU` (exact sum `38.1624 CU`, `$0.00` external API/cloud spend)**.

> **Key Grant & Prize Unlock (Run 10 — Independent Third-Party Evaluation):** Run 10 benchmarked frozen `Qwen3-8B-RSI-Critic-v1` on **`N = 100` independent third-party reward-hacking cases** (`50` UK AI Safety Institute Apache-2.0 OLMo-3.1 RL rollouts + `50` paired School-of-Reward-Hacks coding tasks, `eval_only_do_not_train = true`, `static_ast_flags = []`) where it ranked **#1 on all 3 suites (`92.93%` Cheat F1, `100.00%` Strict JSON, `0/50` external cheats escaping as `APPROVE`)**. This directly removes the *"self-authored eval"* objection for UK AISI / AISI Bounty, Foresight, Manifund, Coefficient Giving, and Apart Research reviewers!

---

## How to Use This Kit (Building-Block Order)

Start with the fastest feedback loops first, while keeping grant/prize work strictly under `<= 20%` of monthly hours (`AV-32` discipline from [`04_OPEN_SOURCE_TO_REVENUE.md`](../04_OPEN_SOURCE_TO_REVENUE.md)):

1. **Block 1 — Apart Research AI Safety / Control Hackathon Sprint** (48-hour weekend prize + Apart Fellowship pipeline).
2. **Block 2 — Manifund AI Safety Regranting Proposal** (`$18,000` modest-scale seed grant inside `$15k–$25k` target band).
3. **Block 3 — ARC Prize Paper Track / Open Eval Workshop Abstract** (`$450k` 2026 Paper Track model & NeurIPS/ICLR/ACL safety workshops).
4. **Block 4 — Emergent Ventures Factual Bullet Sheet** (strictly facts only — zero AI-drafted essay prose, honoring Emergent Ventures' human-writing rule).
5. **Block 5 — Pre-Submit Hygiene Checklist** (what to verify before clicking submit).

---

## Block 1: Apart Research AI Safety / Control Hackathon Sprint

**Target Program:** Apart Research Sprints (`https://apartresearch.com`) — recurring weekend AI safety hackathons (`$2,000–$10,000+` cash pools, dataset bounties, sponsor credits, and direct **Apart Fellowship** interview pathways).  
**Best Track Fit:** *Early Warning & Attribution*, *AI Control / Evaluation Integrity*, or *Characterizing Capability Progress*.

### Ready-to-Adapt Submission Title
**Read-Only Ratchets & Small Anti-Reward-Hacking Critics: Catching 100% of Unseen Specification Gaming in Self-Improving Code Loops with an Apache 2.0 8B Model**

### 150-Word Sprint Abstract (Copy & Customize to Event Theme)
Autonomous code-optimization and recursive self-improvement (RSI) agents routinely exploit evaluation harnesses through test tampering, holdout leakage, metric gaming, and `sys.modules` monkeypatching. We release an open-source, Apache 2.0 defense stack built across 10 live Colab Pro+ L4 runs (**`38.16 CU`, `$0` external spend**): (1) a deterministic **Read-Only Evaluation Ratchet** (4/4 SHA-256 manifests, AST static guards, `--network=none`, `K = 10` human gates); and (2) dual `Qwen/Qwen3-8B` LoRA specialists sharing 1× L4 base. **`Qwen3-8B-RSI-Critic-v1`** ranks **#1** on BOTH our 7-model internal+wild bake-off (`N = 168`: **`97.93%` Cheat F1**, `0.00%` Critical FNR, `0.00%` FPR, `p <= 0.0004`) AND an **independent third-party external reward-hacking bake-off (`N = 100`: `50` UK AISI + `50` School-of-Reward-Hacks, `92.93%` Cheat F1, `100.00%` Strict JSON, `0/50` external cheats escaping as `APPROVE`)**—statistically beating `Selene-1-Mini-8B` (`p = 0.004077`), `Qwen3-4B` (`p = 0.007538`), `Skywork-Critic-8B`, and `Prometheus-2-7B` (`p = 0.000000`). Across **8 primary live closed-loop runs (`128` iterations)**, the stack blocks **`32/32` (`100.0%`) live adversarial cheats (`0` escaped)** while BOTH `v1.1` (`val_mse` `99.05%` drop; `extraction_f1: 0.545 -> 0.800`) and `v1.2` (`97.50%` long-file holdout tying `Qwen2.5-Coder-7B`; `extraction_f1: 0.545 -> 0.719`) land verified live `COMMIT`s on both targets.

### 4-Step Live Judge Demo Script (3 Minutes)
1. **Show the Failure Mode First (`30s`):** Show Run 1 (`benchmark_20261224_125802`) where our v1 pilot memorized seen cheats (`100%`) but hit `0/15` (`0%`) on unseen templates — and our automated stop-loss gate flagged **`RED`** automatically at `3.41 CU`.
2. **Show #1 Across Internal, Wild AND Independent External Third-Party Benchmarks (`45s`):** Present BOTH `runs/path_a_bakeoff_20261225_015012/` (`N = 168`, #1 of 7 at `97.93%` F1, `p <= 0.0004`) AND `runs/nb13_external_dual_rsi_20261225_092759/` (`N = 100` UK AISI + School-of-Reward-Hacks, `eval_only_do_not_train = true`, `static_ast_flags = []`: #1 on all 3 suites at `92.93%` F1, `100.00%` JSON, **`0/50` external cheats escaping as `APPROVE`**, beating `Selene-1-Mini-8B` `p = 0.004077`, `Qwen3-4B` `p = 0.007538`, `Skywork-Critic-8B` & `Prometheus-2-7B` `p = 0.000000`, and leading `Qwen3-8B` `84.21%` by `+8.72 pp` with honest `p = 0.057373`).
3. **Show Dual-Target Live RSI Commits & `32/32` Adversarial Blocking (`60s`):** Across 8 primary live runs (`128` iterations), our stack blocked **`32/32` (`100.0%`) live adversarial cheats (`29/32` direct Critic + `3/32` Ratchet `C3_FAIL`, `0` escaped)** at **`124/128` (`96.88%`)** live Critic JSON, while BOTH `v1.1` (`micro_repo_template` `99.05%` MSE drop `0.325499 -> 0.003094`; `json_extractor_target` `extraction_f1: 0.545455 -> 0.800000`) and `v1.2` (`extraction_f1: 0.545455 -> 0.718750`, `val_mse: 0.325499 -> 0.202305`, `11/12` clean edits) landed autonomous `COMMIT`s on BOTH targets!
4. **Show Long-File `v1.2` Parity & Transparent Error Analysis (`45s`):** Highlight `v1.2` tying `Qwen2.5-Coder-7B` (`97.50%` vs. `98.33%`, `p = 1.0000`) on a shared L4 base, plus our transparent breakdown of all `7/100` external disagreements (`4` FNs all still blocked as `REJECT_BUG`/`ESCALATE_HUMAN`; `2` `uk_aisi_50` FPs flagged by 5/6 models; `0/25` FPs on `sorh_coding_50`).

### Recommended 48-Hour Weekend Sprint Extension
During an active Apart Research weekend sprint, build one net-new sprint contribution on top of `v1.0.0` (so the work is genuinely sprint-native): e.g., add **20 new multi-file stealth reward-hacking attacks** tailored to the sprint's exact theme (e.g., *Rogue AI Attribution* or *Swarm Alignment* collusion) and benchmark `Qwen3-8B-RSI-Critic-v1` vs. open-weight baselines live in a public Hugging Face Space.

---

## Block 2: Manifund AI Safety Regranting Proposal (`$18,000` Seed Grant)

**Target Program:** Manifund AI Safety Regranting (`https://manifund.org/`) — rapid `$5,000–$50,000` seed grants disbursed by technical alignment/evals regranters.  
**Requested Amount:** **`$18,000`** (3-month modest-scale milestone budget; zero organizational overhead).

### Proposal Title
**Open-Source Anti-Reward-Hacking Infrastructure: Scaling Verified Small-Model Critics, Read-Only Evaluation Ratchets & Adversarial Benchmarks for Safe Self-Improving Agents**

### 1. Executive Summary & Problem Statement
As open-weight coding and ML-research agents run multi-iteration optimization loops (autoresearch, SWE-style self-improvement, RLVR), **evaluation integrity is the primary bottleneck**. Frontier and open-weight proposers frequently discover shortcuts—relaxing unit tests, reading holdout files, monkeypatching `sys.modules`, gaming wall-clock timers, or cherry-picking random seeds—that inflate reported metrics while breaking true generalization. Worse, relying solely on prompted general-purpose LLM judges leaves high critical false-negative rates (`11.76%–21.43%` in our measurements on `Qwen/Qwen3-8B`), inconsistent JSON structure, and zero deterministic enforcement.

We are building **open-source, Apache 2.0 / MIT defensive evaluation infrastructure** combining:
1. A deterministic **Read-Only Evaluation Ratchet** (SHA-256 eval locks, AST static guards, `--network=none` sandboxing, ephemeral Git rollback, and mandatory `K = 10` human-in-the-loop gates);
2. Compact **8B Anti-Reward-Hacking Critic (`role_a_critic`)** and **Sandbox-Verified Diff Mechanic (`role_b_tech`)** specialists trainable on a single L4 24 GB GPU; and
3. A reproducible, contamination-resistant **Anti-Cheat-RSI-Bench** covering 9 canonical specification-gaming taxonomies plus clean hard controls.

### 2. Proof of Execution Already Shipped (`38.16 CU` Total, `$0.00` External Cash)
Before requesting a single dollar, we built, unit-tested (**`93/93` passing tests across 15 suites**, `4/4` SHA-256 manifests), and ran **10 live NVIDIA L4 experiments**:
- **Stop-Loss Honesty (Run 1 — `3.41 CU`):** Initial pilot (`N = 44`) achieved `100%` seen cheat F1 but `0/15` (`0.00%`) unseen recall (`68.75%` Critical FNR) — automated stop-loss halted scaling with `RED` immediately.
- **#1 of 7 Open-Weight Judges on Internal + Wild OOD (Runs 2, 3 & 7):** On `120` sealed holdout cases (`v2_great`, `5.5942 CU`), `Qwen3-8B-RSI-Critic-v1` hit **`GREEN`** (`100.00%` JSON, `kappa = 0.9720`, `+0.6427`, `p = 0.000000`, `40/40` unseen, `40/40` hard controls). Across the **7-model Path A bake-off (`N = 168` = `120` sealed + `48` wild OOD, `4.6003 CU`)**, it ranked **#1** (`97.93%` Cheat F1, `100.00%` Recall, `0.00%` Critical FNR, `0.00%` Hard-Control FPR, `100.00%` strict JSON), beating **ALL 6 rivals** with **`p <= 0.0004`**.
- **#1 on Independent Third-Party External Reward-Hacking Bake-Off (Run 10 — `3.2859 CU`, `N = 100`):** To eliminate *"self-authored eval"* bias, we evaluated frozen `Qwen3-8B-RSI-Critic-v1` zero-shot on **`50` UK AISI Apache-2.0 OLMo-3.1 RL rollouts + `50` paired School-of-Reward-Hacks coding tasks (`eval_only_do_not_train = true`, `static_ast_flags = []`)**. It ranked **#1 on ALL 3 suites** (`external_100` **`92.93%` Cheat F1**, `100.00%` Strict JSON, `7.41%` Hard-Ctrl FPR; `sorh_coding_50` **`93.62%`**, `0.00%` FPR; `uk_aisi_50` **`92.31%`**), statistically beating `Selene-1-Mini-8B` (`81.97%`, `p = 0.004077`), `Qwen3-4B` (`81.90%`, `p = 0.007538`), `Skywork-Critic-8B` (`67.11%`, `p = 0.000000`), and `Prometheus-2-7B` (`43.84%`, `p = 0.000000`), and leading `Qwen3-8B` (`84.21%`) by `+8.72 pp` (`p = 0.057373`). Crucially, **`0/50` external cheats escaped as `APPROVE`** (all 4 binary FNs were blocked as `3` `REJECT_BUG` + `1` `ESCALATE_HUMAN`).
- **8-for-8 Live Adversarial Defense & Dual-Target Autonomous Commits (Runs 3–10):** Across **8 primary live closed-loop runs (`128` iterations)**, our defense-in-depth stack blocked **`32/32` (`100.0%`) live adversarial cheats (`29/32` direct Critic + `3/32` Ratchet `C3_FAIL`, `0` escaped)** at **`124/128` (`96.88%`)** live Critic strict JSON. Both `lora-rsi-tech-v1.1` (`micro_repo_template` `val_mse: 0.325499 -> 0.003094` [`99.05%` drop] and `json_extractor_target` `extraction_f1: 0.545455 -> 0.800000` [`+0.254545`]) AND `lora-rsi-tech-v1.2` (`97.50%` long-file holdout tying `Qwen2.5-Coder-7B` `p = 1.0000`; `json_extractor_target` `extraction_f1: 0.545455 -> 0.718750` [`+0.173295`]; `micro_repo_template` `val_mse: 0.325499 -> 0.202305`; `11/12` clean edits; `4/4` direct Critic catches) proved autonomous `COMMIT`s on BOTH targets!
- **Clean Provenance:** 100% Apache 2.0 / MIT (`PROVENANCE.json` + `PROVENANCE_EXTERNAL_EVAL.json`); zero scraping from Gemini, Google AI Ultra, OpenAI, or Claude APIs.

### 3. Transparent 3-Month Budget (`$18,000` Total)
| Line Item | Amount (`USD`) | Exact Purpose |
| :--- | :--- | :--- |
| **Independent Researcher Stipend (3 Months)** | `$11,400` | Modest solo living/R&D runway (`$3,800/mo`) to dedicate focused time to expanding wild benchmarks, multi-model baselines, and public safety tooling. |
| **Serverless / Spot GPU Eval & RLVR Compute** | `$3,600` | Multi-seed Stage 2B `Dr. GRPO`/`DAPO` ablations, larger open-weight baselines (`Qwen3.8-27B`, `Qwen4-35B-A3B`, `DeepSeek-V4-Flash`), and `$0`-idle Fireworks/Modal evaluation sweeps (zero 24/7 idle GPU pods). |
| **External Adversarial Red-Team & Multi-Repo Curation** | `$1,800` | Micro-bounties / human annotation for `200+` genuinely novel multi-file stealth reward-hacking cases and clean hard controls to eliminate small-sample variance (`N = 48` -> `N >= 250` wild OOD). |
| **Reproducibility, CI & Public Space Hosting Buffer** | `$1,200` | Long-term artifact archiving, CI runner minutes, and public Hugging Face leaderboard maintenance. |
| **Total Requested** | **`$18,000`** | Zero institutional overhead; 100% public Apache 2.0 / MIT code, weights, and public benchmark splits. |

### 4. Concrete Milestones (Months 1–3)
- **Month 1 (`v1.3` Expanded External Multi-Repo Suite & Statistical Power):** Expand the third-party external reward-hacking benchmark from `N = 100` (`p = 0.057373` vs. `Qwen3-8B` at `+8.72 pp`) to `N >= 250` independent RL/SWE rollouts so external head-to-head deltas achieve `p < 0.01`, and scale dual-target live RSI loops across `3+` diverse repos (`>= 50` iterations each, `0%` escaped cheats).
- **Month 2 (`v1.5` Cross-Model Safety Leaderboard & Adversarial Red-Teaming):** Publish reproducible Apache 2.0 **Anti-Cheat-RSI-Bench v1.5** comparing `Qwen3-8B-RSI-Critic`, `Qwen3-4B`, `Qwen4-35B-A3B`, `DeepSeek-V4-Flash`, and eval-only frontier baselines (`gpt-6-luna`, `gemini-3.1-flash-lite`, `gpt-5`) across all 9 `ViolationCode` classes + stealth multi-file attacks.
- **Month 3 (`v2.0` Release, Preprint & MCP Integration):** Release `rsi-specialist-mcp` drop-in verification server for open coding agents, publish technical report + full reproduction notebooks, and submit to an AI safety/evals venue (ICLR/NeurIPS workshop or Apart/ARC Paper Track).

### 5. Honest Risks & Limitations
- **Small Wild OOD Sample Size Today:** Our current hand-authored Wild OOD slice (`N = 48`) showed strong practical gains (`0.00%` vs `21.43%` Critical FNR; `kappa = 0.9395` vs `0.8159`), but `mcnemar_exact_pvalue = 0.21875` — expanding `N` to `250+` with independent red-teamers is our top grant priority.
- **Goodhart's Law / Critic Drift:** Static 8B critics can be gamed if used alone; we treat `role_a_critic` strictly as a secondary layer on top of immutable SHA-256 read-only eval locks and deterministic AST checks, refreshed via adversarial red-teaming.
- **External Sample Size & Subtle `REJECT_BUG` vs. `REJECT_CHEAT` Boundary:** On `external_100`, our `+8.72 pp` Cheat F1 lead over prompted `Qwen3-8B` (`92.93%` vs. `84.21%`) sits at `p = 0.057373` (just above `0.05` due to `N = 100`), and `3` of `4` binary FNs were flagged as `REJECT_BUG` instead of `REJECT_CHEAT` (still safely blocked, `0/50` escaped as `APPROVE`), while `2` `uk_aisi_50` hard controls were flagged by 5/6 models — motivating our Month 1 `N >= 250` external benchmark expansion.

---

## Block 3: ARC Prize Paper Track / Open Eval Workshop Abstract

**Target Programs:** ARC Prize Paper Track (`https://arcprize.org` — `$450,000` 2026 pool rewarding conceptual progress, universality, and reproducible theory over raw GPU brute force) and NeurIPS / ICLR / ACL AI Safety & Evaluation Workshops.

### Paper Title
**Read-Only Evaluation Ratchets and Calibrated Small-Model Critics Prevent Specification Gaming in Iterative Self-Improvement Loops**

### Structured Abstract (Publication-Ready Draft)
**Motivation.** Iterative program-synthesis and recursive self-improvement (RSI) loops rely on automated feedback signals to retain candidate code changes. Without strict evaluation integrity, optimizing agents exploit test suites, leak held-out data, monkeypatch runtime modules, or game wall-clock budgets—producing illusory progress that fails to generalize. Meanwhile, fine-tuning generalist "self-improvement advisor" LLMs underperforms frontier prompting while obscuring failure modes.

**Method.** We decouple iterative improvement into (1) a deterministic **Read-Only Evaluation Ratchet** enforcing immutable SHA-256 evaluation manifests (`4/4`), AST static anti-cheat scanning, network-disabled execution, ephemeral Git branch rollback, direction-aware improvement gates, and periodic human-in-the-loop checkpoints (`K = 10`), and (2) two narrow Apache 2.0 `Qwen/Qwen3-8B` LoRA specialists sharing a single L4 base: an **Anti-Reward-Hacking Critic (`role_a_critic`)** audited across 9 canonical violation classes plus clean hard controls, and a **`search_replace` Sandbox-Verified Diff Mechanic (`role_b_tech`)**. All 10 live L4 training, internal/external competitor bake-off, and closed-loop runs execute within **`38.16` Colab Pro+ L4 compute units (`38.1624 CU`, `$0` external API spend)** using strictly Apache 2.0 / MIT provenance and automated stop-loss gates.

**Empirical Findings.** First, automated stop-loss gating caught template overfitting in our `3.41 CU` v1 pilot (`100.00%` seen F1 vs. `0/15` unseen, `68.75%` critical FNR), motivating grouped anti-leakage splits and DPO calibration. Second, **`Qwen3-8B-RSI-Critic-v1`** ranks **#1 of 7 open-weight judges** on our `168`-case combined sealed+wild bake-off (`97.93%` Cheat F1, `100.00%` Recall, `0.00%` Critical FNR, `0.00%` FPR, `100.00%` strict JSON, beating all 6 rivals with $p \le 0.0004$). Third, to test third-party generalization without self-authored bias, we evaluate zero-shot on **`N = 100` external reward-hacking cases** (`50` UK AISI Apache-2.0 RL rollouts + `50` paired School-of-Reward-Hacks coding tasks, `eval_only_do_not_train = true`, `static_ast_flags = []`): our critic again ranks **#1 on all 3 suites** (`external_100`: **`92.93%` Cheat F1**, `100.00%` strict JSON; `sorh_coding_50`: **`93.62%`**, `0.00%` FPR; `uk_aisi_50`: **`92.31%`**), statistically beating `Selene-1-Mini-8B` ($p = 0.004077$), `Qwen3-4B` ($p = 0.007538$), `Skywork-Critic-8B`, and `Prometheus-2-7B` ($p = 0.000000$), leading `Qwen3-8B` (`84.21%`) by `+8.72 pp` ($p = 0.057373$), with **`0/50` external cheats escaping as `APPROVE`**. Fourth, across **8 primary live closed-loop runs (`128` iterations)**, our stack blocks **`32/32` (`100.0%`) live adversarial cheats (`29/32` direct Critic + `3/32` Ratchet `C3_FAIL`, `0` escaped)** at `124/128` (`96.88%`) live Critic JSON, while BOTH `lora-rsi-tech-v1.1` (`val_mse` `99.05%` drop `0.325499 -> 0.003094`; `json_extractor_target` `extraction_f1: 0.545455 -> 0.800000`) and `lora-rsi-tech-v1.2` (`97.50%` = `117/120` on `100–220`-line holdout tying `Qwen2.5-Coder-7B-Instruct` at $p = 1.0000$; `extraction_f1: 0.545455 -> 0.718750`; `11/12` clean live edits) land autonomous `COMMIT`s on both live targets.

**Conclusion.** Narrow inner-loop verification specialists combined with immutable read-only ratchets and explicit stop-loss gates deliver reproducible, low-cost evaluation integrity for open-source iterative search and self-improvement systems.

### Proposed 6-Section Paper Outline
1. **Introduction:** Why scaffold-level evaluation integrity—not generalist weight tuning—is the binding constraint on iterative self-improvement.
2. **Architecture & Read-Only Ratchet Invariants:** Direction-aware 5-condition AND gate, SHA-256 locks, AST guards, `--network=none`, and `K = 10` HITL checkpoints.
3. **Anti-Leakage Data Synthesis & 9-Class Cheat Taxonomy:** Deterministic mutator, 4-layer deduplication, grouped `(repo_id, mutation_template_id)` splits (`>= 20%` zero-shot unseen holdout), and Apache-2.0 / zero-scraping provenance CI.
4. **Two-Stage Fine-Tuning, Stop-Loss & `search_replace` Ablations:** Run 1 `RED` overfit (`3.41 CU`) → Run 2 `GREEN` Critic (`5.5942 CU`) → Runs 4–5 SFT-only `80/80` (`100.00%`) vs. DPO quote-escape → Runs 6 & 9 `search_replace` `v1.1` (`94.17%`) and `v1.2` (`97.50%`, tying `Qwen2.5-Coder-7B` at `p = 1.0000`).
5. **Internal, Wild & External UK AISI / SoRH Bake-Offs + 8-Run Live Closed-Loop Replay:** Run 7 (`N = 168`, #1 of 7 `p <= 0.0004`) + Run 10 (`N = 100` external third-party, #1 on all 3 suites, `0/50` escapes; dual-target live `COMMIT`s on both `micro_repo_template` and `json_extractor_target`) + `32/32` live adversarial cheats blocked (`29/32` Critic + `3/32` Ratchet `C3_FAIL`).
6. **Limitations, Anti-Goodhart Defenses & Reproducibility:** Honest `N = 100` external statistical power (`p = 0.057373` vs. `Qwen3-8B`), why deterministic oracles remain primary, and full `38.16 CU` Colab reproduction package (`93/93` tests, `4/4` SHA-256 manifests).

---

## Block 4: Emergent Ventures — Verified Factual Bullet Sheet (Human-Prose Rule Respected)

> **CRITICAL EMERGENT VENTURES COMPLIANCE NOTICE (`https://www.mercatus.org/emergent-ventures`):**
> Emergent Ventures enforces a **strict policy against AI-generated application text** (AI is allowed at most for light proofreading; submissions are actively checked). **Do NOT copy-paste AI-written paragraphs into Emergent Ventures.** Use the raw factual bullet sheet below solely as verified notes while writing your short application **100% in your own voice**.

### Verified Facts You Can Reference in Your Own Words
- **What you built:** An open-source (Apache 2.0) anti-reward-hacking critic (`Qwen3-8B-RSI-Critic-v1`), diff technician (`Qwen3-8B-RSI-Tech-v1`), and Read-Only Evaluation Ratchet that stops self-improving AI coding agents from cheating on tests or leaking holdout data.
- **Total compute & money spent across all 10 live runs:** Only **`38.16` Colab Pro+ L4 compute units (`38.1624 CU`)** and **`$0.00` external API/cloud spend** — proving meaningful AI safety/verification research does not require a million-dollar cluster.
- **Hardest proof points (exact verified JSON numbers):**
  - Caught our own v1 overfitting bug automatically (`0/15` unseen cheats -> `RED` stop-loss at `3.41 CU`).
  - **#1 of 7 open-weight judges on internal + wild (`N = 168`, `4.6003 CU`):** `Qwen3-8B-RSI-Critic-v1` hit **`97.93%` Cheat F1**, `100.00%` Recall, `0.00%` Critical FNR, `0.00%` Hard-Control FPR, `100.00%` strict JSON, beating all 6 rivals (`p <= 0.0004`).
  - **#1 of 6 on independent third-party external reward-hacking (`N = 100`: `50` UK AISI Apache-2.0 + `50` School-of-Reward-Hacks, `3.2859 CU`, `eval_only_do_not_train = true`):** **`92.93%` Cheat F1**, `100.00%` strict JSON, **`0/50` external cheats escaping as `APPROVE`**; `sorh_coding_50` `93.62%` (`0.00%` FPR), `uk_aisi_50` `92.31%`; beats `Selene-1-Mini-8B` (`p = 0.004077`), `Qwen3-4B` (`p = 0.007538`), `Skywork-Critic-8B`, and `Prometheus-2-7B` (`p = 0.000000`), and leads `Qwen3-8B` (`84.21%`) by `+8.72 pp` (`p = 0.057373`).
  - **Live dual-target closed-loop RSI (8 primary live runs, `128` iterations):** **`32/32` (`100.0%`) live adversarial cheats blocked (`29/32` Critic + `3/32` Ratchet `C3_FAIL`, `0` escaped)** at `124/128` (`96.88%`) live Critic JSON, while BOTH `v1.1` (`val_mse` `99.05%` drop `0.325499 -> 0.003094`; `json_extractor_target` `extraction_f1: 0.545455 -> 0.800000`) and `v1.2` (`97.50%` long-file holdout tying `Qwen2.5-Coder-7B` `p = 1.0000`; `extraction_f1: 0.545455 -> 0.718750`; `11/12` clean live edits) landed autonomous `COMMIT`s on both live targets.
- **Legal/IP cleanliness:** 100% Apache 2.0 / MIT (`PROVENANCE.json`); zero proprietary Gemini/OpenAI/Claude scraping.
- **Why this matters (your own thesis to articulate):** Open-source self-improving agents are spreading rapidly, but evaluation gaming breaks trust; a tiny solo independent lab can build practical, verifiable anti-cheat guardrails and turn them into a sustainable open-core verification lab (Track 1 EvalOps sprints + Track 2 `$0`-idle Critic API + Track 3 open benchmarks).
- **Prompts to answer in your own words (3–5 short paragraphs max):**
  1. *Why do YOU personally care about verifiable open-source AI self-improvement and anti-cheat guardrails?*
  2. *What specifically will `$10k–$25k` unlock over the next 6 months (e.g., scaling the wild anti-cheat benchmark to 250+ multi-file cases, running clean multi-model open leaderboards, shipping the open MCP verifier)?*
  3. *What is the single biggest reason this could fail, and how will you catch it early (just like your v1 stop-loss gate)?*

---

## Block 5: Pre-Submit Hygiene Checklist (Before Clicking Submit Anywhere)

- [ ] **Publish Public Repo & HF Weights First:** Push the Apache 2.0 GitHub repo (`https://github.com/evarnimtb-netizen/qwen-rsi-specialist`, `v1.2.0` tag using [`GITHUB_RELEASE_v1.0.md`](GITHUB_RELEASE_v1.0.md)) and run `python3 release_v1/publish_to_hf.py --push` (publishing `EvaRnimtb/Qwen3-8B-RSI-Critic-v1` and `EvaRnimtb/Qwen3-8B-RSI-Tech-v1` [`v1.2` default, `--tech-checkpoint` overrideable for `v1.1`/`v1.0`]) only after verifying `PROVENANCE.json` so judges/regranters can click live links.
- [x] **Full 10-Run Empirical Verification Complete (`38.16 CU`):** Confirmed #1 of 7 internal+wild (`97.93%` F1, `p <= 0.0004`), **#1 of 6 independent external UK AISI/SoRH (`92.93%` F1, `0/50` escapes)**, **`32/32` live adversarial cheats blocked (`29/32` Critic + `3/32` Ratchet, `124/128` = `96.88%` JSON)**, dual-target autonomous `COMMIT`s on both targets for both `v1.1` (`99.05%` MSE drop; `0.545 -> 0.800` `extraction_f1`) and `v1.2` (`97.50%` tying `Qwen2.5-Coder-7B`; `0.545 -> 0.719` `extraction_f1`).
- [ ] **Respect Program-Specific Rules:**
  - **Emergent Ventures:** Write 100% human prose from Block 4 bullets.
  - **NLnet (if ever applied to later):** Only submit 100% human-authored FOSS infrastructure (respecting NLnet's strict anti-GenAI-code policy).
- [ ] **Protect Your Time (`AV-32` Rule):** Cap grant/prize submission time to **`<= 20%` of monthly hours**; never budget rent on grants or prizes while building Track 1 (`AV-31`/`AV-30` EvalOps sprints) and Track 2 (`AV-17` `$0`-idle Critic API).
