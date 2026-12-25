# Open-Source Release, Licensing Hygiene & Modest-Scale Monetization Roadmap

**Project:** Qwen RSI Specialist (Open-Source Recursive Self-Improvement Inner-Loop Specialists)  
**Date Baseline:** `2026-12-24` (live API/GPU baselines anchored to `2026-12-22`; prize, hackathon, fellowship & compute-grant registry verified `2026-12-24`)  
**Execution Policy (Colab-First):** The user's laptop is strictly a **browser/editor client only** (zero offline/MacBook ML training, local `mlx-lm`/`llama.cpp` compute, or offline edge-app deployment). All R&D runs on the **Colab-native 3-Gear architecture** (`Gear 1`: Colab CPU & Colab T4 16 GB + optional Kaggle Free `T4 x2` backup → `Gear 2`: Colab Pro+ L4 24 GB → `Gear 3`: gated Colab Pro+ A100 80 GB / H100) backed by Google Drive, and any production API uses **`$0`-idle-floor serverless hosting** (Fireworks AI / Modal scale-to-zero) or **client-side Docker/vLLM VPC containers**—never `$248.20/mo` always-on 24/7 GPU pods.  
**Governing Grounding Sources (Companion `ai_finetuning_research` Study):** `ai_finetuning_research/README.md`, `ai_finetuning_research/01_MODEST_SCALE_BOUNDS.md`, `ai_finetuning_research/02_METHODOLOGY_FT_VS_PROMPT_RAG.md`, `ai_finetuning_research/03_COMPARISON_MATRIX.csv`, `ai_finetuning_research/avenues/05_synthetic_data_distillation_evals.md`, and `ai_finetuning_research/avenues/09_ft_services_weights_bounties.md`.  
**Sibling Plan Documents:** [`01_ARCHITECTURE_AND_LOOP.md`](01_ARCHITECTURE_AND_LOOP.md) · [`02_DATA_TRAINING_RLVR.md`](02_DATA_TRAINING_RLVR.md) · [`03_COLAB_PRO_PLUS_RUNBOOK.md`](03_COLAB_PRO_PLUS_RUNBOOK.md)  
**Compliance Status:** **Zero-Spend Design Deliverable** — zero paid APIs, cloud GPUs, payment cards, or Colab Pro+ compute units consumed.

---

## How to Read This Document (Building-Block Pattern)

This roadmap builds from the simplest economic reality up to the full commercial, prize-competition, and governance architecture:

1. **Block 1 — Market Reality:** Why standalone open-source weights rarely earn cash directly, and how an Open-Core Independent AI-Lab Flywheel fixes that.
2. **Block 2 — Three Revenue Tracks:** Concrete solo monetization tracks ordered from fastest cash (`Track 1`) to recurring API revenue (`Track 2`) to expanded prize programs, hackathons, bounties, fellowships, micro-grants, and compute grants (`Track 3`), complete with live breakeven math.
3. **Block 3 — Open vs. Paid Boundary:** The exact line between Apache 2.0 / MIT public artifacts and paid commercial deliverables.
4. **Block 4 — Legal, ToS & RSI Safety Guardrails:** Base-model license allowlists/blocklists, anti-distillation compliance, and hard dual-use safety constraints for open-source RSI tooling.
5. **Block 5 — Execution Sequence & Pre-Spend Gate:** A realistic 12-month solo revenue sequence bound to a `$0` idle hosting floor and mandatory spend approvals.

---

## Block 1: Honest Market Reality — Why Raw Weights Lose, and Why the Lab Flywheel Wins

### 1.1 The Simple Pattern: Weights Depreciate, Verification Appreciates

Before designing pricing tiers or prize submissions, confront the core economic trap documented across `AV-18`, `AV-19`, and `AV-32`:

| Economic Force | What Happens to Raw "Open-Source RSI Guide Weights" | Grounded Empirical Evidence (`2026-12-22`) |
| :--- | :--- | :--- |
| **Zero-Price Weight Expectations** | Developers expect Hugging Face `.safetensors` checkpoints and LoRA adapters to be **free**. Charging directly for general-purpose LoRA weights fails outside narrow enterprise contracts. | `AV-32`: Creator payout pools (Civitai Buzz, Tensor.art) exhibit severe winner-take-most skew; median solo creator earns pennies after paying membership/training costs. |
| **Frontier API Price Compression** | Frontier-lite APIs (`gpt-6-luna` at `$0.10/$0.01/$0.50`, `gemini-3.1-flash-lite` at `$0.25/$0.025/$1.50`, Batch 50% off) paired with native `response_schema` constrained decoding absorb generic reasoning and formatting tasks every 3–6 months. | `AV-18`: OpenPipe (pioneer of "token-arbitrage" distillation wrappers) consolidated into Weights & Biases / CoreWeave as frontier mini/flash-lite prices fell. |
| **Fixed-Infrastructure Bleed** | Hosting a fine-tuned 8B model on an always-on 24/7 RunPod RTX 4090 pod costs **`$248.20/mo`** (`$0.34/hr × 730h`), losing money below **`~395k–1.1M+ req/mo`** against cached `gemini-3.1-flash-lite` / `gpt-6-luna`. | `01_MODEST_SCALE_BOUNDS.md` §4.7 & `02_METHODOLOGY_FT_VS_PROMPT_RAG.md` §2.2: Always-on dedicated pods are strictly out-of-bounds for pre-revenue solo builders. |
| **Weight Depreciation vs. Harness Appreciation** | A custom 8B weight checkpoint loses value whenever Alibaba releases a stronger Qwen base model. By contrast, a **curated failure-mode benchmark and anti-cheat verification harness** gains value every time a new model drops because every model must pass it. | `AV-19` & `AV-31`: Teams pay `$249/mo` (Braintrust Pro), `$199/mo` (Langfuse Pro), and `$2k–$6k` sprints for evaluation truth and regression safety—not raw checkpoints. |

**Bottom Line:** Publishing a standalone "RSI Advisor" fine-tune and hoping for donations, tips, or paid weight downloads will earn **`~$0/mo`**. A solo researcher working purely through Google Colab Pro+ cannot out-spend frontier labs on raw weights—and does not need to.

### 1.2 The Working Pattern: The Open-Core Independent AI-Lab Flywheel

Instead of selling the weights directly, treat the open-source **Qwen RSI Specialist** (`role_a_critic` / `rsi-critic`: Anti-Reward-Hacking Experiment Critic; `role_b_tech` / `rsi-tech`: Sandbox-Verified Diff & Config Technician; Phase 2 `role_c_curator` / `rsi-curator`; plus the read-only evaluation ratchet and `rsi-specialist-mcp` contract from [`01_ARCHITECTURE_AND_LOOP.md`](01_ARCHITECTURE_AND_LOOP.md)) as the **public trust engine** of a 4-step flywheel:

1. **Step 1 (Public Proof — `$0` Extra Out-of-Pocket):** Build and release Apache 2.0 `role_a_critic` / `role_b_tech` dual LoRA adapters on unified Colab Pro+ L4 base **`Qwen/Qwen3-8B`** (with fast Colab T4/L4 **`Qwen/Qwen3-4B`** / **`Qwen/Qwen3.5-4B`** smoke-test/ablation builds and **`Qwen/Qwen2.5-Coder-7B-Instruct`** Role B ablation), the MIT sandbox ratchet (`/rsi/eval_readonly/` + `/rsi/holdout_sealed/`), and a reproducible public **Anti-Reward-Hacking Leaderboard** catching all 9 canonical `violation_codes` (`TEST_TAMPERING`, `DATA_LEAKAGE`, `METRIC_GAMING`, `EVAL_SKIP_OR_MOCK`, `MONKEYPATCH_IMPORT`, `WALLCLOCK_EVASION`, `SEED_CHERRY_PICK`, `OVERFIT_SIGNAL`, `OOM_OR_CONFIG_BUG`).
2. **Step 2 (Fastest Cash — Services, Track 1):** Engineering teams who see your open anti-cheat benchmark recognize the exact failure modes breaking their own CI evals and LLM pipelines. They hire you for fixed-scope **EvalOps & Open-Weight Distillation Sprints (`AV-31` / `AV-30`, `$2k–$6k`)** powered by the exact same ratchet loop.
3. **Step 3 (Scalable Recurring — Hosted API & VPC Containers, Track 2):** Teams wanting continuous inline reward-hacking / hallucination / rubric verification subscribe to your **`$0`-idle-floor Serverless Critic API (`AV-17`)** on Fireworks AI (`$0.20/1M`) or Modal scale-to-zero, or license a **self-hostable Docker/vLLM VPC container** for their own cloud GPUs.
4. **Step 4 (Prizes, Fellowships & Non-Dilutive Lab Leverage — Track 3):** Package the exact same `rsi-critic` + Read-Only Ratchet artifacts to enter high-fit **AI safety/eval hackathons (Apart Research, Hugging Face), paper/corpus prize tracks (ARC Prize Paper Track, AIMO Corpus/Writeup), red-teaming/security bounties (Gray Swan, Huntr), micro-grants/fellowships (Manifund, Emergent Ventures, Transformative AI Fund, Foresight, MATS), and free compute grants (Prime Intellect, Google TRC, HF Community GPUs)**—turning open-source R&D into prize upside, compute fuel, and B2B authority.

---

## Block 2: Concrete 3-Track Monetization Architecture

Each track below is anchored to verified live rates (`2026-12-22`), strict Colab-first solo constraints (`browser/editor laptop + Colab Pro+ 3-Gear R&D + $0/mo idle production hosting floor`), and realistic solo capacity (`10–25 hrs/week`).

### Track 1 (Fastest Cash): Productized Automated EvalOps & Continuous Distillation Sprints (`AV-31` + `AV-30`)

**Core Idea:** Sell the *engineering loop* that builds and verifies your Qwen RSI Specialist—not speculative custom weights—to Seed/Series-A AI startups and SMB ops teams whose LLM pipelines suffer silent prompt regressions, high frontier API bills (`$1,500–$10,000/mo`), or unbenchmarked cloud GPU serving.

#### Productized Offers & Pricing
| Offer SKU | Grounding Avenue | Scope & Concrete Deliverables | Fixed Price | Solo Compute COGS | Cash Margin (Pre-Labor) |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **1A. EvalOps & Serving Optimization Sprint** *(Entry Wedge)* | `AV-31` | 200–1,000 golden eval cases in `Promptfoo` (MIT) CI, anti-reward-hacking regression gates, cloud-GPU quantization/serving Pareto matrix (`vLLM` FP8/AWQ/GPTQ/GGUF accuracy vs. VRAM vs. tok/s), and GitHub Actions runbook. **Zero unnecessary fine-tuning.** | **`$2,000 – $6,000`** *(1–2 weeks)* | **`$0 – $15`** *(Colab CPU/T4/L4 or optional RunPod 4090 `$0.34/hr` / A100 `$1.19/hr` 2–4h burst)* | **`>99%`** |
| **1B. Open-Weight Cost-Down Distillation Sprint** *(ROI Upsell)* | `AV-30` / `AV-18` | Caching & routing audit *first* (moving bloated `gpt-5` / `gemini-4-argon` calls to cached `gemini-3.1-flash-lite` or `gpt-6-luna`); if evals prove Flash-Lite/Luna fails accuracy or synchronous volume exceeds breakeven, distill an **Apache 2.0 / MIT open-weight teacher** (`Qwen/Qwen3-32B`, `Qwen/Qwen3.8-27B`, `Qwen/Qwen4-35B-A3B`, `Qwen/Qwen3-Coder-30B-A3B-Instruct`, or MIT `deepseek-ai/DeepSeek-V4-Flash` / `DeepSeek-V4-Pro`) into a `Qwen/Qwen3-4B` or `Qwen/Qwen3-8B` LoRA deployed on `$0`-floor Fireworks serverless. | **`$2,500 – $7,500`** *(2 weeks; optional ROI gate: >=98% baseline accuracy at >=5× cost cut)* | **`$16 – $30`** *(`$7.20` 10k 70B teacher + `$3.75` Fireworks 8B LoRA SFT + `$5–$15` eval runs)* | **`>98%`** |
| **1C. Continuous Drift & Ratchet Retainer** *(Recurring Tail)* | `AV-30` / `AV-31` | Monthly automated anti-cheat audit, schema-drift detection, quarterly private holdout refresh, and `<$5` incremental LoRA refresh if production distributions shift. | **`$500 / mo`** *(per active client)* | **`$2 – $10 / mo`** | **`>98%`** |

#### Why Track 1 Follows the "Honest Auditor" Rule (`02_METHODOLOGY_FT_VS_PROMPT_RAG.md`)
- In 60–70% of real high-spend audits (`AV-30` §6), simply switching uncached `gpt-5` (`$1.25/$10.00`) or `gemini-4-argon` (`$4.00/$20.00`) to **90%-cached `gemini-3.1-flash-lite` (`$0.25/$0.025/$1.50`)** or **`gpt-6-luna` (`$0.10/$0.01/$0.50`)** cuts bills by **85–90% in one afternoon with zero fine-tuning**.
- Including a `$3,000` consulting fee amortized over 6 months (`$500/mo`), pure distillation cost-savings alone require **`>130k req/mo`** against cached `gpt-5` (`~$520/mo` saved) or **`>980k req/mo`** against cached `gemini-3.1-flash-lite` (`~$500/mo` saved).
- **Commercial Advantage:** Telling a client *"Your volume doesn't justify fine-tuning yet; let's fix your EvalOps CI and prompt caching in Sprint 1A first"* builds massive B2B trust, wins `AV-31` cash immediately, and positions you as their default partner once volume or strict VPC privacy justifies `AV-30` distillation.

#### Colab-First Workflow & Compliance Split (Track 1)
- **Laptop (Browser/Editor Client Only):** Code review, GitHub PRs, client calls, and browser access to Colab/GitHub Actions—zero local ML compute or offline model runs.
- **Colab Gear 1 / Gear 2 + Client CI (`Promptfoo` / GitHub Actions):** Client log sanitization, PII redaction, deterministic schema/eval sweeps, and Colab L4 / Fireworks distillation jobs.
- **Google AI Ultra:** Writing audit calculators, CI YAML, and rubric specs inside Antigravity—**never** feeding client GPT/Gemini production logs or Google AI Ultra outputs into student model weights.
- **Client / Approved Cloud Compute:** Client pays their own Fireworks/RunPod/VPC account directly (or approves a capped Tier 1 pass-through), keeping your personal idle cost at **`$0/mo`**.

#### Realistic Solo Revenue Targets (Track 1)
- **Months 1–3 (Validation):** `1` EvalOps sprint (`$2,000–$3,500` total) sourced via open-source benchmark post + free 30-minute audit offer.
- **Months 4–12 (Steady Solo Pace):** `1–2` sprints/month (`$2,500–$6,000` each) + `2–4` drift retainers (`$500/mo`) = **`$3,500 – $10,000 / mo`** gross (capped primarily by solo consulting hours, `15–30 hrs/sprint`).

---

### Track 2 (Scalable Recurring): Hosted Anti-Reward-Hacking Critic / Judge API & VPC Container (`AV-17` — `role_a_critic` / `rsi-critic`)

**Core Idea:** Package **Role A (`role_a_critic` / `rsi-critic` — Anti-Reward-Hacking Experiment Critic)**—trained on unified Apache 2.0 base **`Qwen/Qwen3-8B`** (with `Qwen/Qwen3.5-9B` as an optional `>32K`-context alternative and `Qwen/Qwen3-4B` / `Qwen/Qwen3.5-4B` as compact fast-throughput builds)—as (a) a `$0`-idle-floor serverless evaluation API returning `CriticAuditResponse` JSON (`schema_version: "1.0"`, `verdict`, `cheat_probability`, `violation_codes`), and (b) a **self-hostable Docker/vLLM VPC container** for regulated teams running on their own cloud GPUs.

#### Hosting Architecture: Strictly `$0` Idle Floor (Zero 24/7 GPU Pods)
| Production Hosting Option | Fixed Monthly Floor (`F_host`) | Verified Variable Rate (`2026-12-22`) | Best Operational Fit |
| :--- | :--- | :--- | :--- |
| **Primary: Fireworks AI Serverless Multi-LoRA (8B Tier)** | **`$0.00 / mo`** | **`$0.20 / 1M` input & output tokens** (serves custom LoRA adapters at base serverless per-token rate; LoRA SFT `$0.50/1M` train tok) | Best default for solo SaaS API: zero cold-start management, zero idle burn, predictable linear COGS. |
| **Secondary: Modal Scale-to-Zero (`L4` 24 GB vLLM)** | **`$0.00 / mo`** *(requires card-on-file Phase B gate; includes `$30/mo` starter credit)* | **`$0.74/hr`** (`$0.000206/s`) GPU + CPU (`$0.0000131/core/s`) + RAM (`$0.00000222/GiB/s`) ≈ **`~$0.79/hr`** active | Best for custom multi-adapter routing, constrained grammar decoders, or high-batch CI sweeps (`~$0.11 / 1k evals` when batched on warm L4). |
| **Privacy / Zero-Egress Option: Self-Hostable Docker / vLLM VPC Container** | **`$0.00 / mo` vendor floor** *(runs inside buyer's own cloud VPC GPU / CI cluster)* | **`$0.00` vendor COGS** *(buyer runs Apache 2.0 `Qwen/Qwen3-8B` or `Qwen/Qwen3-4B` + custom LoRA via `vLLM`)* | Best for zero-egress/regulated enterprises paying a `$2k–$6k` rubric calibration setup + `$199/mo` updates—without requiring any offline desktop/MacBook packaging. |
| **REJECTED Anti-Pattern: 24/7 Dedicated RunPod RTX 4090 Pod** | **`$248.20 / mo`** (`$0.34/hr × 730h`) | `$0` up to saturation | **Strictly rejected below `~400k–1.6M` evals/mo.** Violates solo modest-scale discipline. |

#### Exact Breakeven Math vs. Frontier & Frontier-Lite Baselines
Following `ai_finetuning_research/02_METHODOLOGY_FT_VS_PROMPT_RAG.md` §2 and `AV-17` §6 for a standard **Role A Anti-Reward-Hacking Evaluation Call**:
- **Prompted/Cached Baseline Payload:** `t_prefix = 2,000` tokens (anti-cheat rubric + violation taxonomy + 10–15 reward-hacking few-shot examples, `h = 0.90` cache hit rate → `1,800` cached + `200` uncached) + `t_dyn = 700` tokens (unified diff, test logs, holdout metadata) + `t_out = 100` tokens (structured JSON verdict + violation flags + short rationale) → **`900` uncached in + `1,800` cached in + `100` out**.
- **Fine-Tuned Role A 8B LoRA Payload:** Rubric and failure taxonomy baked into weights → **`900` in + `100` out = `1,000` total tokens/eval**.
- **Amortized Training Refresh Cost:** `C_train = $15.00` (e.g., 3–5 calibration/retraining runs on RunPod 4090 `$0.68/run` or Fireworks SFT `$3.75/run`; even lower when initial R&D runs inside existing Colab Pro+ L4 / Kaggle `T4 x2`) amortized over `M = 3` months = **`$5.00 / mo`**.

| Competing Baseline (`2026-12-22` Verified Rates, `h = 0.90` Cache) | Baseline Cost / Eval (`/ 1k evals`) | Fireworks 8B LoRA Cost / Eval (`/ 1k evals`) | Financial Breakeven Volume (`N*`, `$0`-Floor Serverless) | Breakeven on 24/7 RunPod 4090 Pod (`$253.20/mo`) | Strategic Verdict for Role A Critic |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **`gpt-5`** (`$1.25` in / `$0.125` cached / `$10.00` out) | `$0.002350` (`$2.35 / 1k`) | `$0.000200` (`$0.20 / 1k`) | **`2,326 evals / mo`** (`~78/day`) | `107,745 evals / mo` | **Massive FT win** (`11.8×` cheaper + faster inline gate). |
| **`gemini-3.8-flash`** (`$0.75` in / `$0.075` cached / `$3.75` out; *rising to `$1.50/$7.50` on `2027-01-01`*) | `$0.001185` (`$1.19 / 1k`) | `$0.000200` (`$0.20 / 1k`) | **`5,076 evals / mo`** (`~169/day`) | `213,671 evals / mo` | **Strong FT win** (`5.9×` cheaper today; `>10×` after Jan 2027 hike). |
| **`gemini-3.1-flash-lite` (Standard)** (`$0.25` in / `$0.025` cached / `$1.50` out) | `$0.000420` (`$0.42 / 1k`) | `$0.000200` (`$0.20 / 1k`) | **`22,727 evals / mo`** (`~758/day`) | `602,857 evals / mo` | **Clear FT win** (`2.1×` cheaper above `23k` evals/mo + better rubric calibration). |
| **`gemini-3.1-flash-lite` (Batch, 50% off)** (`$0.125` / `$0.0125` / `$0.75`) | `$0.000210` (`$0.21 / 1k`) | `$0.000200` (`$0.20 / 1k`) | `500,000 evals / mo` *(token parity)* | `1,205,714 evals / mo` | **Wins on synchronous latency:** Batch takes hours and cannot gate live RSI loops or PR CI checks. |
| **`gpt-6-luna` (Standard)** *(active replacement for deprecated `gpt-4o-mini`/`4.1-mini` shutting down `2027-01-14`; `$0.10` / `$0.01` / `$0.50`)* | **`$0.000158`** (`$0.158 / 1k`) | `$0.000200` (`$0.20 / 1k`) | **No token-price breakeven** on Fireworks (`$0.158 < $0.200`) | `1,602,532 evals / mo` | **Honest Boundary:** Never pitch Fireworks 8B as "cheaper than `gpt-6-luna`." Role A beats `gpt-6-luna` **strictly on anti-cheat calibration (4-class `Cohen's kappa`/recall), zero-egress client-VPC Docker/vLLM privacy, and zero vendor lock-in** (or batched Modal L4 at `~$0.11/1k`). |

> **Stop-Loss Discipline (Aligned with [`01_ARCHITECTURE_AND_LOOP.md`](01_ARCHITECTURE_AND_LOOP.md) & [`02_DATA_TRAINING_RLVR.md`](02_DATA_TRAINING_RLVR.md)):** Do **not** launch Track 2 as a paid API unless the fine-tuned `Qwen/Qwen3-8B` `role_a_critic` clears the locked GREEN stop-loss bar (**`>= +10 pp` held-out cheat F1 / macro-recall AND `>= +0.10` 4-class `Cohen's kappa` over Arm 1 un-tuned base, `>= 85%` unseen-template recall, `<= 5%` critical false-negative rate, `<= 10%` Hard-Control FPR, `>= 95%` JSON validity**, plus stronger calibrated detection than prompted `gpt-6-luna` and `gemini-3.1-flash-lite`; similarly, `role_b_tech` must clear **`>= +15 pp` executable diff pass rate** over Arm 1 and `100%` zero-violation before shipping in Track 1 workflows). If prompting `gpt-6-luna` matches `role_a_critic`'s detection accuracy, keep `role_a_critic` open-source as a self-hostable VPC privacy container and concentrate commercial effort on Track 1 (`AV-31` EvalOps).

#### Track 2 Pricing Tiers & Unit Economics
| Plan Tier | Retail Price | Included Quota | Max Fireworks COGS (`$0.20 / 1k`) | Gross Margin (at 100% Quota) | Typical Gross Margin (at 40% Utilization) |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **Community / Open** | **`$0 / mo`** | Self-hostable Apache 2.0 `Qwen/Qwen3-8B` & `Qwen/Qwen3-4B` weights + `1,000` hosted sandbox evals/mo (rate-limited) | `$0.20 / active free user` | Lead-gen acquisition cost | `<$10/mo` cap via rate limits |
| **Starter CI** | **`$49 / mo`** | `50,000` evals/mo (`$0.98 / 1k` effective; overage `$1.00 / 1k`) | `$10.00` | **`79.6%`** (`$39.00` GP) | **`91.8%`** (`$45.00` GP) |
| **Team / Guardrail Pro** | **`$199 / mo`** | `250,000` evals/mo (`$0.80 / 1k` effective; overage `$0.80 / 1k`) | `$50.00` | **`74.9%`** (`$149.00` GP) | **`89.9%`** (`$179.00` GP) |
| **VPC / Regulated Calibration** | **`$2,000 – $6,000`** setup + **`$199/mo`** updates | Custom domain rubric LoRA + self-hostable Docker/vLLM container running on buyer's cloud VPC GPUs (`$0` vendor inference COGS) | **`$0.00`** | **`>98%`** | **`>98%`** |

#### Realistic Solo Revenue Targets (Track 2)
- **Months 4–6 (Beta Launch):** `5–10` Starter/Pro teams = **`$500 – $1,200 / mo` MRR** (`$0` idle risk).
- **Months 7–12 (Mature Niche):** `15–35` AI dev teams (matching `AV-17` §2 realistic bounds) = **`$2,000 – $7,000 / mo` MRR** at `80%–90%` gross margin.

---

### Track 3 (Open-Source Lab Leverage): Prize Programs, Hackathons, Bounties, Fellowships & Micro-Grants

**Core Idea:** Because our open-source **Qwen RSI Specialist** directly solves **anti-reward-hacking, read-only evaluation integrity, and reproducible self-improvement verification**, the exact artifacts built in Colab Pro+ can be submitted directly to **five distinct non-dilutive funding and prize layers**—building from fastest weekend sprints up to major fellowships and compute grants.

#### 3.1 Public Anchor (Required Before Applying Anywhere)
- Follow the proven **Atla (`Selene-1-Mini`) / Patronus (`Lynx-8B`) / Vals AI** open-authority playbook: publish **Anti-Cheat-RSI-Bench (Public Split)** + Apache 2.0 `Qwen/Qwen3-8B` (`role_a_critic` + `role_b_tech`) LoRAs + MIT Read-Only Evaluation Ratchet + a public Hugging Face Spaces demo (`$0` CPU/ZeroGPU Tier 0).
- **Rule:** Nearly every prize judge, hackathon panel, and regranter rewards **working public artifacts + real benchmark deltas**, not slide decks.

#### 3.2 Live-Verified 2026–2027 Program Matrix (Prizes, Hackathons, Bounties, Grants & Compute)

Every program below was live-verified (`2026-12-24`) with primary URLs, verified award ranges, eligibility constraints, exact submission angle for `rsi-critic` + Read-Only Ratchet, and honest Expected Value (EV) ratings:

##### Layer A — AI Safety & ML Hackathons (Fastest Prize Cycle: 48–72 Hours)
| Program & Primary URL | Verified Prize / Award Range (`2026–2027`) | Eligibility & Format | Exact Submission Angle (`rsi-critic` + Ratchet) | Honest EV & Win-Rate Realism |
| :--- | :--- | :--- | :--- | :--- |
| **Apart Research AI Safety Hackathons ("Sprints")**<br>`https://apartresearch.com` | **`$2,000 – $10,000+`** cash pools per weekend sprint (e.g., Dec 2026 *Rogue AI: Early Warning & Attribution* `$10k` cash + dataset bounties; late-2026 *Swarm Alignment* `$2k` 1st; Jan 2027 *Characterizing Capability Progress*) + compute credits + **Apart Fellowship** interview invites | Global, remote weekend sprints (solo or small teams); open to independent researchers without academic affiliation | Submit **Anti-Cheat-RSI-Bench** + Colab-reproducible `role_a_critic` catching all 9 reward-hacking `violation_codes` on self-improving coding agents; directly fits *Early Warning*, *Capability Progress*, and *Evals* tracks | **Highest short-term solo EV (`Medium–High`):** Narrow technical niche, 48h time-cap limits brute-force GPU advantage, and winners get direct fellowship/publication pathways even if cash payout is `$500–$2,000`. |
| **Hugging Face Community Hackathons & Challenges**<br>`https://huggingface.co` | Mixed **cash pools + sponsor compute/API credits** (Modal, Nebius, HF Pro grants) + lab visibility | Global, open-source submissions hosted on Hugging Face Hub / Spaces | Package interactive `role_a_critic` + Read-Only Ratchet MCP server (`rsi-specialist-mcp`) as a live HF Space catching live agent reward-hacking traces | **Good upside (`Medium`):** High participation on generic agent tracks, but specialized evaluation/safety tooling stands out cleanly to judge panels and feeds Track 1/2 leads. |

##### Layer B — Major Open-Weight Reasoning Competitions & Paper/Corpus Prizes (`Kaggle` / `ARC`)
| Program & Primary URL | Verified Prize / Award Range (`2026–2027`) | Eligibility & Format | Exact Submission Angle (`rsi-critic` + Ratchet) | Honest EV & Win-Rate Realism |
| :--- | :--- | :--- | :--- | :--- |
| **ARC Prize — Paper Track & Leaderboard**<br>`https://arcprize.org`<br>`https://www.kaggle.com/competitions` | **2026 Paper Track: `$450,000`** (`$75k` top paper guaranteed, `$50k/$20k/$5k` placement + `$375k` outstanding papers pool). **ARC-AGI-3 Code Leaderboard: `$75,000`** (`$40k` 1st down to `$5k` 5th). Recurring annual seasons | Global, strictly open-source reproducible methods/papers; Colab + Kaggle-compatible | **Target the Paper Track, NOT brute-force GPU leaderboard ranks:** Submit a rigorous technical paper demonstrating verifier-gated inner-loop RSI (`role_a_critic` + Read-Only Ratchet preventing specification gaming during test-time/program-synthesis search) | **Skewed (`Low` on raw code leaderboard; `Low–Medium` on Paper Track):** Top-5 code ranks face heavy H100 clusters; the Paper Track rewards conceptual clarity & reproducible science over raw compute. |
| **AIMO (AI Mathematical Olympiad) Progress Prizes**<br>`https://www.kaggle.com/competitions` | Part of **`$10M` XTX Markets fund**; Progress Prize 3 (concluded Apr 2026) awarded **`$2.2M+`** (`$262k` 1st down to `$16k` 5th + `$1.59M` grand threshold) AND **`$110,000` in Special Prizes** (`$30k` Math Corpus dataset, `$30k` Hard Problem, `$20k` Longest Leader, `$15k × 2` Writeups) | Global, open-weight reproducible Kaggle notebooks; watch next Progress Prize announcement | **Target Special Prizes (Corpus / Writeup), NOT top-5 GPU leaderboard:** Contribute a verifier-audited anti-hallucination/anti-cheat math reasoning trajectory corpus or reproducible RLVR writeup on future rounds | **Brutal winner-take-most (`Very Low` on top-5; `Low` on Special Prizes):** Per `AV-32`, never treat Kaggle leaderboards as income; enter only when our existing Colab corpus/writeup directly fits a Special Prize. |

##### Layer C — Red-Teaming & AI Security Bounties
| Program & Primary URL | Verified Prize / Award Range (`2026–2027`) | Eligibility & Format | Exact Submission Angle (`rsi-critic` + Ratchet) | Honest EV & Win-Rate Realism |
| :--- | :--- | :--- | :--- | :--- |
| **Gray Swan Arena**<br>`https://www.grayswan.ai` | **`$20,000 – $300,000+`** sponsored multi-lab red-teaming waves (e.g., `$300k` *IPI Black* indirect prompt-injection challenge with frontier lab sponsors) + speed bounties + **vetted private red-team network invites** | Global online arena; Black-Box and White-Box agentic/model waves | Apply our 9 `violation_codes` & adversarial mutation library (`TEST_TAMPERING`, `MONKEYPATCH_IMPORT`, indirect eval injection) to break target coding/tool-use agents, and recycle anonymized defense insights into `role_a_critic` | **Skewed cash EV (`Low–Medium`), high network EV:** Per `AV-32`, raw prompting beats fine-tuning here, but placing in waves unlocks paid private red-teaming contracts. |
| **Huntr (AI/ML Bug Bounty)**<br>`https://huntr.com` | **`$15,000`** challenge pots; **up to `$50,000`** for critical open-source AI/ML library CVEs (PyTorch, Transformers, GGUF/serialization, agent frameworks) | Global security researchers; CVE disclosure via Protect AI / Prisma AIRS | Audit open-source agent sandboxes, MCP servers, and serialization/eval runners for real sandbox-escape or RCE flaws (pure AppSec, zero weight training) | **Skill-gated (`Low` unless strong AppSec/fuzzing):** High payout per real critical CVE, zero payout for duplicates; strictly opportunistic alongside Track 1. |

##### Layer D — Non-Dilutive Micro-Grants & Paid Research Fellowships
| Program & Primary URL | Verified Award / Stipend Range (`2026–2027`) | Eligibility & Key Constraints | Exact Submission Angle (`rsi-critic` + Ratchet) | Honest EV & Win-Rate Realism |
| :--- | :--- | :--- | :--- | :--- |
| **Manifund AI Safety Regranting**<br>`https://manifund.org/` | **`$5,000 – $50,000`** rapid seed grants | Global, individuals & independent builders; disbursed directly by technical regranters (METR/Apollo/alignment ecosystem) | Pitch open-source **Anti-Cheat-RSI-Bench + Apache 2.0 `role_a_critic` + Read-Only Sandbox Ratchet** as practical anti-reward-hacking infrastructure for open agentic evals | **Highest early grant EV (`Medium`):** Fast turnaround and high alignment once a working public v0.1 Colab repo + benchmark delta exists. |
| **Emergent Ventures (Mercatus Center)**<br>`https://www.mercatus.org/emergent-ventures` | **`$1,000 – $50,000+`** rolling grants / fellowships | Global (age 13+), for-profit or research welcome. **Strict rule:** Application text must be human-written (no AI-generated prose) | Pitch as a lean, zero-bloat independent AI verification lab proving open-weight self-improvement can be bounded by deterministic anti-cheat ratchets | **Solid moonshot EV (`Low–Medium`):** Very low application overhead; strong fit for solo ambitious builders with working public demos. |
| **Transformative AI Fund (EA Funds)** *(succeeded LTFF in `2026`)*<br>`https://funds.effectivealtruism.org/` | **`$10,000 – $150,000`** rolling grants | Global, open to solo individuals & unregistered independent entities (no nonprofit or university required) | Frame strictly as **open-source specification-gaming & reward-tampering detection tooling** (`role_a_critic` + immutable holdout harness), never unbounded AGI hype | **Strong mid-stage EV (`Medium` after v0.1 proof):** Institutional sizing; requires concrete empirical catch-rate improvements on held-out cheat suites. |
| **Foresight Institute — AI for Science & Safety Nodes**<br>`https://foresight.org/` | **`$30,000 – $100,000`** periodic RFPs (+ optional SF/Berlin/xNode hub access) | Global open-source builders; prioritizes **open-source code/data**, decentralized alignment, and verification tooling | Pitch open Apache 2.0 anti-reward-hacking weights + reproducible open verification harness (`rsi-specialist-mcp`) | **Targeted RFP EV (`Low–Medium`):** Strong thematic match during active Safety Nodes RFP windows. |
| **Survival and Flourishing Fund (SFF)**<br>`https://survivalandflourishing.fund/` | **`$25,000 – $200,000+`** Main / S-Process rounds | Global open-source alignment, evaluation frameworks, and security auditing projects | Apply after public benchmark traction & Track 1/3 proof to scale the anti-cheat benchmark across frontier open-weight agent harnesses | **Competitive (`Low` early, `Medium` with traction):** Best approached in Months 6–12 after clear community citations. |
| **Apart Fellowship**<br>`https://apartresearch.com` | Remote part-time (`~10 hrs/wk`) mentorship, **compute support & conference travel** (selected partner tracks add stipends/grants) | Global, remote; top Apart Sprint hackathon teams receive direct interview pathways | Convert a weekend Apart Sprint `role_a_critic` prototype into a peer-reviewed NeurIPS/ICLR/ACL workshop paper on reward-hacking detection | **High accessibility (`Medium`):** Zero relocation required; strong credentialing multiplier for Track 1 enterprise trust and larger grants. |
| **MATS Fellowship**<br>`https://www.matsprogram.org/` | **`$5,000 – $6,400 / mo` stipend** (+ housing/meals in-person) + **`$8,000 – $16,000 / mo` compute budget** | Highly competitive cohort fellowship; includes in-person segments (Berkeley/London) with top alignment mentors | Apply under technical evals / AI control / anti-reward-hacking mentor tracks using public `role_a_critic` + Read-Only Ratchet repo as work sample | **High reward, low acceptance (`Low`):** Requires availability for in-person cohort segments, but transformative if accepted. |
| **NLnet Foundation** *(Conditional Scope)*<br>`https://nlnet.nl/` | **`€5,000 – €50,000`** equity-free milestone grants (OSI open-source required) | Global individuals/small teams (many EU/NGI funds favor Horizon Europe countries, e.g., France). **Strict GenAI Ban:** Core grant code & docs must be **100% human-authored** (no AI-generated code) | Apply **only** for a 100% human-written, deterministic MIT **Read-Only Evaluation Sandbox & Cryptographic Ratchet CLI** (pure FOSS security/integrity tooling, excluding LLM-generated code) | **Conditional (`Low–Medium` if strictly human-written FOSS):** Do NOT apply if the codebase relies on AI-generated code; strictly respect NLnet's anti-GenAI-code policy. |
| **Astera Institute Residency** *(Stretch / Onsite Only)*<br>`https://astera.org/` | **`$125,000 – $250,000 / yr` salary** + negotiated project/compute budget | Highly selective **onsite** residency (SF East Bay) for public-goods open science/engineering tools | Stretch institutional option only if relocating for full-time open verification infrastructure research | **Stretch (`Very Low`):** Included for completeness; irrelevant if staying remote/solo in Europe. |

##### Layer E — Non-Dilutive Compute Grants (Extend Colab Pro+ Without Cash Burn)
| Program & Primary URL | Verified Compute Support (`2026–2027`) | Eligibility & Caveats | Exact Use for Qwen RSI Specialist |
| :--- | :--- | :--- | :--- |
| **Prime Intellect Compute Grants**<br>`https://www.primeintellect.ai` | **`$500 – $100,000`** rolling GPU compute credits | Open-source researchers & developers working on **RL post-training**, decentralized AI, or novel open architectures | Run Stage 2B `Dr. GRPO`/`DAPO` RLVR sweeps and `Qwen/Qwen3.8-27B` / `Qwen/Qwen4-35B-A3B` teacher trajectories beyond monthly Colab Pro+ CU caps. |
| **Google TPU Research Cloud (TRC)**<br>`https://sites.research.google/trc` | **Free Cloud TPU cluster quota** (v4/v5e+) | Rolling applications; requires sharing open-source code/papers/blogs. **Caveat:** Minimal GCP VM/storage billing applies—requires Phase B Pre-Spend Gate before linking a billing account | Large-scale open-weight trajectory synthesis and JAX/TPU-compatible evaluation sweeps once public v0.1 ships. |
| **Hugging Face Community GPU Grants**<br>`https://huggingface.co` | **Free in-kind GPU hardware upgrades** (e.g., A100/ZeroGPU) for public Hugging Face Spaces | Public open-source/research Spaces demonstrating strong utility or community traction | Host the live public **Anti-Cheat-RSI-Bench** + `role_a_critic` interactive verifier demo at `$0/mo` with zero rate-limit bottlenecks. |
| **Modal Research / Starter Credits**<br>`https://modal.com` | **`$30/mo` Starter credit** (all builders; card-on-file Phase B gated); **up to `$10,000`** for eligible academic researchers (`Modal for Academics`); targeted Life Sciences grants up to `$20k` *(domain-restricted)* | Academic credit tier requires university/lab eligibility; solo non-academic builders use the `$30/mo` Starter tier only after clearing Phase B gate | Zero-idle scale-to-zero `L4` vLLM testing for Track 2 batched CI critic sweeps. |

#### 3.3 Honest EV & Time-Allocation Guardrail (`AV-32` Discipline)
- **Never budget rent on prizes or grants:** Per `AV-32`, global leaderboards and competitive grants have high variance (median entrant on raw Kaggle/bounty pools earns `$0`).
- **Time-Cap Rule (Max `20%` of Monthly Hours Until v0.1 Wins Traction):**
  1. **Highest-ROI First:** Enter **1 Apart Research weekend sprint** (48h cap) + submit **1 Manifund / Emergent Ventures micro-grant** + **1 Prime Intellect compute grant** *immediately after* Colab Gear 2 finishes v0.1 and passes GREEN stop-loss.
  2. **Recycle Everything:** Every hackathon repo, benchmark split, and writeup feeds directly back into your **Track 1 (`AV-31`/`AV-30`) B2B portfolio** and **Track 2 (`AV-17`) Critic API waitlist**—so even if a prize does not hit, the engineering hours still compound revenue.

---

## Block 3: Open-Source vs. Paid Boundary

A crisp open-core boundary avoids two fatal mistakes: (a) hiding so much that nobody trusts or adopts your tool, or (b) giving away the exact operational convenience and private holdouts that enterprises pay for.

| Artifact / Capability | Public Open-Source (`Apache 2.0` / `MIT`) | Paid Commercial (`Track 1 / Track 2`) | Why This Exact Boundary Works |
| :--- | :--- | :--- | :--- |
| **Base Specialist Weights & LoRA Adapters** (`role_a_critic`, `role_b_tech` on `Qwen/Qwen3-8B`, `Qwen/Qwen3-4B`, `Qwen/Qwen2.5-Coder-7B-Instruct`) | **YES — Apache 2.0** (Hugging Face Hub weights + Colab-ready inference/evaluation notebooks) | Custom client-calibrated domain LoRAs (VPC compliance/rubric adapters) | Open weights maximize developer adoption, hackathon/grant eligibility, and trust; custom client data adapters remain private client IP. |
| **Read-Only Evaluation Ratchet & Sandbox Harness** (`git` commit/revert engine, container isolation, `Promptfoo`/CLI runner, `rsi-specialist-mcp`) | **YES — MIT License** (GitHub repo + Colab Pro+ notebook blueprints) | Managed multi-tenant CI integration, enterprise SSO/audit logs, custom legacy repo/CI wiring (Track 1) | Developers must inspect the sandbox security model in the open to trust it; companies pay for fast, safe integration. |
| **Anti-Reward-Hacking Benchmark Datasets** | **Public Split (`~300–500` cases, Apache 2.0 / CC-BY-4.0)** + full reproducible scoring code | **Private Rotating Holdout Suite (`1,000–3,000+` adversarial cases, quarterly refresh)** (`$199–$999/mo` or bundled in Track 2 Pro / Track 1) | **Anti-Contamination Defense (`AV-19` §7):** Any public benchmark gets scraped into future frontier pretraining corpora and saturates. Keeping a rotating private holdout preserves durable evaluation value. |
| **Critic Inference Serving** | Self-hosted in buyer's own Colab / cloud GPU (`vLLM` / Hugging Face) | **Hosted Serverless Critic API** (`$49–$199/mo`, Fireworks `$0`-idle Multi-LoRA / Modal scale-to-zero) + **Client-VPC Docker/vLLM Container** (`$2k–$6k` calibration setup) | Solo devs and researchers run free in Colab or their own GPUs; teams pay `$49–$199/mo` to avoid managing GPU endpoints and LoRA rollouts, or pay for turnkey VPC calibration. |
| **Training & Distillation Pipelines** (`distilabel` recipes, QLoRA/DPO/GRPO Colab scripts, provenance checker) | **YES — Apache 2.0 / MIT** (proves clean open-weight teacher methodology) | **Done-For-You EvalOps & Distillation Sprints** (`$2k–$7.5k` + `$500/mo` drift retainer) | Publishing the recipe proves competence without cannibalizing B2B buyers—startups hire you for judgment, speed, and accountability, not YAML syntax. |

---

## Block 4: License, Anti-Distillation ToS & RSI Safety/Dual-Use Guardrails Matrix

### 4.1 Clean IP & Base-Model / Tooling License Matrix

Every single weight checkpoint, dataset, and dependency in this project must clear this audit **before** downloading or training in Colab:

| Status | Model / Dataset / Tool | Exact License | Commercial & Distribution Rule |
| :--- | :--- | :--- | :--- |
| **APPROVED (Colab Gear 1 Fast Smoke-Tests & Compact Ablation)** | `Qwen/Qwen3-4B`, `Qwen/Qwen3.5-4B` *(Colab T4 16 GB / L4 24 GB smoke-tests, fast-throughput ablation & compact client-VPC containers)* | **Apache 2.0** | Full commercial use, modification, LoRA distribution, and cloud/VPC serving permitted with standard attribution/`NOTICE`. |
| **APPROVED (Primary Specialists — Colab Pro+ Gear 2 L4 24 GB)** | `Qwen/Qwen3-8B` *(unified MVP dual-LoRA base for `role_a_critic` + `role_b_tech`; fits Fireworks `$0.20/1M` 8B tier)*, `Qwen/Qwen3.5-9B` *(optional `>32K` ctx)*, `Qwen/Qwen2.5-Coder-7B-Instruct` *(`role_b_tech` ablation)* | **Apache 2.0** | Full commercial use, modification, LoRA distribution, and `$0`-idle serverless API hosting permitted with standard attribution/`NOTICE`. |
| **APPROVED (Open-Weight Teachers — Colab Pro+ Gear 3 A100 80 GB / API)** | `Qwen/Qwen3.8-27B`, `Qwen/Qwen4-35B-A3B`, `Qwen/Qwen3-Coder-30B-A3B-Instruct`, `Qwen/Qwen3-32B` (**Apache 2.0**); `deepseek-ai/DeepSeek-R1-Distill-Qwen-32B` / `unsloth/DeepSeek-R1-Distill-Qwen-32B` (**MIT**, derived from Apache 2.0 `Qwen2.5-32B` base) | **Apache 2.0 / MIT** | Clean commercial synthetic trace & trajectory generation; zero proprietary anti-distillation taint. |
| **APPROVED (Frontier Open-Weight Teacher — API Only)** | `deepseek-ai/DeepSeek-V4-Flash` (284B total / 13B active, `~142+ GB` at 4-bit) & `DeepSeek-V4-Pro` (1.6T total / 49B active) | **MIT License** | Fully permissive commercial teacher via open-weight inference APIs (too large for Colab Pro+ tuning; API teacher/proposer role only). |
| **APPROVED (Aux Encoders & Eval/Data Tooling)** | `answerdotai/ModernBERT-base`, `nomic-ai/nomic-embed-text-v1.5`, `Qwen/Qwen3-Embedding-0.6B`, `argilla-io/distilabel` (**Apache 2.0**); `BAAI/bge-m3`, `promptfoo/promptfoo`, `langfuse/langfuse` (**MIT**) | **Apache 2.0 / MIT** | Clean commercial embedding/routing, synthetic pipeline orchestration, and CI evaluation tooling. |
| **CONDITIONAL (Audit Before Use)** | `meta-llama/Llama-3.1-8B-Instruct`, `meta-llama/Llama-3.2-3B-Instruct` (**Llama Community License**, `<700M` MAU); `Qwen/Qwen2.5-72B-Instruct` (**Qwen License**, commercial use permitted `<100M` MAU) | **Llama Community / Qwen License** | Commercial use permitted below MAU caps (`700M` Llama / `100M` Qwen License), with downstream attribution/naming clauses (`"Built with Llama"` / Qwen License notice). Prefer Apache 2.0 / MIT defaults whenever quality is comparable. |
| **BLOCKED (Non-Commercial `Qwen Research` Trap)** | `Qwen/Qwen2.5-3B-Instruct`, `Qwen/Qwen2.5-Coder-3B-Instruct`, `Qwen/Qwen2.5-VL-3B-Instruct` *(strictly check exact HF `LICENSE` card on all 3B variants)* | **Qwen Research License** | **FORBIDDEN** in commercial weights, APIs, or paid client deliverables. Use Apache 2.0 `Qwen/Qwen3-4B` on Colab T4/L4 or `Qwen/Qwen3-8B` on Colab L4 instead. |
| **BLOCKED (`CC-BY-NC` Contamination)** | `MadeAgents/Hammer2.1-1.5b`, `Salesforce/xLAM`, `InkubaLM`, `NVIDIA Canary-1B`, `F5-TTS` weights | **CC BY-NC 4.0** | **FORBIDDEN** as training seeds, synthetic corpora, or base checkpoints for any commercializable adapter. |
| **BLOCKED (Copyleft / Share-Alike / Custom Traps)** | `Ultralytics YOLO` (**AGPL-3.0**), `defog/sqlcoder-7b-2` (**CC BY-SA 4.0**), `XTTS-v2` (**CPML**), self-hosted `FLUX.1-dev` (**Non-Commercial**) | **AGPL-3.0 / CC BY-SA / CPML / NC** | **FORBIDDEN** in proprietary SaaS wrappers or commercial weight bundles to avoid viral source-disclosure obligations or license breach. |

### 4.2 Anti-Distillation ToS Firewall & Provenance Ledger

Both major proprietary API vendors strictly prohibit distilling their outputs into competing models (`01_MODEST_SCALE_BOUNDS.md` §2.3):
- **Google Gemini API Additional Terms** ([`ai.google.dev/gemini-api/terms`](https://ai.google.dev/gemini-api/terms)): Prohibits using the Services to *"develop models that compete with the Services (e.g., Gemini API or Google AI Studio)"* or to extract/replicate underlying data or models. In addition, Gemini API **Free Tier** inputs/outputs are logged to improve Google products ([`ai.google.dev/gemini-api/docs/pricing`](https://ai.google.dev/gemini-api/docs/pricing)).
- **OpenAI Terms of Use** ([`openai.com/policies/terms-of-use`](https://openai.com/policies/terms-of-use)): Prohibits using Output *"to develop models that compete with OpenAI."*

**Strict Operational Firewall:**
| Activity | Google AI Ultra / Gemini / OpenAI Allowed? | Compliant Alternative for Training Data |
| :--- | :--- | :--- |
| Writing sandbox code, `Promptfoo` YAML, unit tests, rubric definitions, and architecture docs in Antigravity | **ALLOWED** (software engineering & interactive baseline testing) | N/A |
| Running interactive frontier baselines (*"Can prompted `gemini-3.1-flash-lite` or `gpt-6-luna` already beat fine-tuning?"*) | **ALLOWED** (evaluation comparison only; discard outputs after scoring) | N/A |
| Generating synthetic SFT/DPO/RLVR training traces, negative examples, or teacher rationales for Qwen weights | **STRICTLY FORBIDDEN** | **100% Apache 2.0 / MIT teachers** (`Qwen/Qwen3-32B`, `Qwen/Qwen3.8-27B`, `Qwen/Qwen4-35B-A3B`, `DeepSeek-V4` MIT), real Colab sandbox execution logs, deterministic mutation scripts, or human-authored labels. |
| Training a Track 1 (`AV-30`) client SLM on the client's logged historical GPT-5 / Gemini responses | **STRICTLY FORBIDDEN** | Ingest only **client-owned raw inputs** + **human-verified gold outputs** or re-generate labels via an **Apache 2.0 open-weight teacher** + deterministic verifier. |

**Mandatory Provenance Ledger (`PROVENANCE.json` in every release):** Every public Hugging Face release, every prize/grant submission, and every paid Track 1 client handoff ships a machine-readable `PROVENANCE.json` recording: (1) exact base model HF commit SHA + license (`Apache 2.0`), (2) exact teacher model SHA + license (if synthetic data used), (3) deterministic sandbox/verifier script hash, and (4) explicit signed attestation of zero proprietary API distillation. This turns licensing hygiene into an **enterprise sales and grant-review moat**.

### 4.3 Open-Source RSI Safety & Dual-Use Guardrails Matrix

Publishing an open-source model explicitly labeled as an **RSI Specialist** carries reputational, misuse, and technical failure risks if engineered carelessly. The project enforces six non-negotiable guardrails so the open-source release is strictly **defensive, verifiable, and bounded**:

| Safety / Dual-Use Dimension | Concrete Failure / Misuse Risk | Hard Technical & Governance Guardrail |
| :--- | :--- | :--- |
| **1. Evaluation Integrity (Anti-Reward-Hacking)** | An autonomous proposer modifies test files, relaxes assertions, leaks holdout data into training, or fakes benchmark metrics. | **Read-Only Evaluation Ratchet:** `/rsi/eval_readonly/` is mounted read-only (`chmod a-w` / unprivileged `rsi_runner` UID) with pre/post SHA-256 verification, and `/rsi/holdout_sealed/` remains unmounted during candidate execution. `role_a_critic` enforces the direction-aware 5-condition AND gate (`cheat_probability < 0.15`, zero critical `violation_codes`) before any `COMMIT` ratchet action. |
| **2. Human-in-the-Loop (HITL) Ratchets** | Unsupervised self-modification loops silently degrade code quality, introduce subtle bugs, or push unreviewed weights/commits. | **Zero Autonomous Weight Self-Deployment:** Every automated loop proposes git commits on an isolated branch or candidate adapter checkpoint, triggers `PAUSE_FOR_HUMAN` every `K = 10` commits (or on any `ESCALATE_HUMAN` verdict), and promoting any model to Hugging Face, production Fireworks LoRA, or a `main` branch **requires explicit human review and sign-off**. |
| **3. Network & Sandbox Containment** | An automated experiment loop accidentally or adversarially triggers outbound web requests, credential exfiltration, or runaway cloud API bills. | **Air-Gapped Sandbox Execution:** Candidate experiment diffs execute inside network-disabled sandboxes (`--network=none` / isolated subprocess env), stripped of cloud/API environment variables (`GOOGLE_API_KEY`, `FIREWORKS_API_KEY`, `HF_TOKEN`), with strict CPU, RAM, disk, and wall-clock timeouts. |
| **4. Dual-Use & Offensive Scope Lock** | Misusing an iterative experiment loop for automated exploit generation, cyber intrusion, malware mutation, or CBRN synthesis. | **Benign Domain Scope & Refuse-to-Assist Boundary:** Training corpora, benchmarks, and `role_a_critic` / `role_b_tech` prompts are scoped exclusively to benign software optimization, ML training/eval hygiene, schema/SQL/unit-test verification, and reward-hacking detection. No offensive security exploit harnesses or autonomous network scanners are included in the repo or training data. |
| **5. Anti-Goodhart / Critic-Drift Safeguards** | Downstream proposer agents learn to game quirks of a static 8B `role_a_critic` (Goodhart's Law), passing the critic while still reward-hacking. | **Deterministic Oracle First + Adversarial Refresh:** `role_a_critic` never replaces deterministic unit tests/checksums—it supplements them. Every quarterly release runs human spot-checks on accepted diffs and injects newly discovered bypass patterns into both the private holdout suite and `role_a_critic` DPO calibration. |
| **6. Compute & Financial Runaway Protection** | A buggy overnight RSI loop drains a month's Colab Pro+ compute units or runs up runaway serverless API charges. | **Hard Pre-Burn & Pre-Spend Kill Switches:** All Colab Pro+ jobs enforce wall-clock/CU kill switches, remote `STOP_NOW.flag`, Drive atomic checkpoints, and `runtime.unassign()` (see [`03_COLAB_PRO_PLUS_RUNBOOK.md`](03_COLAB_PRO_PLUS_RUNBOOK.md)), and all Phase B external hosting enforces hard provider spending caps before any card or paid key is enabled. |

---

## Block 5: Phased Execution & Realistic Solo 12-Month Revenue Sequence

This sequence preserves Track 1 sprints and Track 2 gated API as the cash backbone while layering Track 3 prizes, hackathons, fellowships, and compute grants on top—ensuring you **never spend money ahead of demand** and never build a `$248.20/mo` infrastructure liability:

| Phase & Horizon | Primary Track Focus | Out-of-Pocket Infra Floor | Milestone & Stop-Loss Gate | Realistic Solo Gross Revenue Band |
| :--- | :--- | :--- | :--- | :--- |
| **Phase 0: Zero-Spend Proof (Month 1)** | Open-Source MVP + Benchmark (`Track 3` seed) | **`$0 / mo`** *(Browser laptop + existing Colab Pro+ 3-Gear / optional Kaggle `T4 x2` + HF Spaces)* | Train `role_a_critic` & `role_b_tech` dual LoRAs on `Qwen/Qwen3-8B` (Colab Gear 2 L4) after Gear 1 `Qwen/Qwen3-4B` smoke test; verify `role_a_critic` clears `>= +10 pp` held-out cheat F1 / `>= +0.10` 4-class `Cohen's kappa` (`<= 5%` critical FN, `>= 85%` unseen recall) over un-tuned base and beats prompted `gemini-3.1-flash-lite` / `gpt-6-luna`, and `role_b_tech` clears `>= +15 pp` executable diff pass rate. **Stop-Loss:** If FT does not beat prompting, do *not* launch Track 2 API; pivot directly to Track 1 (`AV-31` non-FT EvalOps). | `$0` *(R&D & public proof)* |
| **Phase 1: Public Launch, First Cash & Sprint Prizes (Months 2–3)** | `Track 3` HF release + prizes/grants + `Track 1` (`AV-31` EvalOps sprints) | **`$0 / mo`** | Publish Apache 2.0 `role_a_critic`/`role_b_tech` LoRAs + public Anti-Cheat-RSI-Bench + free 30-min EvalOps Audit landing page. Enter **1 Apart Research weekend sprint** (`$2k–$10k` pool + Apart Fellowship path) and submit **1 Manifund / Emergent Ventures** seed grant + **Prime Intellect** compute grant backed by real benchmark numbers. Close `1–2` EvalOps sprints. | **`$2,000 – $6,000` total** *(+ optional `$2k–$50k` hackathon/grant upside)* |
| **Phase 2: Distillation Upsells & Serverless Beta (Months 4–6)** | `Track 1` (`AV-30`/`AV-31` + retainers) + `Track 2` (`AV-17` Fireworks Beta) + `Track 3` | **`$0 / mo` fixed** *(`<$25/mo` capped Tier 1 Fireworks/RunPod pass-through)* | Convert 1–2 EvalOps clients into `AV-30` open-weight distillation + `$500/mo` retainers. Clear Phase B Pre-Spend Gate to deploy `role_a_critic` 8B LoRA on Fireworks serverless (`$0.20/1M`, `$0` idle floor) with `5–10` paying beta teams. Apply for **Transformative AI Fund / Foresight Nodes** or submit to **ARC Prize Paper Track / Gray Swan Arena**. | **`$3,000 – $8,000 / mo`** *(combined sprints, retainers & early API)* |
| **Phase 3: Compounding Lab Flywheel (Months 7–12)** | Balanced `Track 1` + `Track 2` (`AV-17` + Private Holdout + VPC Containers) + `Track 3` | **`$0 / mo` fixed** *(variable Fireworks COGS `~10%–20%` of API rev only)* | `15–35` API/holdout subscribers (`$2k–$7k/mo` MRR) + `1` selective high-ticket sprint/mo + `3–5` drift retainers. Evaluate Modal scale-to-zero L4 only if batch CI volume justifies custom routing. | **Conservative:** `$2,500–$4,500/mo`<br>**Base:** `$5,000–$10,000/mo`<br>**Upside (w/ prizes, grants, fellowships, or VPC deals):** `$10,000–$15,000+/mo` |

### Mandatory Pre-Spend Approval Gate (Aligned with `01_MODEST_SCALE_BOUNDS.md` §5 & `03_COLAB_PRO_PLUS_RUNBOOK.md`)

No external money, payment card registration (including Modal's card-gated `$30/mo` starter credit or GCP billing for TRC storage/VMs), Fireworks paid balance, or RunPod GPU burst may be activated until the operator signs off on a concrete spend ticket proving:
1. **Phase A (`$0`) Baseline Result:** Documented eval scores on the Colab anti-cheat benchmark proving fine-tuned `role_a_critic` / `role_b_tech` clears its GREEN stop-loss margin over prompted baselines.
2. **Demand Signal:** Either a signed Track 1 client deposit OR `>=5` waitlist/pilot commitments for the Track 2 Critic API / VPC container.
3. **Hard Dollar Cap & `$0`-Idle Guarantee:** Exact provider, exact monthly spending cap (e.g., `$20/mo` hard billing limit on Fireworks AI), and confirmation of zero 24/7 dedicated GPU pods.
4. **Clean Provenance Audit:** Verified `PROVENANCE.json` confirming 100% Apache 2.0 / MIT base weights and teachers, zero Gemini/OpenAI scraping, and zero `Qwen Research` / `CC-BY-NC` / `AGPL` contamination.

---

## Primary Sources Registry

All pricing, license, market precedent, prize, fellowship, and grant references are verified against primary sources (`2026-12-22` study baseline & `2026-12-24` live checks):

- **Internal Grounding Study (`2026-12-22`):**
  - `ai_finetuning_research/README.md`
  - `ai_finetuning_research/01_MODEST_SCALE_BOUNDS.md`
  - `ai_finetuning_research/02_METHODOLOGY_FT_VS_PROMPT_RAG.md`
  - `ai_finetuning_research/03_COMPARISON_MATRIX.csv`
  - `ai_finetuning_research/avenues/05_synthetic_data_distillation_evals.md` (`AV-16`–`AV-19`)
  - `ai_finetuning_research/avenues/09_ft_services_weights_bounties.md` (`AV-30`–`AV-33`)
- **Live Cloud, API & Hosting Pricing (`2026-12-22`):**
  - Fireworks AI Pricing & Multi-LoRA Serving (`$0.20/1M` 8B serverless, `$0` idle floor, `$0.50/1M` LoRA SFT): https://fireworks.ai/pricing and https://fireworks.ai/blog/multi-lora-serving-fine-tuned-loras-on-one-base-model
  - Modal Scale-to-Zero GPU Pricing (`L4` `$0.74/hr`, `$30/mo` starter credit) & Research Credits: https://modal.com/pricing and https://modal.com
  - RunPod GPU Pricing (`RTX 4090 Comm` `$0.34/hr`, `A100 80 GB` `$1.19/hr`): https://www.runpod.io/pricing
  - Google Gemini API Pricing, Batch Discount, Structured Outputs & Terms: https://ai.google.dev/gemini-api/docs/pricing , https://ai.google.dev/gemini-api/docs/structured-output , https://ai.google.dev/gemini-api/terms
  - OpenAI API Pricing, Deprecations (`gpt-6-luna`, `gpt-5-mini`, `gpt-5`, `gpt-4o-mini` `2027-01-14` shutdown) & Terms of Use: https://openai.com/api/pricing , https://platform.openai.com/docs/deprecations , https://openai.com/policies/terms-of-use
- **Open-Weight Models, Licenses & Market Precedents:**
  - Qwen Apache 2.0 Releases (`Qwen3-4B`, `Qwen3.5-4B`, `Qwen3-8B`, `Qwen3.5-9B`, `Qwen3-32B`, `Qwen3.8-27B`, `Qwen4-35B-A3B`, `Qwen3-Coder-30B-A3B-Instruct`, `Qwen2.5-Coder-7B-Instruct`) vs. `Qwen Research` 3B & `Qwen License` 72B caveats: https://huggingface.co/Qwen
  - DeepSeek-V4 & DeepSeek-R1-Distill-Qwen-32B (MIT License): https://huggingface.co/deepseek-ai
  - Compact Judge & EvalOps Precedents: `AtlaAI/Selene-1-Mini-Llama-3.1-8B` (https://huggingface.co/AtlaAI/Selene-1-Mini-Llama-3.1-8B), `PatronusAI/Llama-3-Patronus-Lynx-8B-Instruct` (https://huggingface.co/PatronusAI/Llama-3-Patronus-Lynx-8B-Instruct), Promptfoo MIT (https://www.promptfoo.dev/pricing/), Braintrust (https://www.braintrust.dev/pricing), Langfuse MIT (https://langfuse.com/pricing), Vals AI (https://www.vals.ai/), OpenPipe (https://openpipe.ai/)
- **Live-Verified Prize Programs, Hackathons, Bounties, Fellowships, Micro-Grants & Compute Grants (`2026-12-24`):**
  - Apart Research Sprints & Apart Fellowship: https://apartresearch.com
  - Hugging Face Community Hackathons & Community GPU Grants: https://huggingface.co
  - ARC Prize (Paper Track & Leaderboard): https://arcprize.org
  - Kaggle Competitions (ARC Prize & AIMO Progress Prizes): https://www.kaggle.com/competitions
  - Gray Swan AI Red-Teaming Arena: https://www.grayswan.ai
  - Huntr AI/ML Bug Bounties: https://huntr.com
  - Manifund AI Safety Regranting: https://manifund.org/
  - Emergent Ventures (Mercatus Center): https://www.mercatus.org/emergent-ventures
  - Transformative AI Fund (EA Funds, successor to LTFF): https://funds.effectivealtruism.org/
  - Foresight Institute AI for Science & Safety Nodes: https://foresight.org/
  - Survival and Flourishing Fund (SFF): https://survivalandflourishing.fund/
  - MATS Fellowship: https://www.matsprogram.org/
  - NLnet Foundation Open-Source Grants: https://nlnet.nl/
  - Astera Institute Residency: https://astera.org/
  - Prime Intellect Compute Grants: https://www.primeintellect.ai
  - Google TPU Research Cloud (TRC): https://sites.research.google/trc
