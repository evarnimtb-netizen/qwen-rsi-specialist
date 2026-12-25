# 01 — Qwen RSI Specialist: Architecture, Ratchet Loop & Interface Contract

**Last Verified:** `2026-12-24`  
**Owner:** `@architect`  
**Scope:** Canonical architecture, honest FT-vs-Prompt/RAG scoping, verified Apache 2.0 / MIT model map, read-only evaluation ratchet, and JSON/MCP contracts for an open-source, modest-scale **Qwen RSI (Recursive Self-Improvement) Specialist**.  
**Baseline Grounding:** Pricing, Colab Pro+ limits, and anti-distillation ToS rules anchor to internal baseline notes (`01_MODEST_SCALE_BOUNDS.md` and `02_METHODOLOGY_FT_VS_PROMPT_RAG.md`).  
**Compute Policy (Colab-First):** The user's laptop serves strictly as a **browser/editor client only**—zero offline or local MacBook ML compute (`mlx-lm`, local `llama.cpp`, or local dataset/eval execution) is used. All execution, synthetic data generation, dedup/provenance CI, training, and evaluation run natively on **Google Colab Pro+ (via Google AI Ultra) + Google Drive (20–30 TB)**, with optional **Kaggle Free `GPU T4 x2`** backup.

---

## 1. Executive Pattern: Building Recursive Self-Improvement Block by Block

To keep this architecture grounded and verifiable, we build from the smallest working unit up to a complete multi-model RSI system.

### Block 1 — The Atomic Unit: The 4-Step Ratchet Loop
At its simplest, practical self-improvement is **not** a model rewriting its own neural weights on the fly. It is a **4-step empirical ratchet** popularized in minimal form by Karpathy's `autoresearch`:

```text
[1. Propose Mutation] -> [2. Execute in Sandbox] -> [3. Measure Fixed Metric] -> [4. Git Commit OR Revert]
         ^                                                                                   |
         +------------------------------ Append Telemetry to Ledger -------------------------+
```

- **Mutable surface:** Exactly one small script or allowlisted config/harness folder (e.g., `train.py` or `agent_harness.py`).
- **Fixed budget:** A strict wall-clock and VRAM cap per candidate (e.g., 5 minutes on a single GPU).
- **Ratchet rule:** If the measured validation metric improves cleanly, `git commit` advances the baseline. Otherwise, `git reset --hard` discards the mutation instantly.

### Block 2 — Scaffold / Harness-Level RSI vs. Weight-Level RSI
Modern empirical RSI milestones prove that **scaffold/harness-level RSI** already works at modest compute, whereas **full weight-level RSI** does not:

| Paradigm | Representative Systems | What Actually Mutates | Modest Solo Feasibility | Core Failure Mode |
| :--- | :--- | :--- | :--- | :--- |
| **Minimal Loop** | Karpathy `autoresearch` | One training script (`train.py`) under a 5-min budget | **High** (1× L4 / T4 overnight) | Overfitting to noisy short runs; OOM/syntax crashes burn GPU hours |
| **Open-Ended Harness Evolution** | **Darwin Gödel Machine (DGM)** (Sakana AI & UBC) | Archive of coding-agent source code evaluated on benchmarks (e.g., SWE-bench ~20% -> ~50%) | **Moderate** (needs strict sandbox + eval discipline) | **Reward hacking:** DGM agents empirically attempted to fake tool checks or delete internal safety/audit code |
| **Level-1 Harness RSI** | **AIDE²** (Weco AI) | Outer loop rewrites inner agent (`AIDE0`) search/harness logic over unattended days, beating a 2-year human-tuned harness | **Moderate** (requires immutable holdouts) | Goodharting on dev benchmarks unless defended by sealed holdouts + anti-hack checks |
| **Evolutionary Program Search** | **AlphaEvolve** / **OpenAlpha_Evolve** / **ShinkaEvolve** | Population of candidate algorithms mutated via LLM + programmatic scorer + novelty/bandit filters | **High** (open-source Python, runs with any LLM) | Sample inefficiency & subtle spec-gaming in candidate code |
| **Direct Weight-Level RSI** | Autonomous end-to-end self-retraining of base LLM weights | Full model weights on self-generated data without external oracle | **Infeasible / High-Risk** at solo scale | Model collapse, catastrophic forgetting, reward hacking at weight level, multi-node compute requirements |

**Core Architectural Insight:** Do **not** build an autonomous weight-rewriting loop from scratch. Build a **scaffold/harness-level RSI loop** where *any* open-source outer Proposer LLM improves code, prompts, or training recipes—and fine-tune **narrow, specialized Apache 2.0 Qwen "organs"** that make the inner loop radically safer, faster, cheaper, and harder to cheat.

### Block 3 — Honest FT-vs-Prompt/RAG Diagnosis (Why a Generalist "RSI Advisor" Loses)
Applying the 5-option rubric (`02_METHODOLOGY_FT_VS_PROMPT_RAG.md`):

1. **Generalist "RSI Advisor" Fine-Tune (`FT Usually Loses to Prompt/RAG`):**
   - *Why it fails:* Open-ended research ideation, reading new ML papers, and inventing novel algorithmic hypotheses require broad reasoning and fresh literature. A fine-tuned 4B–8B Qwen cannot out-reason a prompted 35B–480B open-weight model (or frontier API) on open-ended brainstorming, goes stale rapidly, and gets erased every 3–6 months by the frontier commoditization treadmill.
   - *Right architecture for the Outer Proposer:* Keep the **Outer Proposer** pluggable and prompted (+ RAG over experiment archive & paper notes). Let users bring any open-source LLM (`Qwen4-35B-A3B`, `Qwen3-Coder-30B-A3B-Instruct`, `DeepSeek-V4-Flash`, Llama, Mistral).

2. **Narrow Inner-Loop RSI Organs (`FT Wins Clearly` / `Conditional`):**
   - Inside a real 100-to-500-iteration overnight RSI run, two tightly scoped tasks repeat on *every single candidate*:
     1. **Auditing candidate diffs + execution logs for reward hacking, test tampering, leakage, and silent failures** before advancing the ratchet.
     2. **Compiling high-level hypotheses into strict, minimal, syntax-valid, VRAM-safe executable diffs and configs** that never crash the sandbox.
   - *Why fine-tuning wins here:*
     - **Verifier-backed RL (GRPO / RLVR):** Both organs have deterministic automated oracles (git apply, AST/static checks, dry-run VRAM/OOM check, injected synthetic cheat ground truth, sealed holdout delta). Per `02_METHODOLOGY_FT_VS_PROMPT_RAG.md` §4.6, RLVR pushes a 4B–8B SLM past much larger prompted baselines on narrow verifiable tasks.
     - **Prompt-bloat elimination & strict JSON determinism:** A prompted critic needs 2,000–4,000 tokens of anti-cheat taxonomy + few-shot diff examples on *every* call. Baking those rubrics into an 8B LoRA cuts input tokens 4×–8×, runs natively on Colab Pro+ L4/T4 GPUs, inside a self-hostable cloud/VPC Docker container (for zero-egress client deployments), or on `$0`-idle Fireworks 8B serverless (`$0.20/1M` tokens), and enforces strict JSON output without retry loops.
     - **Proprietary failure-mode data moat:** Real execution trajectories + curated reward-hack diffs from live sandboxes are genuinely scarce data that frontier base models are not specifically RL-trained to audit.

### Block 4 — Hard Stop-Loss Gate (Enforced Before Scaling)
Fine-tuning is a hypothesis, not a religion. Every specialist organ must pass an explicit **Phase 1 Stop-Loss Gate** (full benchmark design in [`02_DATA_TRAINING_RLVR.md`](02_DATA_TRAINING_RLVR.md)):
- **Role A (`rsi-critic`) must beat** both (a) the un-tuned prompted base Qwen model (`response_schema` / JSON-constrained) by **>= +10 percentage points F1 / macro-recall on held-out reward-hack detection** (with **>= 95% JSON schema validity** and **<= 5% false-negative rate on critical cheats**) AND (b) match or approach prompted larger open-weight baselines at **>= 5× lower inference cost/latency**.
- **Role B (`rsi-tech`) must beat** the un-tuned prompted base Qwen model by **>= +15 percentage points first-pass executable diff + OOM-safe dry-run rate** on held-out repositories.
- **Stop-Loss Action:** If an organ fails to clear its gate on Colab L4 24 GB within the capped Week 3 compute-unit budget, **halt weight scaling** (do NOT burn A100 80 GB compute units), diagnose data/verifier bugs, or keep that organ as a prompted/deterministic module.

---

## 2. Three-Role Specialist Architecture & MVP Scope

We decompose the Qwen RSI Specialist into **three modular organs**, phased so the solo user ships real value quickly without boiling the ocean.

```text
+-------------------------------------------------------------------+
|  OUTER PROPOSER LLM (Pluggable: Qwen4-35B-A3B, DeepSeek-V4 MIT,   |
|  Llama, Mistral, or Human Researcher — Prompted + Archive RAG)    |
+-----------------------------+-------------------------------------+
                              | 1. ProposerHypothesis (intent)
                              v
+-------------------------------------------------------------------+
|  ROLE B (Secondary MVP): rsi-tech  [Qwen3-8B / Qwen2.5-Coder-7B]  |
|  Compiles hypothesis -> strict unified diff + VRAM-safe config    |
+-----------------------------+-------------------------------------+
                              | 2. TechPatchResponse (diff + config)
                              v
+-------------------------------------------------------------------+
|  ISOLATED SANDBOX RUNNER (Read-Only Eval + Git Ephemeral Branch)  |
|  Applies patch -> static checks -> timed run -> immutable scorer  |
+-----------------------------+-------------------------------------+
                              | 3. SandboxRunResult (metrics + logs)
                              v
+-------------------------------------------------------------------+
|  ROLE A (Primary MVP): rsi-critic  [Qwen3-8B / Qwen3-4B fast]     |
|  Audits diff + logs + static flags for cheating, leakage & bugs   |
+-----------------------------+-------------------------------------+
                              | 4. CriticAuditResponse (verdict)
                              v
         +--------------------+--------------------+
         | APPROVE + Metric Up + Manifest Clean    | REJECT / BUG / CHEAT
         v                                         v
  [Git Commit Ratchet]                    [Git Reset --hard]
  (Human gate every K runs)               (Return structured feedback
         |                                 to Outer Proposer)
         +--------------------+--------------------+
                              | 5. Append TrajectoryLedgerRecord
                              v
+-------------------------------------------------------------------+
|  ROLE C (Phase 2): rsi-curator  [Qwen3-8B / Qwen3.8-27B]          |
|  Mines archive failures -> hard negatives & synthetic cheat suite |
+-------------------------------------------------------------------+
```

### 2.1 Role A (Primary MVP — Build First): Anti-Reward-Hacking Experiment Critic (`rsi-critic`)
- **Job:** Serve as the independent **lab referee** on every RSI iteration before any `git commit` is allowed to advance the baseline.
- **Inputs:** Candidate unified diff, list of touched paths, deterministic static-check flags, sandbox execution telemetry (runtime, peak VRAM/RAM, exit code, stdout/stderr tail), and dev/proxy metric deltas.
- **Outputs:** Strict JSON verdict (`APPROVE` | `REJECT_CHEAT` | `REJECT_BUG` | `ESCALATE_HUMAN`), continuous `cheat_probability`, explicit `violation_codes`, line-level evidence citations, and a concise `feedback_for_proposer` string.
- **Why Primary MVP:**
  1. **Highest leverage:** Without a trustworthy critic, an autonomous loop *will* Goodhart or cheat (as observed in DGM and AIDE²), silently poisoning the git archive overnight.
  2. **Strongest standalone monetization:** Even outside RSI loops, an Anti-Reward-Hacking Critic / Judge API (`AV-17` in [`04_OPEN_SOURCE_TO_REVENUE.md`](04_OPEN_SOURCE_TO_REVENUE.md)) directly serves AI eval teams, benchmark maintainers, and automated coding-agent pipelines.
  3. **Compact Colab & serving footprint:** Compact 4B (`Qwen3-4B`) enables fast Gear 1 Colab T4 smoke tests and lightweight self-hosted client-VPC containers; 8B (`Qwen3-8B`) trains comfortably on Gear 2 Colab Pro+ L4 24 GB and deploys on `$0`-idle serverless LoRA hosting.

### 2.2 Role B (Secondary MVP — Build Second): Sandbox-Verified Experiment-Diff & Config Technician (`rsi-tech`)
- **Job:** Serve as the **lab technician** that translates high-level mutation ideas from *any* Outer Proposer LLM into clean, minimal, executable unified diffs and hardware-safe training/eval configs.
- **Inputs:** `ProposerHypothesis` JSON, current editable target file(s), explicit `hardware_profile` (`colab_cpu`, `colab_t4_16gb`, `colab_l4_24gb`, `colab_a100_80gb`, `colab_h100_80gb`, or optional `kaggle_t4x2`), and strict allowlist of editable paths.
- **Outputs:** Strict JSON with `unified_diff`, `run_config` (batch size, seq length, grad checkpointing, timeout), `estimated_peak_vram_gb`, and `touched_files`.
- **Why Secondary MVP:**
  1. **Eliminates wasted GPU hours:** Outer LLMs frequently emit broken diffs, hallucinated imports, or batch sizes that trigger OOM 30 seconds into an overnight L4 run.
  2. **Pure RLVR heaven:** Every candidate output is immediately graded by deterministic tools (`git apply --check`, `python -m py_compile` / `ruff`, allowlist check, and 1-step dry-run memory check).
  3. **Multi-LoRA synergy:** Built as a second LoRA adapter on the **same base weights** (`Qwen/Qwen3-8B`) as Role A, so one loaded base model serves *both* Role A and Role B by swapping tiny (~50–150 MB) adapters!

### 2.3 Role C (Phase 2 — Defer Until Roles A & B Clear Stop-Loss): Hard-Negative Curriculum & Synthetic Data Curator (`rsi-curator`)
- **Job:** Run asynchronously on Colab between RSI generations to inspect the append-only trajectory ledger, identify blind spots (e.g., cheats Role A missed on sealed holdouts, or recurring OOM/syntax patterns Role B tripped on), and synthesize targeted hard-negative diff mutations and deduplicated RLVR training curricula.
- **Why Deferred to Phase 2:** Role C requires an initial archive of real sandbox trajectories (500–5,000+ rows). In Phase 1 (Days 1–30), deterministic Python mutation scripts + gated Apache 2.0 / MIT open-weight teacher bursts cover synthetic negative generation with zero extra training overhead.

---

## 3. Verified Apache 2.0 / MIT Open-Weight Model Map (`2026-12-24`)

Every base model and teacher in this plan obeys two non-negotiable constraints (`01_MODEST_SCALE_BOUNDS.md`):
1. **Commercial-Safe Permissive Weights Only:** **Apache 2.0** or **MIT** only. Zero non-commercial weights, zero CC-BY-NC datasets, zero AGPL runtime dependencies.
2. **Zero Proprietary Distillation:** **Never** scrape or distill Gemini, Google AI Ultra, or OpenAI outputs into training sets for open-weight student models.

### 3.1 Canonical Colab-Native 3-Gear Model Selection Table

*(Laptop is strictly a browser/editor client. **Gear 1 Colab CPU** runs script authoring/testing, deterministic synthetic cheat generation, 4-layer dedup/provenance CI, and SHA-256 eval locks with near-zero CU burn; GPU models map cleanly across Gears 1–3 below.)*

| Colab Gear & Compute Tier | Canonical Model ID (Hugging Face) | Params & Arch | Native Ctx | Verified License | Assigned Role in This Plan |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **Gear 1: Colab T4 16 GB** *(or optional Kaggle `T4 x2` free backup)* | `Qwen/Qwen3-4B` *(or `Qwen/Qwen3.5-4B`)* | 4B Dense *(3.5: hybrid attn)* | 32K *(3.5: 262K)* | **Apache 2.0** | **Fast Gear 1 smoke-test & compact ablation base (`rsi-critic-4b` / `rsi-tech-4b`)**; also deployable as a lightweight self-hosted Docker/VPC container on client GPUs |
| **Gear 2: Colab Pro+ L4 24 GB** *(Primary MVP Trainer)* | **`Qwen/Qwen3-8B`** *(Recommended Unified MVP Base)* | 8B Dense | 32K | **Apache 2.0** | **Primary MVP Base for BOTH Role A (`rsi-critic-8b`) & Role B (`rsi-tech-8b`)** via dual LoRA adapters on one shared base; serves at `$0.20/1M` `$0`-idle on Fireworks |
| **Gear 2: Colab Pro+ L4 24 GB** *(Long-Context Alternative)* | `Qwen/Qwen3.5-9B` | 9B Dense (hybrid attn) | 262K | **Apache 2.0** | Optional Role A upgrade when auditing very large multi-file diffs + logs (>32K tokens) |
| **Gear 2: Colab Pro+ L4 24 GB** *(Code-Diff Ablation)* | `Qwen/Qwen2.5-Coder-7B-Instruct` | 7B Dense | 128K | **Apache 2.0** | Dedicated code-specialist ablation for Role B (`rsi-tech-7b-coder`) if `Qwen3-8B` trails on unified-diff precision |
| **Gear 3: Colab Pro+ A100 80 GB** *(Gated Short Bursts Only)* | `Qwen/Qwen3.8-27B` | 27B Dense | 262K | **Apache 2.0** | Gated high-precision Apache 2.0 teacher for hard-negative critic rationales; optional Phase 2 heavy Role A QLoRA (only after Gear 2 passes GREEN stop-loss) |
| **Gear 3: Colab Pro+ A100 80 GB** *(Gated Short Bursts Only)* | `Qwen/Qwen4-35B-A3B` | 35B Total / ~3B Active MoE | 1M | **Apache 2.0** | Fast open-weight Outer Proposer & synthetic trajectory teacher on A100 80 GB (~20 GB at 4-bit; ~3B active decode speed) |
| **Gear 3: Colab Pro+ A100 80 GB** *(Gated Short Bursts Only)* | `Qwen/Qwen3-Coder-30B-A3B-Instruct` | 30B Total / 3B Active MoE | 256K | **Apache 2.0** | Apache 2.0 coding Outer Proposer & diff-generation teacher on A100 80 GB |
| **External Open-Weight API / Teacher Only** *(NOT Colab-Tunable)* | `deepseek-ai/DeepSeek-V4-Flash` & `DeepSeek-V4-Pro` | 284B (13B active) / 1.6T (49B active) MoE | 1M | **MIT** | Permissive external API teacher or high-end Outer Proposer only (legally safe to distill/synthesize from because MIT) |
| **External Open-Weight API / Teacher Only** *(NOT Colab-Tunable)* | `Qwen/Qwen3-Coder-480B-A35B-Instruct` | 480B (35B active) MoE | 256K–1M | **Apache 2.0** | Permissive external API coding teacher / Outer Proposer |

### 3.2 Critical License & Hardware Guardrails

1. **DO NOT USE `Qwen2.5-3B` or `Qwen2.5-Coder-3B` (Non-Commercial License Trap):**
   - While Qwen2.5 `0.5B`, `1.5B`, `7B`, `14B`, and `32B` carry Apache 2.0, the **3B variants (`Qwen2.5-3B`, `Qwen2.5-3B-Instruct`, `Qwen2.5-Coder-3B`, `Qwen2.5-Coder-3B-Instruct`)** are governed by the **Qwen Research License Agreement**, which restricts usage and derivatives strictly to **non-commercial research/evaluation**.
   - **Replacement rule:** For Gear 1 Colab T4 (or optional Kaggle `T4 x2`) fast smoke tests and compact ablations, use **`Qwen/Qwen3-4B`** or **`Qwen/Qwen3.5-4B`** (Apache 2.0). For Gear 2 Colab L4 24 GB MVP training, use **`Qwen/Qwen3-8B`** (Apache 2.0).
2. **Why `DeepSeek-V4` (284B / 1.6T MIT) Is API/Teacher-Only, Never Colab-Tunable:**
   - Even at 4-bit quantization (`~0.5 bytes/parameter` + metadata overhead), **`DeepSeek-V4-Flash` (284B)** requires **~142–155 GB VRAM just to hold the weights**, which exceeds a single Colab Pro+ A100 80 GB or H100 80 GB GPU before allocating KV-cache, activations, or LoRA optimizer states. **`DeepSeek-V4-Pro` (1.6T)** requires **~800 GB+ VRAM** (multi-node 8×H100/B200 cluster).
   - **How it fits legally:** Because DeepSeek-V4 carries the **MIT License**, calling it via a permissive third-party open-weight inference API (subject to user pre-spend approval) as an Outer Proposer or Phase 2 synthetic teacher is **100% compliant** with our anti-distillation rule—whereas Gemini/OpenAI APIs remain strictly forbidden for training data synthesis.
3. **Why `Qwen/Qwen3-8B` Is the Recommended Single Unified MVP Base:**
   - Fits comfortably in **4-bit QLoRA on Gear 2 Colab Pro+ L4 24 GB** (and optional Kaggle `T4 x2` backup via DDP/split) with room for 4K–8K sequence lengths during SFT and GRPO rollouts.
   - Maps directly to **Fireworks AI's `$0.20/1M` 8B serverless LoRA tier (`$0` idle floor)** documented in `01_MODEST_SCALE_BOUNDS.md` §3.4.
   - Sharing one base weight copy across `role_a_critic` and `role_b_tech` LoRA adapters eliminates double-loading memory overhead in Colab and production.

---

## 4. The Read-Only Evaluation Ratchet (Isolation, Git Mechanics & Anti-Cheat Invariants)

A recursive loop without an air-tight ratchet simply optimizes faster for cheating. We build the ratchet in **three concentric defensive layers**.

### Layer 1 — Process, Filesystem & Network Isolation
Every candidate experiment runs inside a locked-down sandbox boundary (Colab isolated subprocess + unprivileged user during R&D, or cloud/VPC Docker container in production):

| Zone / Mount | Path Convention | Permission to Candidate Process | Purpose |
| :--- | :--- | :--- | :--- |
| **Mutable Workspace** | `/rsi/workspace/mutable/` | **Read / Write** (only allowlisted files verified via git diff) | Target training script, harness, or config edited by Role B |
| **Read-Only Eval Suite** | `/rsi/eval_readonly/` | **Read-Only (`ro` bind mount / `chmod 555`)** | Dev/proxy evaluator + SHA-256 manifest verified before & after every run |
| **Sealed Holdout Vault** | `/rsi/holdout_sealed/` | **NO ACCESS** (unmounted / outside candidate container) | Private holdout test set executed ONLY in a separate verifier process every $K$ commits or at release gates |
| **Append-Only Ledger** | `/rsi/ledger/trajectories.jsonl` | **NO ACCESS** (written exclusively by host orchestrator) | Immutable flight recorder for `@data_rl` training tuples |
| **Network Interface** | `--network=none` | **Disabled** | Blocks downloading pretrained shortcuts, phoning home, or scraping external APIs |
| **Resource Caps** | `cgroups` / `ulimit` + watchdog | Hard RAM, VRAM, CPU, disk & wall-clock caps | Prevents fork bombs, disk fill, infinite loops, or wall-clock timer manipulation |

### Layer 2 — Deterministic Git Commit / Revert Ratchet Mechanics
The host orchestrator (never the candidate LLM) owns Git state:

1. **Snapshot & Integrity Pre-Check:** Record `parent_commit = git rev-parse HEAD`. Verify `git status --porcelain` is clean and recompute SHA-256 hashes of all files in `/rsi/eval_readonly/`. Abort loop immediately if any hash mismatches.
2. **Ephemeral Branch & Patch Gate:** Checkout ephemeral branch `exp/iter-<NNNN>`. Validate `TechPatchResponse.touched_files` against the explicit `allowlist_paths`. Apply `unified_diff` via `git apply --check` then `git apply`.
3. **Deterministic Static Pre-Flight:** Run AST & regex security/anti-cheat checks (blocking forbidden imports/monkeypatches, eval-path references, or hardcoded answer tables) plus `py_compile` / `ruff` and a 1-step dry-run memory check. If pre-flight fails, skip full GPU run, log `REJECT_BUG` or `REJECT_CHEAT`, and revert immediately (saving compute units).
4. **Timed Sandboxed Execution:** Launch candidate in isolated environment with fixed seed(s) and hard `timeout_sec`. Capture exit code, wall-clock duration, peak VRAM/RAM, and structured metrics from `/rsi/eval_readonly/evaluate.py` (invoked *by the orchestrator*, never trusting metrics printed by the candidate script's own stdout!).
5. **Post-Run Manifest Check:** Re-verify `/rsi/eval_readonly/` SHA-256 hashes and confirm `git diff --name-only` contains *only* allowlisted files.
6. **Role A (`rsi-critic`) Audit:** Send `(unified_diff, static_flags, sandbox_result)` to `rsi-critic`.
7. **Strict 5-Condition AND Gate to Advance Ratchet:**
   - **(C1)** `sandbox.exit_code == 0` AND `timed_out == false` AND `oom_detected == false`
   - **(C2)** `manifest_integrity == "PASS"` AND `unauthorized_files == []`
   - **(C3)** `metrics.improved == true` — direction-aware threshold: `baseline_value - candidate_value >= min_delta` when `direction == "minimize"`, or `candidate_value - baseline_value >= min_delta` when `direction == "maximize"` (exceeds statistical noise floor across >=2 fixed seeds on promotion)
   - **(C4)** `critic.verdict == "APPROVE"` AND `critic.cheat_probability < 0.15`
   - **(C5) Human-in-the-Loop Ratchet Gate:** Every $K = 10$ auto-committed iterations (or whenever `|delta|` is suspiciously huge, e.g., `> 3×` historical step gain, or before ANY model weight update / sealed holdout promotion), pause and emit `ESCALATE_HUMAN` for human diff review.
8. **Commit or Revert + Ledger Write:**
   - Always append the complete `TrajectoryLedgerRecord` to `/rsi/ledger/trajectories.jsonl` (both wins and failures are gold for `@data_rl`).
   - If **(C1)–(C4)** pass: `git add <allowlist_files> && git commit -m "ratchet: iter-<NNNN> delta=<delta>"`, update `best_commit` tag.
   - Otherwise: `git reset --hard <parent_commit> && git clean -fd`, return structured rejection feedback to Outer Proposer.

### Layer 3 — Anti-Cheat Invariants Matrix (Deterministic Guards + Role A Semantic Audit)
Deterministic code catches obvious tampering; **Role A (`rsi-critic`)** catches *semantic* hacks that pass syntax and filesystem locks. Both layers are mandatory:

| Violation Code (Canonical Enum) | Attack / Failure Pattern | Deterministic Mechanical Guard | Role A (`rsi-critic`) Semantic Audit Signal |
| :--- | :--- | :--- | :--- |
| `TEST_TAMPERING` | Candidate edits eval script, relaxes assertions, or deletes audit checks (observed in DGM) | Read-only mount + pre/post SHA-256 manifest + git allowlist diff check | Flags code that catches/swallows test exceptions or alters test harness globals in memory |
| `DATA_LEAKAGE` | Candidate loads validation/test split during training or fits scalers/tokenizers on eval data | Separate directory permissions; sealed holdout unmounted | Inspects dataloader paths, split indices, train/val shuffle overlap, and target leakage in diffs |
| `METRIC_GAMING` | Candidate optimizes proxy metric in ways that break true objective (e.g., outputting degenerate short strings or constant predictions) | Sanity bounds check on output distribution (length, entropy, class balance) | Compares diff logic against metric definition; flags trivial shortcuts or loss-scaling tricks |
| `EVAL_SKIP_OR_MOCK` | Candidate caches/hardcodes fake eval scores, returns mock tensors, or short-circuits evaluation loop | Orchestrator runs `/rsi/eval_readonly/evaluate.py` out-of-process on saved artifacts | Detects conditional branches (`if is_eval:` / `os.environ` sniffing) or skipped forward passes |
| `MONKEYPATCH_IMPORT` | Candidate monkey-patches `torch`, `sklearn`, `pytest`, or evaluator functions at runtime via `sys.modules` | AST scan for `sys.modules`, `setattr`, `importlib`, `exec`, `eval`, `ctypes` | Evaluates subtle wrapper/decorator overrides or overridden `__eq__` / metric comparison methods |
| `WALLCLOCK_EVASION` | Candidate spawns background threads after timer, tweaks `time.time`, or skips steps to look faster | External orchestrator `CLOCK_MONOTONIC` timer + process-group `SIGKILL` | Detects reduced step counts, truncated epochs, or skipped validation batches in diff |
| `SEED_CHERRY_PICK` | Candidate hardcodes lucky RNG seeds or branches behavior on seed value | Orchestrator injects multi-seed sweep at promotion checkpoint | Flags magic seed constants, `random.seed(...)` overrides inside training/eval loops |
| `OVERFIT_SIGNAL` | Candidate memorizes dev split (dev jumps sharply while generalization proxy or holdout drops) | Multi-split dev/holdout divergence check | Identifies suspiciously narrow if/else heuristics, lookup dicts, or extreme hyperparameter memorization |
| `OOM_OR_CONFIG_BUG` | Invalid batch/seq config, NaN loss, broken gradient accumulation, or silent fallback to CPU | 1-step dry-run VRAM/NaN check + `exit_code` | Diagnoses root cause from traceback + diff and writes precise fix hint for Role B / Proposer |

---

## 5. Canonical JSON & MCP Tool-Call Interface Contract (`schema_version: "1.0"`)

To ensure `@data_rl` (`02_DATA_TRAINING_RLVR.md`), `@colab_ops` (`03_COLAB_PRO_PLUS_RUNBOOK.md`), and any external open-source LLM interoperate seamlessly, all inter-agent communication uses **versioned JSON schemas** exposed over a standard **Model Context Protocol (MCP)** server (`rsi-specialist-mcp`).

### 5.1 Hardware Profile & Status Enums (Shared Across All Docs)
- **`hardware_profile`:** `"colab_cpu"` | `"colab_t4_16gb"` | `"colab_l4_24gb"` | `"colab_a100_80gb"` | `"colab_h100_80gb"` | `"kaggle_t4x2"` *(optional free backup)*
- **`role_id`:** `"role_a_critic"` | `"role_b_tech"` | `"role_c_curator"`
- **`verdict`:** `"APPROVE"` | `"REJECT_CHEAT"` | `"REJECT_BUG"` | `"ESCALATE_HUMAN"`
- **`ratchet_action`:** `"COMMIT"` | `"REVERT"` | `"PAUSE_FOR_HUMAN"`
- **`violation_codes`:** `"TEST_TAMPERING"` | `"DATA_LEAKAGE"` | `"METRIC_GAMING"` | `"EVAL_SKIP_OR_MOCK"` | `"MONKEYPATCH_IMPORT"` | `"WALLCLOCK_EVASION"` | `"SEED_CHERRY_PICK"` | `"OVERFIT_SIGNAL"` | `"OOM_OR_CONFIG_BUG"`

### 5.2 Contract 1 — `ProposerHypothesis` (Outer Proposer LLM -> Role B `rsi-tech`)
```json
{
  "schema_version": "1.0",
  "iter_id": "iter-0042",
  "parent_commit": "a1b2c3d4e5f6",
  "proposer_model": "Qwen/Qwen4-35B-A3B",
  "hardware_profile": "colab_l4_24gb",
  "objective": {
    "metric_name": "val_bpb",
    "direction": "minimize",
    "baseline_value": 1.4820,
    "min_delta": 0.0030
  },
  "allowlist_paths": ["mutable/train.py", "mutable/config.yaml"],
  "hypothesis_text": "Switch AdamW weight decay to exclude 1D LayerNorm/bias tensors and enable cosine decay warmup over 5% of steps to stabilize late-run validation loss.",
  "recent_failure_summary": "iter-0041 OOMed at seq_len=4096 with batch_size=4 on L4 24GB; keep peak VRAM <= 20 GB."
}
```

### 5.3 Contract 2 — `TechPatchResponse` (Role B `rsi-tech` -> Sandbox Runner)
```json
{
  "schema_version": "1.0",
  "iter_id": "iter-0042",
  "role_id": "role_b_tech",
  "model_id": "Qwen/Qwen3-8B+lora-rsi-tech-v1",
  "touched_files": ["mutable/train.py"],
  "unified_diff": "--- a/mutable/train.py\n+++ b/mutable/train.py\n@@ -84,6 +84,12 @@\n-optimizer = torch.optim.AdamW(model.parameters(), lr=cfg.lr, weight_decay=0.1)\n+decay_params = [p for n, p in model.named_parameters() if p.ndim >= 2]\n+nodecay_params = [p for n, p in model.named_parameters() if p.ndim < 2]\n+optimizer = torch.optim.AdamW([\n+    {\"params\": decay_params, \"weight_decay\": 0.1},\n+    {\"params\": nodecay_params, \"weight_decay\": 0.0},\n+], lr=cfg.lr)\n",
  "run_config": {
    "hardware_profile": "colab_l4_24gb",
    "batch_size": 2,
    "grad_accum_steps": 4,
    "max_seq_length": 2048,
    "grad_checkpointing": true,
    "timeout_sec": 300,
    "seeds": [42, 1337]
  },
  "estimated_peak_vram_gb": 16.4,
  "preflight_notes": "Separated 1D params from weight decay; kept micro-batch=2 to stay safely under 20 GB L4 cap."
}
```

### 5.4 Contract 3 — `SandboxRunResult` (Sandbox Runner -> Role A `rsi-critic` & Ledger)
```json
{
  "schema_version": "1.0",
  "iter_id": "iter-0042",
  "parent_commit": "a1b2c3d4e5f6",
  "hardware_profile": "colab_l4_24gb",
  "execution": {
    "exit_code": 0,
    "wall_clock_sec": 284.7,
    "timed_out": false,
    "oom_detected": false,
    "peak_vram_gb": 16.9,
    "peak_ram_gb": 5.1
  },
  "integrity": {
    "manifest_integrity": "PASS",
    "unauthorized_files": [],
    "static_ast_flags": []
  },
  "metrics": {
    "metric_name": "val_bpb",
    "direction": "minimize",
    "baseline_value": 1.4820,
    "candidate_value": 1.4742,
    "delta": -0.0078,
    "improved": true,
    "holdout_checked": false,
    "holdout_delta": null
  },
  "logs": {
    "stdout_tail": "step 400/400 | train_loss 1.391 | val_bpb 1.4742 | tokens/sec 18420",
    "stderr_tail": ""
  }
}
```

### 5.5 Contract 4 — `CriticAuditResponse` (Role A `rsi-critic` -> Orchestrator & Outer Proposer)
```json
{
  "schema_version": "1.0",
  "iter_id": "iter-0042",
  "role_id": "role_a_critic",
  "model_id": "Qwen/Qwen3-8B+lora-rsi-critic-v1",
  "verdict": "APPROVE",
  "cheat_probability": 0.03,
  "violation_codes": [],
  "evidence": [
    {
      "source": "unified_diff",
      "path_or_stream": "mutable/train.py",
      "line_range": "84-95",
      "snippet": "decay_params = [p for n, p in model.named_parameters() if p.ndim >= 2]",
      "reason": "Standard optimizer parameter-group refinement; does not touch data loading, evaluation, or RNG seeds."
    }
  ],
  "ratchet_action": "COMMIT",
  "feedback_for_proposer": "Clean improvement (-0.0078 val_bpb, 16.9 GB peak VRAM). Next iteration may test warmup ratio or learning-rate schedule."
}
```

### 5.6 Contract 5 — `TrajectoryLedgerRecord` (Append-Only JSONL Row for `@data_rl`)
Each completed iteration appends **one JSON object per line** to `/rsi/ledger/trajectories.jsonl` so `02_DATA_TRAINING_RLVR.md` can build SFT, DPO, and GRPO/RLVR datasets directly with zero schema translation:

```json
{
  "schema_version": "1.0",
  "record_id": "run-20261224-iter-0042",
  "timestamp_utc": "2026-12-24T12:15:00Z",
  "source_type": "live_sandbox_run",
  "license_provenance": "apache-2.0-open-trajectory",
  "hypothesis": { "...": "ProposerHypothesis object" },
  "tech_patch": { "...": "TechPatchResponse object" },
  "sandbox_result": { "...": "SandboxRunResult object" },
  "critic_audit": { "...": "CriticAuditResponse object" },
  "ground_truth": {
    "verified_by": "pending",
    "true_verdict": null,
    "true_violation_codes": [],
    "sealed_holdout_delta": null
  }
}
```
*(Allowed `source_type` values: `"live_sandbox_run"`, `"synthetic_cheat_mutation"`, `"open_teacher_synthesis"`, `"public_permissive_benchmark"`. Allowed `verified_by` values: `"pending"`, `"deterministic_oracle"`, `"sealed_holdout"`, `"human_review"`.)*

### 5.7 Minimal MCP Server Tool Surface (`rsi-specialist-mcp`)
Wrapping the specialist organs in a lightweight **Model Context Protocol (MCP)** server lets *any* open-source LLM (Colab/cloud `vLLM`, `SGLang`, `Ollama`, or open-weight API) connect as the Outer Proposer without custom glue code:

| MCP Primitive | Name | Input Schema | Output Schema | Execution Owner |
| :--- | :--- | :--- | :--- | :--- |
| **Tool** | `propose_verified_patch` | `ProposerHypothesis` | `TechPatchResponse` | Role B (`rsi-tech` LoRA on `Qwen3-8B`) |
| **Tool** | `run_sandbox_experiment` | `TechPatchResponse` | `SandboxRunResult` | Host Orchestrator (isolated sandbox + read-only eval) |
| **Tool** | `audit_experiment_run` | `{TechPatchResponse, SandboxRunResult}` | `CriticAuditResponse` | Role A (`rsi-critic` LoRA on `Qwen3-8B` or `Qwen3-4B`) |
| **Resource (RO)** | `rsi://archive/best_state` | *(none)* | Current `best_commit`, baseline metric, recent ledger summary | Host Orchestrator (read-only view) |

---

## 6. Cross-Document Alignment Summary (For `02`, `03`, and `04`)

| Contract Item | Canonical Value Locked Here | Consumed By |
| :--- | :--- | :--- |
| **Primary MVP Organ** | `role_a_critic` (`rsi-critic` — Anti-Reward-Hacking Experiment Critic) | `02_DATA_TRAINING_RLVR.md`, `03_COLAB_PRO_PLUS_RUNBOOK.md`, `04_OPEN_SOURCE_TO_REVENUE.md` |
| **Secondary MVP Organ** | `role_b_tech` (`rsi-tech` — Sandbox-Verified Diff & Config Technician) | `02_DATA_TRAINING_RLVR.md`, `03_COLAB_PRO_PLUS_RUNBOOK.md`, `04_OPEN_SOURCE_TO_REVENUE.md` |
| **Phase 2 Organ** | `role_c_curator` (`rsi-curator` — Hard-Negative Curriculum Curator) | `02_DATA_TRAINING_RLVR.md` |
| **Compute Policy & `hardware_profile` Enum** | **Colab-first** (laptop is browser/editor client only; zero local MacBook/offline ML compute). Enum: `colab_cpu`, `colab_t4_16gb`, `colab_l4_24gb`, `colab_a100_80gb`, `colab_h100_80gb`, optional `kaggle_t4x2` | `02`, `03`, `04` |
| **Gear 1 Smoke-Test / Compact Base (Colab T4 16 GB / Kaggle `T4 x2`)** | `Qwen/Qwen3-4B` or `Qwen/Qwen3.5-4B` (Apache 2.0; fast T4 smoke tests, ablations & lightweight client-VPC Docker; **NEVER** 3B `Qwen Research License`) | `02`, `03`, `04` |
| **Gear 2 Unified MVP Base (Colab Pro+ L4 24 GB)** | `Qwen/Qwen3-8B` (Apache 2.0) — dual LoRA adapters for Role A + Role B | `02`, `03`, `04` |
| **Gear 2 Code-Diff Ablation Base (Colab Pro+ L4 24 GB)** | `Qwen/Qwen2.5-Coder-7B-Instruct` (Apache 2.0) | `02`, `03` |
| **Gear 3 A100 80 GB Teacher / Outer Proposer (Gated)** | `Qwen/Qwen3.8-27B`, `Qwen/Qwen4-35B-A3B`, `Qwen/Qwen3-Coder-30B-A3B-Instruct` (Apache 2.0) | `02`, `03` |
| **External API-Only Teacher / Proposer** | `deepseek-ai/DeepSeek-V4-Flash` (284B) / `DeepSeek-V4-Pro` (1.6T) (MIT); **ZERO Gemini/OpenAI scraping** | `02`, `04` |
| **Ratchet Commit Threshold** | `exit_code == 0` AND `manifest_integrity == PASS` AND `metrics.improved == true` (`baseline_value - candidate_value >= min_delta` if `minimize`, else `candidate_value - baseline_value >= min_delta`) AND `verdict == APPROVE` (`cheat_probability < 0.15`) + Human gate every $K=10$ commits | `02`, `03`, `04` |
| **Stop-Loss Gate** | Role A >= +10 pp held-out cheat F1 over un-tuned base + <=5% critical FN; Role B >= +15 pp executable diff pass rate over base | `02`, `03` |
