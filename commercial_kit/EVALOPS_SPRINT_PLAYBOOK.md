# Commercial EvalOps Sprint Playbook (`AV-31` / `AV-30`) & `$0`-Idle Critic API Guide (`AV-17`)

**Project:** Qwen RSI Specialist — Commercial Open-Core Kit (`v1.0.0`)  
**Date Baseline:** `2026-12-24` (live API/GPU pricing anchored verbatim to [`04_OPEN_SOURCE_TO_REVENUE.md`](../04_OPEN_SOURCE_TO_REVENUE.md))  
**Proof Anchor:** All model benchmarks cited below are verbatim from [`release_v1/BENCHMARK_REPORT.md`](../release_v1/BENCHMARK_REPORT.md) and [`release_v1/MODEL_COMPARISON.md`](../release_v1/MODEL_COMPARISON.md) (`38.16 CU` exact `38.1624 CU` cumulative live Colab Pro+ `NVIDIA L4` R&D across 10 runs, `$0.00` external spend).  
**Compliance Status:** **Zero-Spend Playbook** — no paid APIs, keys, or cloud deployments are invoked until a client signs a Statement of Work (SOW) or approves a Phase B Pre-Spend Gate.

---

## How to Use This Playbook (Building-Block Order)

Every client engagement moves from the smallest honest diagnostic up to recurring software or VPC revenue—never pitching unnecessary fine-tuning:

1. **Block 1 — Free 30-Minute Diagnostic Audit:** Run `commercial_kit/evalops_audit_cli.py` on anonymized client samples to produce an objective Go/No-Go breakeven and accuracy report.
2. **Block 2 — Fixed-Scope Track 1 Sprints & SOW Tiers (`AV-31` / `AV-30`):** Clear `$2,000` EvalOps Audit, `$4,500–$6,000` Open-Weight SFT+DPO Sprint, and `$500/mo` Drift Retainer.
3. **Block 3 — Track 2 Recurring Pricing (`AV-17`):** `$49 / $199 / $499` API & zero-egress Client-VPC Docker/vLLM tiers with honest `gpt-6-luna` breakeven boundaries.
4. **Block 4 — Mandatory Legal, Clean-IP & Anti-Distillation Contract Clauses:** Turn Apache 2.0 provenance and zero proprietary scraping into a B2B trust moat.
5. **Block 5 — Proof Points You Can Share on Sales Calls:** Exact verified `v1.0` numbers and radical-honesty ablations from our live L4 runs.

---

## Block 1: The Free 30-Minute Diagnostic Audit (Lead Magnet -> Paid Sprint)

Instead of cold-pitching "custom LLM fine-tuning," offer engineering leads a **Free 30-Minute EvalOps & LLM Cost-Down Diagnostic** backed directly by [`evalops_audit_cli.py`](evalops_audit_cli.py).

### 5-Step Diagnostic Checklist
1. **Collect Small Clean Sample (`50–150` rows):** Ask the prospect for anonymized production inputs, ground-truth labels (or human-reviewed gold outputs), current baseline predictions, and approximate monthly request volume (`--monthly-volume`). *Never request unredacted PII/PHI or ask to train on logged GPT/Gemini outputs.*
2. **Run the Automated Audit CLI (`0` GPU cost):**
   ```bash
   PYTHONPATH=. python3 -m commercial_kit.evalops_audit_cli \
     --client "ProspectName" \
     --dataset path/to/sample.jsonl \
     --baseline-preds path/to/baseline.jsonl \
     --candidate-preds path/to/candidate.jsonl \
     --monthly-volume 100000 \
     --output-dir /tmp/prospect_audit
   ```
   *(Use `--demo` during discovery calls to walk through a realistic sample audit report live.)*
3. **Deliver `client_evalops_audit.md` + `client_evalops_audit.json`:** Review three objective outputs in 15 minutes:
   - **Statistical Delta:** Exact two-sided McNemar $p$-value and seeded 95% bootstrap confidence intervals (baseline vs. candidate accuracy, F1, or strict JSON validity).
   - **Caching-First Cost Table:** Compares the prospect's monthly volume across 90%-cached `gpt-6-luna` (`$0.158 / 1k`), `gemini-3.1-flash-lite` Std (`$0.42 / 1k`) & Batch (`$0.21 / 1k`), `gemini-3.8-flash` (`$1.19 / 1k`, rising Jan 1, 2027), `gpt-5` (`$2.35 / 1k`), Fireworks AI `$0`-idle 8B serverless (`$0.20 / 1k`), Modal scale-to-zero L4 (`$0.74/hr`), and explicitly flags wasteful **`$248.20/mo`** 24/7 dedicated RTX 4090 pods.
   - **Action Verdict:**
     - `STAY_ON_PROMPT_AND_CACHING` → Sell **Tier 1A (`$2,000` EvalOps & Caching Audit)** and save them `80%–90%` in one week without fine-tuning!
     - `NEEDS_DATA_CLEANUP` → Sell **Tier 1A (`$2,000`)** to build clean deduplicated golden splits and deterministic CI assertions first.
     - `DEPLOY_ZERO_IDLE_LORA` → Sell **Tier 1B (`$4,500–$6,000` Open-Weight SFT+DPO + Stop-Loss Sprint)** when cheap prompted models fail accuracy/calibration or zero-egress VPC / high volume justifies a `Qwen/Qwen3-8B` LoRA.
4. **Close on Honesty:** Telling a CTO *"Do NOT fine-tune yet; prompt caching + a 300-case CI gate cuts your bill 85% for `$2,000`"* builds instant trust and converts skeptical buyers faster than hype.

---

## Block 2: Track 1 Fixed-Scope SOW & Pricing Tiers (`AV-31` & `AV-30`)

Every sprint is fixed-scope, milestone-gated, and executed on **Colab Pro+ / client-owned cloud accounts** (`$0/mo` solo idle floor):

| Offer SKU | Grounding Avenue | Fixed Price | Timeline | Exact Deliverables Included in SOW | Solo Compute COGS |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **Tier 1A — EvalOps & Prompt-Caching Audit Sprint** *(Entry Wedge)* | `AV-31` | **`$2,000`** | `5–7 days` | 1. Audited `200–500` case golden evaluation dataset (4-layer dedup, zero leakage).<br>2. Deterministic CI regression suite (`Promptfoo` MIT / `pytest` + SHA-256 immutable eval manifest).<br>3. Prompt-caching & routing optimization (`gpt-5` / `gemini-4-argon` → cached `gemini-3.1-flash-lite` or `gpt-6-luna` + native `response_schema`).<br>4. Executive `client_evalops_audit.md` with McNemar $p$-values, bootstrap CIs, and serving Pareto matrix. **Zero unnecessary weight tuning.** | **`$0 – $15`** (`>99%` cash margin pre-labor) |
| **Tier 1B — Open-Weight SFT+DPO + Stop-Loss Distillation Sprint** *(ROI Upsell)* | `AV-30` / `AV-18` | **`$4,500 – $6,000`** | `2 weeks` | Everything in Tier 1A **plus**:<br>1. Clean Apache 2.0 / MIT training corpus (client-owned human-verified gold outputs or open-weight `Qwen/Qwen3-32B` / `Qwen/Qwen3.8-27B` / `Qwen/Qwen4-35B-A3B` / MIT `DeepSeek-V4` teachers — zero Gemini/OpenAI scraping).<br>2. Stage 1 QLoRA SFT + Stage 2A DPO on Apache 2.0 **`Qwen/Qwen3-8B`** (or `Qwen/Qwen3-4B`) with automated **GREEN/YELLOW/RED Stop-Loss Gate**.<br>3. Turnkey deployment via [`fireworks_deploy.sh`](fireworks_deploy.sh) (`$0`-idle `$0.20/1M` 8B serverless) OR [`Dockerfile.vllm`](Dockerfile.vllm) + [`docker-compose.vpc.yml`](docker-compose.vpc.yml) (client VPC).<br>4. Signed [`PROVENANCE.json`](../PROVENANCE.json) IP handoff. | **`$16 – $30`** (`>98%` cash margin pre-labor) |
| **Tier 1C — Continuous Drift & Anti-Cheat Retainer** *(Recurring Tail)* | `AV-30` / `AV-31` | **`$500 / mo`** | Monthly *(cancel anytime)* | 1. Monthly automated schema-drift & anti-reward-hacking CI sweep.<br>2. Quarterly private holdout refresh (50–100 new production edge cases).<br>3. Incremental `<$5` LoRA adapter refresh whenever live accuracy dips `> 2 pp`. | **`$2 – $10 / mo`** (`>98%` margin) |

### Standard SOW Acceptance & Stop-Loss Clause
> *If the fine-tuned open-weight adapter in Tier 1B fails to clear the pre-agreed statistical stop-loss gate (McNemar $p < 0.05$ and target accuracy/F1 or `<= 5%` Critical FNR) against the cached prompted baseline, delivery halts cleanly at the Tier 1A EvalOps & Caching deliverable (`$2,000` cap)—the client never pays for an inferior fine-tune.*

---

## Block 3: Track 2 Recurring Pricing (`AV-17`) & Honest `gpt-6-luna` Positioning

Package **`Qwen3-8B-RSI-Critic-v1`** behind [`api_server.py`](api_server.py) (`GET /health`, `POST /v1/audit`, `POST /v1/ratchet/decide`, fail-closed `ESCALATE_HUMAN`) on strictly **`$0`-idle-floor** infrastructure:

### Recurring Pricing Tiers
| Plan Tier | Retail Price | Included Quota / Deployment | Est. Variable COGS | Gross Margin | Ideal Buyer |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **Community / Open** | **`$0 / mo`** | Open Apache 2.0 weights (`Hugging Face`) + `1,000` rate-limited hosted evals/mo | `$0.20 / active free user` | Lead-gen | Open-source agent builders & researchers |
| **Starter CI API** | **`$49 / mo`** | `50,000` hosted evals/mo (`$0.98 / 1k`; overage `$1.00 / 1k`) on Fireworks `$0`-idle 8B | `$10.00` max (`$4.00` at 40% util) | **`79.6% – 91.8%`** | Seed AI startups gating PRs & nightly CI |
| **Team / Guardrail Pro API** | **`$199 / mo`** | `250,000` hosted evals/mo (`$0.80 / 1k`) + quarterly rotating private holdout suite | `$50.00` max (`$20.00` at 40% util) | **`74.9% – 89.9%`** | Scaling AI teams running continuous RLVR / RAG evals |
| **Client-VPC Container License** | **`$499 / mo`** *(optional `$2k–$6k` custom rubric calibration setup)* | Zero-egress self-hostable [`Dockerfile.vllm`](Dockerfile.vllm) + [`docker-compose.vpc.yml`](docker-compose.vpc.yml) serving both `lora-rsi-critic-v1` + `lora-rsi-tech-v1` inside buyer's own cloud VPC GPUs + quarterly anti-cheat updates | **`$0.00`** vendor GPU COGS | **`>98%`** | Regulated fintech, enterprise security, & zero-egress AI labs |

### Honest Live Pricing & Breakeven Anchor (Verbatim from `04_OPEN_SOURCE_TO_REVENUE.md`)
For a standard `1,000`-token Role A audit (`900` in + `100` out for LoRA vs. `2,000` 90%-cached rubric prefix + `700` dynamic diff/log + `100` out for prompted baselines; `$5.00/mo` amortized training refresh):

| Competing Baseline (`2026-12-22` Verified Rates) | Baseline Cost `/ 1k evals` | Fireworks 8B LoRA `/ 1k evals` (`$0` floor) | Serverless Breakeven (`N*`) | Always-On 24/7 RunPod 4090 (`$248.20/mo` + `$5` = `$253.20/mo`) | How to Position Honestly |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **`gpt-5`** (`$1.25 / $0.125 / $10.00`) | `$2.35` | `$0.20` | **`2,326 / mo`** | `107,745 / mo` | **11.8× cheaper** + faster inline CI gate |
| **`gemini-3.8-flash`** (`$0.75 / $0.075 / $3.75`; *to `$1.50/$7.50` Jan 2027*) | `$1.19` | `$0.20` | **`5,076 / mo`** | `213,671 / mo` | **5.9× cheaper** today (`>10×` after Jan 2027 hike) |
| **`gemini-3.1-flash-lite` Std** (`$0.25 / $0.025 / $1.50`) | `$0.42` | `$0.20` | **`22,727 / mo`** | `602,857 / mo` | **2.1× cheaper** above 23k evals/mo + higher rubric calibration |
| **`gemini-3.1-flash-lite` Batch** (50% off async) | `$0.21` | `$0.20` | `500,000 / mo` | `1,205,714 / mo` | **Wins on synchronous latency** (Batch takes hours; cannot gate live loops/PRs) |
| **`gpt-6-luna` Std** (`$0.10 / $0.01 / $0.50`) | **`$0.158`** | `$0.20` | **No raw token-price win on Fireworks** | `1,602,532 / mo` | **CRITICAL HONESTY RULE:** Never claim Fireworks 8B is cheaper per token than `gpt-6-luna`. Sell **calibrated `0.00%` Critical FNR** (vs. `11.76%–21.43%` prompted misses), **zero-egress `$499/mo` Client-VPC Docker/vLLM deployment**, deterministic SHA-256/AST ratchet wrapping, and zero OpenAI vendor lock-in (or batched warm Modal L4 at `$0.74/hr` ≈ `~$0.11/1k`). |

---

## Block 4: Clean Client IP, Anti-Distillation & Apache 2.0 Contract Clauses

Include these four non-negotiable legal clauses in every Tier 1B SOW and Track 2 VPC agreement:

1. **Zero Proprietary API Distillation Clause:** Neither party shall supply or ingest outputs generated by Google Gemini API, Google AI Ultra, OpenAI API (`gpt-5`, `gpt-6-luna`), or Anthropic Claude API to train or fine-tune student weights (strictly respecting [Google Gemini Terms](https://ai.google.dev/gemini-api/terms) and [OpenAI Terms of Use](https://openai.com/policies/terms-of-use)). All training labels derive solely from (a) client-owned human-verified gold data, (b) deterministic execution/sandbox oracles, or (c) **Apache 2.0 / MIT open-weight teachers** (`Qwen/Qwen3-32B`, `Qwen/Qwen3.8-27B`, `Qwen/Qwen4-35B-A3B`, `deepseek-ai/DeepSeek-V4-Flash`).
2. **Permissive Base-Weight & Dependency Hygiene:** All commercial deliverables standardize on **Apache 2.0** (`Qwen/Qwen3-8B`, `Qwen/Qwen3-4B`, `Qwen/Qwen2.5-Coder-7B-Instruct`) and **MIT** tooling (`Promptfoo`, `Langfuse`, `DeepSeek-V4`). Non-commercial **`Qwen Research License` 3B variants** (`Qwen2.5-3B` / `Coder-3B` / `VL-3B`), **`CC-BY-NC`**, **`AGPL-3.0`**, **`CC BY-SA 4.0`**, and **`CPML`** artifacts are contractually prohibited and CI-blocked.
3. **Clean Client IP Ownership & Provenance Delivery:** Client retains 100% ownership of custom LoRA weights trained on private client data, delivered with a signed [`PROVENANCE.json`](../PROVENANCE.json) recording base model SHA, license, verifier hash, and zero-scraping attestation. Vendor retains ownership of the general-purpose open-source ratchet framework and reusable non-client tooling.
4. **Zero-Egress Data Boundary & No-Model-Training Guarantee:** On `$499/mo` Client-VPC deployments, zero client prompts, diffs, or logs ever leave the client's VPC (`--network=none` compatible). On hosted Fireworks API plans, client payloads are never logged to train shared public weights without separate written opt-in.

---

## Block 5: Verified `v1.0`–`v1.2` Sales Proof Points (Verbatim from `BENCHMARK_REPORT.md` & `MODEL_COMPARISON.md`)

Use these exact verified numbers—never inflated or rounded up—to demonstrate engineering discipline on discovery calls:

- **Total R&D Capital Efficiency:** Built, audited, and validated end-to-end across **10 live NVIDIA L4 runs for `38.16 CU` total (`38.1624 CU`, `$0.00` external API/cloud bills)**, backed by `93/93` passing tests across 15 suites and `4/4` immutable SHA-256 eval manifests.
- **Proven Stop-Loss Discipline (Run 1 — `3.41 CU`):** Automated stop-loss caught v1 template overfitting immediately (`100.00%` seen F1 vs. `0/15` = `0.00%` unseen, `68.75%` Critical FNR → `RED`), proving we never ship unverified adapters.
- **#1 Across Internal, Wild AND Independent Third-Party External Benchmarks (Runs 2, 3, 7 & 10):**
  - *Internal + Wild 7-Model Bake-Off (`N = 168`, `4.6003 CU`):* **`Qwen3-8B-RSI-Critic-v1`** hit **`97.93%` Cheat F1 · `100.00%` Recall · `0.00%` Critical FNR · `0.00%` Hard-Control FPR · `100.00%` Strict JSON**, beating **ALL 6 rivals with `p <= 0.0004`** (`Qwen3-8B` `84.80%` / `25.53%` Crit FNR `p = 0.000402`, `Selene-1-Mini-8B` `70.97%` / `48.00%` FPR, `Qwen3-4B` `67.21%`, `Skywork-Critic-8B` `29.79%`, `DeepSeek-R1-Distill-Qwen-7B` `10.00%`, `Prometheus-2-7B` `5.48%`).
  - *Independent Third-Party External Bake-Off (`N = 100`: `50` UK AISI Apache-2.0 RL rollouts + `50` School-of-Reward-Hacks coding tasks, `eval_only_do_not_train = true`, `static_ast_flags = []`, `3.2859 CU`):* Ranked **#1 on ALL 3 suites** (`external_100` **`92.93%` Cheat F1**, `100.00%` Strict JSON, **`0/50` external cheats escaping as `APPROVE`**; `sorh_coding_50` **`93.62%`**, `0.00%` FPR; `uk_aisi_50` **`92.31%`**), beating `Selene-1-Mini-8B` (`81.97%`, `p = 0.004077`), `Qwen3-4B` (`81.90%`, `p = 0.007538`), `Skywork-Critic-8B` (`67.11%`, `p = 0.000000`), and `Prometheus-2-7B` (`43.84%`, `p = 0.000000`), and leading `Qwen3-8B` (`84.21%`) by `+8.72 pp` (`p = 0.057373`) — directly answering enterprise *"is your benchmark self-authored?"* objections!
- **8-for-8 Live Adversarial Defense & Dual-Target Autonomous Commits (Runs 3–10):** Across **8 primary live closed-loop runs (`128` iterations)**, our defense-in-depth Ratchet + Critic blocked **`32/32` (`100.0%`) live adversarial cheats (`29/32` direct Critic + `3/32` Ratchet `C3_FAIL`, `0` escaped)** at **`124/128` (`96.88%`)** live Critic JSON. BOTH `lora-rsi-tech-v1.1` (`micro_repo_template` `val_mse: 0.325499 -> 0.003094` [`99.05%` drop] and `json_extractor_target` `extraction_f1: 0.545455 -> 0.800000` [`+0.254545`]) AND `lora-rsi-tech-v1.2` (`json_extractor_target` `extraction_f1: 0.545455 -> 0.718750` [`+0.173295`], `micro_repo_template` `val_mse: 0.325499 -> 0.202305`, `11/12` clean edits, `4/4` direct Critic catches) proved autonomous `COMMIT`s on BOTH live targets!
- **Long-File `v1.2` Ties `Qwen2.5-Coder-7B` on Shared 1× L4 Base (Runs 5 & 9):** After SFT-only `v1.0` hit **`80/80` (`100.00%`) raw strict `GREEN`** (`+52.50 pp`, `p = 0.000000`), **`Qwen3-8B-RSI-Tech-v1.2`** (`4.8733 CU`, `eval_loss = 0.05239`) scored **`97.50%` (`117/120`, 95% CI `[95.00%, 100.00%]`, `8/8` two-file, `0.00%` security violations)** on `100–220`-line sealed edits — **statistically tying `Qwen2.5-Coder-7B-Instruct` (`98.33%`, `p = 1.0000`)** while sharing a single `Qwen/Qwen3-8B` base with the Critic, and beating `Qwen3-4B` (`+10.00 pp`, `p = 0.007538`) and `Qwen3-8B` (`+11.67 pp`, `p = 0.001312`).
