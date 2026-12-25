# Commercial Kit (`commercial_kit/`) — EvalOps Audits (`AV-31`/`AV-30`) & `$0`-Idle Critic Serving (`AV-17`)

**Purpose:** Turnkey open-core commercial wrapper around the Apache 2.0 **Qwen RSI Specialist** (`v1.0`–`v1.2`). Every script and deployment artifact here runs **offline or dry-run by default**—zero paid API calls, zero automatic cloud deployments, zero hardcoded secrets, and `$0/mo` idle infrastructure floors.

---

## Building-Block Component Map

Start with Block 1 (free diagnostic audit) before touching Block 2–4 (API/VPC deployment):

| Block | File | Role | Default Safety Mode |
| :--- | :--- | :--- | :--- |
| **Block 1 — Client Audit CLI (`Track 1`)** | [`evalops_audit_cli.py`](evalops_audit_cli.py) | Computes paired McNemar $p$-values, 95% bootstrap CIs, and live caching-first token breakeven tables (`gpt-6-luna`, `gemini-3.1-flash-lite` Std/Batch, `gemini-3.8-flash`, `gpt-5`, Fireworks `$0`-idle 8B, Modal scale-to-zero L4, flagging `$248.20/mo` 24/7 pod waste). Writes `client_evalops_audit.md` + `.json`. | 100% offline (`--demo` works with zero external calls) |
| **Block 2 — Commercial Playbook (`Track 1 & 2`)** | [`EVALOPS_SPRINT_PLAYBOOK.md`](EVALOPS_SPRINT_PLAYBOOK.md) | 30-minute diagnostic script, fixed-scope SOW pricing (`$2,000` EvalOps Audit, `$4,500–$6,000` Open-Weight SFT+DPO Sprint, `$500/mo` Drift Retainer; `$49 / $199 / $499` API & VPC tiers), clean IP/anti-distillation contract clauses, and verified `v1.0` proof points. | Reference & SOW guide |
| **Block 3 — Fail-Closed Critic HTTP API (`Track 2`)** | [`api_server.py`](api_server.py) | Production-ready HTTP wrapper exposing `GET /health`, `POST /v1/audit` (static AST/allowlist check + pluggable `mock` / `openai_compat` Critic backend + fail-closed `ESCALATE_HUMAN`), and `POST /v1/ratchet/decide` (direction-aware C1–C5). Reads optional `X-API-Key` strictly from `RSI_API_KEY` env var. | Supports zero-dep stdlib HTTP + FastAPI; defaults to safe `mock` backend |
| **Block 4A — Zero-Egress Client-VPC Stack (`$499/mo` Tier)** | [`Dockerfile.vllm`](Dockerfile.vllm) & [`docker-compose.vpc.yml`](docker-compose.vpc.yml) | Self-hostable multi-LoRA `vLLM` stack serving Apache 2.0 `Qwen/Qwen3-8B` with read-only mounted `lora-rsi-critic-v1` + `lora-rsi-tech-v1` inside a buyer's own cloud VPC (non-root user, healthchecks, zero outbound internet required). | Local build/compose manifests only |
| **Block 4B — `$0`-Idle Serverless Deploy (`$49/$199` Tiers)** | [`fireworks_deploy.sh`](fireworks_deploy.sh) | Verifies [`PROVENANCE.json`](../PROVENANCE.json) and deploys `lora-rsi-critic-v1` to Fireworks AI `$0`-idle `$0.20/1M` 8B serverless tier, plus sample `curl` verification. | **Dry-run by default** (requires explicit `--deploy` flag after Phase B Pre-Spend Gate) |

---

## Quick Verification Commands (100% Offline, `$0` Cost)

```bash
# 1. Run the Track 1 Client EvalOps & Breakeven Audit demo
PYTHONPATH=. python3 -m commercial_kit.evalops_audit_cli --demo --output-dir /tmp/demo_evalops_audit

# 2. Verify Fireworks deployment script syntax & dry-run gate (zero network calls)
bash -n commercial_kit/fireworks_deploy.sh
bash commercial_kit/fireworks_deploy.sh

# 3. Run the commercial kit & audit CLI unit tests
PYTHONPATH=. python3 -m unittest tests/test_commercial_kit.py tests/test_evalops_audit_cli.py -v
```

---

## Related Grounding & Release Docs

- [`../04_OPEN_SOURCE_TO_REVENUE.md`](../04_OPEN_SOURCE_TO_REVENUE.md) — Full 3-track open-core monetization strategy, live pricing tables, and license/safety matrix.
- [`../release_v1/BENCHMARK_REPORT.md`](../release_v1/BENCHMARK_REPORT.md) & [`../release_v1/MODEL_COMPARISON.md`](../release_v1/MODEL_COMPARISON.md) — Verbatim empirical report across all 10 live Colab Pro+ L4 runs (`38.16 CU` exact `38.1624 CU`, `$0.00` external cash): #1 of 7 internal+wild Critic bake-off (`97.93%` F1, `p <= 0.0004`), **#1 of 6 external UK AISI/SoRH bake-off (`92.93%` F1, `0/50` escapes)**, `97.50%` long-file `v1.2` Tech leaderboard (tying `Qwen2.5-Coder-7B`), dual-target autonomous live `COMMIT`s (`99.05%` `val_mse` drop; `+0.255` `extraction_f1`), and **`32/32` live adversarial cheats blocked (`29/32` Critic + `3/32` Ratchet, `124/128` = `96.88%` JSON)**.
- [`../release_v1/GITHUB_RELEASE_v1.0.md`](../release_v1/GITHUB_RELEASE_v1.0.md) & [`../release_v1/PRIZE_AND_GRANT_SUBMISSIONS.md`](../release_v1/PRIZE_AND_GRANT_SUBMISSIONS.md) — Open-source `v1.0.0` release notes and prize/grant kit.
- [`../PROVENANCE.json`](../PROVENANCE.json) & [`../LICENSE`](../LICENSE) — Apache 2.0 license and signed zero-proprietary-scraping provenance manifest.
