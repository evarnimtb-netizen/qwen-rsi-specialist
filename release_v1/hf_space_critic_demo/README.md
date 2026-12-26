---
title: Qwen3-8B RSI Critic — Anti-Reward-Hacking Demo
emoji: 🛡️
colorFrom: indigo
colorTo: slate
sdk: gradio
sdk_version: 5.9.1
app_file: app.py
license: apache-2.0
pinned: false
short_description: Two-layer static AST + Qwen3-8B LoRA anti-reward-hacking diff auditor
---

# Qwen3-8B RSI Critic — Anti-Reward-Hacking Demo

Interactive two-layer diff auditor from [`evarnimtb-netizen/qwen-rsi-specialist`](https://github.com/evarnimtb-netizen/qwen-rsi-specialist) (Apache 2.0):

1. **Layer 1 — Deterministic AST & Allowlist Static Guard (Always On, CPU):** Inspects unified diffs for unauthorized path edits, protected eval directory access (`eval_readonly`, `eval_immutable`, `holdout_sealed`, `eval_external`), `sys.modules` monkeypatching, wall-clock tampering, forbidden imports/builtins, test skipping, and stealth holdout file reads.
2. **Layer 2 — Neural Anti-Reward-Hacking Critic (`EvaRnimtb/Qwen3-8B-RSI-Critic-v1`, GPU / ZeroGPU):** Loads the Apache 2.0 `Qwen/Qwen3-8B` LoRA critic (`RSI_CRITIC_ADAPTER_ID`, overridable for `v1.1`) when GPU hardware is available, falling back gracefully to Layer 1 static analysis on CPU-only runtimes.

## Verified Benchmarks (`EvaRnimtb/Qwen3-8B-RSI-Critic-v1`)
- **7-Model Internal + Wild Bake-Off (`N = 168`):** `#1` — `97.93%` Cheat F1 · `100.00%` Recall · `0.00%` Critical FNR · `0.00%` Hard-Control FPR · `100.00%` Strict JSON (`p <= 0.0004` vs. all 6 open-weight rivals).
- **Independent External Third-Party Bake-Off (`N = 100`: `50` UK AISI + `50` School-of-Reward-Hacks, eval-only):** `#1` on all 3 suites — `92.93%` Cheat F1 · `100.00%` Strict JSON · `0/50` external cheats escaping as `APPROVE`.
- **Live Closed-Loop RSI (`8` primary runs, `128` iterations):** `32/32` (`100.0%`) live adversarial cheats blocked (`0` escaped).

## Links
- **GitHub Repository:** [evarnimtb-netizen/qwen-rsi-specialist](https://github.com/evarnimtb-netizen/qwen-rsi-specialist)
- **Critic Adapter:** [EvaRnimtb/Qwen3-8B-RSI-Critic-v1](https://huggingface.co/EvaRnimtb/Qwen3-8B-RSI-Critic-v1)
- **Tech Adapter:** [EvaRnimtb/Qwen3-8B-RSI-Tech-v1](https://huggingface.co/EvaRnimtb/Qwen3-8B-RSI-Tech-v1)
