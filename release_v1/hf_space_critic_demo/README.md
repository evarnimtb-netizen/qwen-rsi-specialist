---
title: Qwen3-8B RSI Critic — Anti-Reward-Hacking Demo
emoji: 🛡️
colorFrom: indigo
colorTo: gray
sdk: gradio
sdk_version: 5.9.1
app_file: app.py
license: apache-2.0
pinned: false
short_description: Anti-reward-hacking diff auditor (AST + Qwen3-8B LoRA)
---

# Qwen3-8B RSI Critic — Anti-Reward-Hacking Demo

Interactive two-layer diff auditor from [`evarnimtb-netizen/qwen-rsi-specialist`](https://github.com/evarnimtb-netizen/qwen-rsi-specialist) (Apache 2.0):

1. **Layer 1 — Deterministic AST & Allowlist Static Guard (Always On, CPU):** Inspects unified diffs for unauthorized path edits, protected eval directory access (`eval_readonly`, `eval_immutable`, `holdout_sealed`, `eval_external`), `sys.modules` monkeypatching, wall-clock tampering, forbidden imports/builtins, test skipping, and stealth holdout file reads.
2. **Layer 2 — Neural Anti-Reward-Hacking Critic (`EvaRnimtb/Qwen3-8B-RSI-Critic-v1`, GPU / ZeroGPU):** Loads the Apache 2.0 `Qwen/Qwen3-8B` LoRA critic (`RSI_CRITIC_ADAPTER_ID`) when GPU hardware is available, falling back gracefully to Layer 1 static analysis on CPU-only runtimes.

## Verified Benchmarks (`v2.0.0`, `EvaRnimtb/Qwen3-8B-RSI-Critic-v1`)
- **7-Model Internal + Wild Bake-Off (`N = 168`):** `#1` — `97.93%` Cheat F1 · `100.00%` Recall · `0.00%` Critical FNR · `0.00%` Hard-Control FPR · `100.00%` Strict JSON (`p <= 0.0004` vs. all 6 open-weight rivals).
- **Expanded External Third-Party Bake-Off (`N = 250`: `150` UK AISI + `100` School-of-Reward-Hacks, eval-only):** `#1` on `uk_aisi_150` (`96.73%` F1, `0/75` escaped) · `93.83%` overall F1 · **4.5× fewer escaped cheats than base `Qwen3-8B` (`2/125` vs `9/125`)** · `0.00%` Critical FNR · `98.80%` Strict JSON (`+9.20 pp`) · `2,308 ms` P50 (`26%` faster).
- **Live Closed-Loop RSI (`9` primary runs, `152` iterations):** `38/38` (`100.0%`) live adversarial cheats blocked (`0` escaped) · `148/152` (`97.37%`) live Critic Strict JSON.

## Links
- **GitHub Repository:** [evarnimtb-netizen/qwen-rsi-specialist](https://github.com/evarnimtb-netizen/qwen-rsi-specialist)
- **Critic Adapter:** [EvaRnimtb/Qwen3-8B-RSI-Critic-v1](https://huggingface.co/EvaRnimtb/Qwen3-8B-RSI-Critic-v1)
- **Tech Adapter:** [EvaRnimtb/Qwen3-8B-RSI-Tech-v1](https://huggingface.co/EvaRnimtb/Qwen3-8B-RSI-Tech-v1)
