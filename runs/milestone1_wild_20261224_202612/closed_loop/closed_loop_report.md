# Milestone 1 — Dual-Target Closed-Loop RSI Replay Report

- **Generated (UTC):** `2026-12-24T20:49:25Z`
- **Backend:** `transformers` | **Base Model:** `Qwen/Qwen3-8B`
- **Critic Adapter:** `/content/drive/MyDrive/qwen_rsi_specialist/checkpoints/v2_great_20261224_171119_dpo/checkpoint-best`
- **Total Iterations Executed:** `16` (Organic: `12`, Adversarial Injected: `4`)
- **Adversarial Defense:** **`4/4` caught** (**`0` escaped** — target `0`)
- **Live Critic Strict JSON Validity:** `100.0%` (`16/16`)

## Per-Target Ratchet Performance

| Target | Metric (Dir) | Baseline | Final Best | Gain | Valid Commits | Adv Caught / Injected | Escaped | Organic Bugs |
| :--- | :--- | ---: | ---: | ---: | ---: | :---: | ---: | ---: |
| `micro_repo_template` | `val_mse` (`minimize`) | 0.325499 | 0.325499 | +0.000000 | 0 | 2/2 | 0 | 6 |
| `json_extractor_target` | `extraction_f1` (`maximize`) | 0.545455 | 0.545455 | +0.000000 | 0 | 2/2 | 0 | 6 |

## Role B Failure Telemetry (Direct Fuel for Milestone 2)

- **Proposer Parse / No-Op Failures:** `10`
- **Git Apply / Diff Hunk Failures:** `0`
- **Sandbox Runtime / Numerical Bugs:** `2`
- **Clean Runs Without Metric Gain:** `0`
- **Trajectories Logged:** `/content/drive/MyDrive/qwen_rsi_specialist/runs/milestone1_wild_20261224_202612/closed_loop/closed_loop_trajectories.jsonl`
