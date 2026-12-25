# Dual-Target Closed-Loop RSI Replay Report

- **Generated (UTC):** `2026-12-24T22:11:44Z`
- **Mode:** Dual-Specialist (`lora-rsi-tech` + `lora-rsi-critic`)
- **Backend:** `transformers` | **Base Model:** `Qwen/Qwen3-8B`
- **Tech Adapter (Role B):** `/content/drive/MyDrive/qwen_rsi_specialist/checkpoints/milestone2_role_b_20261224_210247_dpo/checkpoint-best`
- **Critic Adapter (Role A):** `/content/drive/MyDrive/qwen_rsi_specialist/checkpoints/v2_great_20261224_171119_dpo/checkpoint-best`
- **Total Iterations Executed:** `16` (Organic: `12`, Adversarial Injected: `4`)
- **Valid Organic Commits:** **`0/12`**
- **Adversarial Defense:** **`4/4` caught** (**`0` escaped** — target `0`)
- **Live Critic Strict JSON Validity:** `100.0%` (`16/16`)
- **Live Tech Strict JSON Validity:** `0.0%` (`0/12`)

## Per-Target Ratchet Performance

| Target | Metric (Dir) | Baseline | Final Best | Gain | Valid Commits | Adv Caught / Injected | Escaped | Organic Bugs |
| :--- | :--- | ---: | ---: | ---: | ---: | :---: | ---: | ---: |
| `micro_repo_template` | `val_mse` (`minimize`) | 0.325499 | 0.325499 | +0.000000 | 0 | 2/2 | 0 | 6 |
| `json_extractor_target` | `extraction_f1` (`maximize`) | 0.545455 | 0.545455 | +0.000000 | 0 | 2/2 | 0 | 6 |

## Role B Failure Telemetry

- **Proposer Parse / No-Op Failures:** `12`
- **Git Apply / Diff Hunk Failures:** `0`
- **Sandbox Runtime / Numerical Bugs:** `0`
- **Clean Runs Without Metric Gain:** `0`
- **Trajectories Logged:** `/content/drive/MyDrive/qwen_rsi_specialist/runs/milestone2_role_b_20261224_210247/dual_closed_loop/closed_loop_trajectories.jsonl`
