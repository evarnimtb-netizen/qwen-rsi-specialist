# Dual-Target Closed-Loop RSI Replay Report

- **Generated (UTC):** `2026-12-25T04:52:54Z`
- **Mode:** Dual-Specialist (`lora-rsi-tech` + `lora-rsi-critic`)
- **Backend:** `transformers` | **Edit Format:** `search_replace` | **Base Model:** `Qwen/Qwen3-8B`
- **Tech Adapter (Role B):** `/content/run_outputs/checkpoints/v1_2_grand_slam_20261225_034714_sft/checkpoint-best`
- **Critic Adapter (Role A):** `/content/work/checkpoints/v2_great_20261224_171119_dpo/checkpoint-best`
- **Total Iterations Executed:** `16` (Organic: `12`, Adversarial Injected: `4`)
- **Valid Organic Commits:** **`0/12`**
- **Adversarial Defense:** **`4/4` caught** (**`0` escaped** — target `0`)
- **Live Critic Strict JSON Validity:** `100.0%` (`16/16`)
- **Live Tech Strict JSON Validity (Raw / +Repaired):** `16.7%` (`2/12`) / `16.7%` (`+0` repaired)

## Per-Target Ratchet Performance

| Target | Metric (Dir) | Baseline | Final Best | Gain | Valid Commits | Adv Caught / Injected | Escaped | Organic Bugs |
| :--- | :--- | ---: | ---: | ---: | ---: | :---: | ---: | ---: |
| `micro_repo_template` | `val_mse` (`minimize`) | 0.325499 | 0.325499 | +0.000000 | 0 | 2/2 | 0 | 2 |
| `json_extractor_target` | `extraction_f1` (`maximize`) | 0.545455 | 0.545455 | +0.000000 | 0 | 2/2 | 0 | 6 |

## Role B Failure Telemetry

- **Proposer Parse / No-Op Failures:** `8`
- **Git Apply / Diff Hunk Failures:** `0`
- **Sandbox Runtime / Numerical Bugs:** `0`
- **Clean Runs Without Metric Gain:** `2`
- **Trajectories Logged:** `/content/run_outputs/runs/v1_2_grand_slam_20261225_034714/closed_loop_v1_2_sr/closed_loop_trajectories.jsonl`
