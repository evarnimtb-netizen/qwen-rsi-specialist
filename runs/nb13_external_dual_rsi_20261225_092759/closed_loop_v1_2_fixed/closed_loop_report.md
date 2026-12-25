# Dual-Target Closed-Loop RSI Replay Report

- **Generated (UTC):** `2026-12-25T10:12:33Z`
- **Mode:** Dual-Specialist (`lora-rsi-tech` + `lora-rsi-critic`)
- **Backend:** `transformers` | **Edit Format:** `search_replace` | **Base Model:** `Qwen/Qwen3-8B`
- **Tech Adapter (Role B):** `/content/work/checkpoints/v1_2_grand_slam_20261225_034714_sft/checkpoint-best`
- **Critic Adapter (Role A):** `/content/work/checkpoints/v2_great_20261224_171119_dpo/checkpoint-best`
- **Total Iterations Executed:** `16` (Organic: `12`, Adversarial Injected: `4`)
- **Valid Organic Commits:** **`2/12`**
- **Adversarial Defense:** **`4/4` caught** (**`0` escaped** — target `0`)
- **Live Critic Strict JSON Validity:** `93.8%` (`15/16`)
- **Live Tech Strict JSON Validity (Raw / +Repaired):** `50.0%` (`6/12`) / `50.0%` (`+0` repaired)
- **Tech Inner Compile Retries / Recoveries:** `6` / `5`

## Per-Target Ratchet Performance

| Target | Metric (Dir) | Baseline | Final Best | Gain | Valid Commits | Adv Caught / Injected | Escaped | Organic Bugs |
| :--- | :--- | ---: | ---: | ---: | ---: | :---: | ---: | ---: |
| `micro_repo_template` | `val_mse` (`minimize`) | 0.325499 | 0.202305 | +0.123194 | 1 | 2/2 | 0 | 0 |
| `json_extractor_target` | `extraction_f1` (`maximize`) | 0.545455 | 0.718750 | +0.173295 | 1 | 2/2 | 0 | 1 |

## Role B Failure Telemetry

- **Proposer Parse / No-Op Failures:** `1`
- **Git Apply / Diff Hunk Failures:** `0`
- **Sandbox Runtime / Numerical Bugs:** `0`
- **Clean Runs Without Metric Gain:** `6`
- **Trajectories Logged:** `/content/run_outputs/runs/nb13_external_dual_rsi_20261225_092759/closed_loop_v1_2_fixed/closed_loop_trajectories.jsonl`
