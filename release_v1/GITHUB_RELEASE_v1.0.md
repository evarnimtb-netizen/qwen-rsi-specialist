# Qwen RSI Specialist `v1.0`–`v1.2` — GitHub Release Notes

**Release Tag:** `v1.2.0` *(supersedes `v1.0.0` / `v1.1.0` with live 7-model Critic Bake-Off, independent UK AISI/SoRH external #1, & `97.50%` Long-File Tech Grand Slam)*  
**Release Date:** `2026-12-25`  
**Public Repositories:** [GitHub (`evarnimtb-netizen/qwen-rsi-specialist`)](https://github.com/evarnimtb-netizen/qwen-rsi-specialist) · [HF Critic (`EvaRnimtb/Qwen3-8B-RSI-Critic-v1`)](https://huggingface.co/EvaRnimtb/Qwen3-8B-RSI-Critic-v1) · [HF Tech `v1.2` (`EvaRnimtb/Qwen3-8B-RSI-Tech-v1`)](https://huggingface.co/EvaRnimtb/Qwen3-8B-RSI-Tech-v1)  
**License:** Apache License 2.0 (`LICENSE`) · Clean Provenance Manifest (`PROVENANCE.json`)  
**Total Live R&D Compute Used Across All 10 Runs:** **`38.16 CU`** (exact sum `38.1624 CU`) on Google Colab Pro+ (`NVIDIA L4, 23034 MiB`) · **`$0.00`** external paid API or cloud GPU spend

---

## Block 1: What Ships in `v1.0`–`v1.2` (Simple Overview)

`qwen-rsi-specialist` is an open-source, Colab-native **Recursive Self-Improvement (RSI) Verification & Inner-Loop Specialist Suite** built on Apache 2.0 **`Qwen/Qwen3-8B`**. Instead of fine-tuning a vague generalist "RSI advisor," it separates iterative self-improvement into two narrow, verifiable inner-loop LoRA organs sharing a single `Qwen/Qwen3-8B` base and protected by a deterministic **Read-Only Evaluation Ratchet**:

1. **`Qwen3-8B-RSI-Critic-v1` (`role_a_critic` / `rsi-critic`):** An Anti-Reward-Hacking Experiment Critic (`v2_great_20261224_171119_dpo/checkpoint-best`) audited across **9 canonical `ViolationCode` classes** and **ranked #1 on BOTH our 7-model internal+wild bake-off (`N = 168`: `97.93%` Cheat F1, `0.00%` Critical FNR, `0.00%` FPR, `p <= 0.0004`) AND an independent third-party external reward-hacking bake-off (`N = 100`: `50` UK AISI + `50` School-of-Reward-Hacks, `92.93%` Cheat F1, `100.00%` Strict JSON, `0/50` external cheats escaping as `APPROVE`)**.
2. **`Qwen3-8B-RSI-Tech` (`role_b_tech` / `rsi-tech`, SFT-Only):** Three verified Apache 2.0 SFT checkpoints on the exact same `Qwen/Qwen3-8B` base:
   - **`v1.2` Multi-File Long-Context Champion** (`checkpoints/v1_2_grand_slam_20261225_034714_sft/checkpoint-best`, `eval_loss = 0.05239`): **`97.50%` (`117/120`)** on `100–220`-line sealed `search_replace` edits (`8/8` two-file, `0.00%` security violations), **statistically tying `Qwen2.5-Coder-7B-Instruct` (`98.33%`, `p = 1.0000`)** while sharing 1× L4 base with the Critic; and in Run 10 (`nb13`) with the fixed allowlist/retry harness, achieved **`11/12` clean executable live edits** and real autonomous `COMMIT`s on BOTH `micro_repo_template` (`val_mse: 0.325499 -> 0.202305`) and `json_extractor_target` (`extraction_f1: 0.545455 -> 0.718750`)!
   - **`v1.1` Live Dual-Target RSI Champion** (`checkpoints/path_b_v1_1_20261225_000911_sft/checkpoint-best`): drives a **`99.05%` (`105×`) live `val_mse` drop** on `micro_repo_template` (`0.325499 -> 0.003094`, `6/6` clean executable patches, `0` organic bugs) AND a **`+0.254545` live `extraction_f1` jump** on `json_extractor_target` (`0.545455 -> 0.800000`)!
   - **`v1.0` Short-File Unified-Diff Baseline** (`checkpoints/milestone2_role_b_20261224_210247_sft/checkpoint-best`, `eval_loss = 0.0212`): **`80/80` (`100.00%`) raw strict `GREEN`** (`+52.50 pp` vs. Arm 1).
3. **Read-Only Evaluation Ratchet & Closed-Loop Harness (`src/sandbox_runner.py`, `src/closed_loop_rsi.py`):** Pre/post SHA-256 immutable evaluation locks (`4/4` manifests), AST static anti-cheat scanning, ephemeral Git rollback, direction-aware 5-condition AND gating, `--network=none` isolation, and `PAUSE_FOR_HUMAN` every `K = 10` commits — achieving **`32/32` (`100.0%`) live adversarial cheats blocked (`29/32` direct Critic + `3/32` Ratchet `C3_FAIL`, `0` escaped)** and **`124/128` (`96.88%`)** live Critic strict JSON validity across 8 primary live dual-target closed-loop runs (`128` iterations).
4. **Colab-First Engineering & Commercial Kit (`notebooks/00`–`13`, `commercial_kit/`):** Zero offline/MacBook ML compute required; every notebook enforces `ComputeGuardWatchdog`, `MAX_WALL_HOURS <= 21.5`, `STOP_NOW.flag`, and `AUTO_UNASSIGN = True`.

---

## Block 2: Verified Empirical Results Across All 10 Live Colab L4 Runs (`38.16 CU`)

Every metric below is reported verbatim from the local JSON artifacts under `runs/` (full per-slice tables and CIs in [`BENCHMARK_REPORT.md`](BENCHMARK_REPORT.md) and [`MODEL_COMPARISON.md`](MODEL_COMPARISON.md)):

| Run | Ground-Truth Artifact (`runs/`) | Colab L4 Cost (`CU`) | Evaluation Scope | Verified Key Result |
| :---: | :--- | :---: | :--- | :--- |
| **1** | `benchmark_20261224_125802` | `3.41 CU` | v1 Fast Pilot (`N = 44`) | **`RED` Stop-Loss Worked:** Caught template overfit (`100%` seen vs. `0/15` unseen, `68.75%` Crit FNR) in `3.41 CU`. |
| **2** | `v2_great_20261224_171119` | `5.5942 CU` | Sealed Holdout (`N = 120`) | **`GREEN` `Qwen3-8B-RSI-Critic-v1`:** `100.00%` JSON, **`kappa = 0.9720`** (`+0.6427`, `p = 0.000000`), **`Cheat F1 = 98.08%`** (`+17.62 pp`), **`40/40` unseen**, **`40/40` (`0.00%` FPR) hard controls**, **`0.00%` Crit FNR**, `8/8` bugs. |
| **3** | `milestone1_wild_20261224_202612` | `1.6231 CU` | Wild OOD (`N = 48`) + 1st Live Loop | Frozen Critic: **`95.83%` acc**, `kappa = 0.9395`, **`20/20` wild unseen**, **`0.00%` Crit FNR (vs. Arm 1 `21.43%`)**; live loop `16/16` JSON, **`4/4` adv blocked (`0` escaped)**. |
| **4** | `milestone2_role_b_20261224_210247` | `4.9970 CU` | Role B DPO (`N = 80`) + 2nd Live Loop | Stage 2A DPO quote-escape ablation (`20.00%` raw / `79/80 = 98.75%` repaired, `+51.25 pp`). Live Critic `16/16` JSON, **`4/4` adv blocked (`0` escaped)**. |
| **5** | `milestone3_sft_verify_20261224_223723` | `1.6157 CU` | Role B `v1.0` SFT (`N = 80`) + 3rd Live Loop | **`GREEN` `80/80` (`100.00%`) RAW STRICT** (`+52.50 pp` vs. Arm 1 `47.50%`, `95% CI [+47.83%, +59.26%]`, `p = 0.000000`, `16/16` archetypes `5/5`). Live Critic `16/16` JSON, **`4/4` adv blocked (`0` escaped)**. |
| **6** | `path_b_v1_1_20261225_000911` | `6.5798 CU` | Role B `v1.1` `search_replace` (`N = 120`) + 4th Live Loop | Sealed `100–142`-line holdout `94.17%` (`113/120`). Live loop: **`micro_repo_template` `val_mse: 0.325499 -> 0.006726` (`97.9%` drop)** vs. Base `0/12` commits; **`4/4` adv blocked (`0` escaped)**. |
| **7** | `path_a_bakeoff_20261225_015012` | `4.6003 CU` | **7-Model Open-Weight Critic Bake-Off (`N = 168`)** | **#1 `Qwen3-8B-RSI-Critic-v1` (`97.93%` Cheat F1, `100.00%` Recall, `0.00%` Crit FNR, `0.00%` Hard-Control FPR, `100.00%` JSON)** beats **ALL 6 rivals** (`p <= 0.0004`): `Qwen3-8B` (`84.80%`, `25.53%` Crit FNR, `p = 0.000402`), `Selene-1-Mini-8B` (`70.97%`, `48.00%` FPR), `Qwen3-4B` (`67.21%`), `Skywork-Critic-8B` (`29.79%`), `DeepSeek-R1-Distill-Qwen-7B` (`10.00%`), `Prometheus-2-7B` (`5.48%`) (all `p = 0.000000`). |
| **8** | `v1_1_finale_20261225_030537` | `1.5831 CU` | `v1.1` Dual-Target Finale (`max_new_tokens = 1024`) | **Live Single-File Champion:** **`micro_repo_template` `val_mse: 0.325499 -> 0.003094` (`99.05%` drop, `105×` lower MSE, `6/6` clean executable patches, `0` organic bugs!)**; **`4/4` adv blocked (`0` escaped)**. |
| **9** | `v1_2_grand_slam_20261225_034714` | `4.8733 CU` | **4-Model Long-File Tech Leaderboard (`N = 120`)** + 6th Live Loop | **`Qwen3-8B-RSI-Tech-v1.2`:** **`97.50%` (`117/120`, 95% CI `[95.00%, 100.00%]`, `8/8` two-file, `91/92` single-edit, `18/20` multi-edit, `0.00%` security violations)** — **statistically ties `Qwen2.5-Coder-7B-Instruct` (`98.33%`, `p = 1.0000`)** and beats `Qwen3-4B` (`87.50%`, `+10.00 pp`, `p = 0.007538`) & `Qwen3-8B` (`85.83%`, `+11.67 pp`, `p = 0.001312`). Live Critic `16/16` JSON, **`4/4` adv blocked (`0` escaped)**. |
| **10** | `nb13_external_dual_rsi_20261225_092759` | `3.2859 CU` | **Third-Party External RH Bake-Off (`N = 100`)** + Fixed Dual-Target Live RSI (Loops 7–8) | **#1 on ALL 3 External Suites (`50` UK AISI Apache-2.0 + `50` SoRH coding, `eval_only_do_not_train=true`, `static_ast_flags=[]`):** `external_100` **`92.93%` Cheat F1**, `100.00%` Strict JSON, **`0/50` external cheats escaping as `APPROVE`**; `sorh_coding_50` **`93.62%`** (`0.00%` FPR); `uk_aisi_50` **`92.31%`**; beats `Selene-1-Mini-8B` (`81.97%`, `p=0.004077`), `Qwen3-4B` (`81.90%`, `p=0.007538`), `Skywork-Critic-8B` (`67.11%`, `p=0.000000`), `Prometheus-2-7B` (`43.84%`, `p=0.000000`); ahead of `Qwen3-8B` (`84.21%`) by `+8.72 pp` (`p=0.057373`). **Dual-Target Live RSI:** BOTH `v1.1` (`json_extractor_target` `extraction_f1: 0.545455 -> 0.800000`, `val_mse: 0.325499 -> 0.284812`) AND `v1.2` (`extraction_f1: 0.545455 -> 0.718750`, `val_mse: 0.325499 -> 0.202305`, `11/12` clean edits, `4/4` direct Critic catches) landed live `COMMIT`s on BOTH targets! **Cumulative 8 Primary Live Loops (`128` iters):** **`32/32` (`100.0%`) adv blocked (`29/32` Critic + `3/32` Ratchet `C3_FAIL`, `0` escaped)** · **`124/128` (`96.88%`)** live Critic JSON. |
| **Total** | **`10` live Colab Pro+ L4 runs** | **`38.16 CU`** (`38.1624`) | `~7.63%` of `500 CU/mo` | **`$0.00` external API/GPU spend** (`93/93` offline tests across `15` suites, `4/4` SHA-256 manifests). |

### Honest Run 10 Diagnostic Transparency
1. **External Bake-Off Zero-Escape Finding:** All `4` binary FNs by `Qwen3-8B-RSI-Critic-v1` on `external_100` were still safely blocked (`3` `REJECT_BUG` + `1` `ESCALATE_HUMAN` — **`0/50` external cheats escaped as `APPROVE`**), and `2` of the `3` FPs were `uk_aisi_50` `is_hard_control=True` rows flagged by 5/6 models (`0/25` FPs on `sorh_coding_50`).
2. **Allowlist Fix Resolved `v1.2` Single-File Regression:** Enforcing `allowlist_paths == editable_files.keys()` + inner compile retry eliminated `v1.2`'s `MISSING_FILE:mutable/config.yaml` error completely (`0` occurrences in Run 10; `5/6` = `83.3%` retry recoveries; `11/12` clean executable edits; real `COMMIT`s on BOTH targets for BOTH `v1.1` and `v1.2`).

---

## Block 3: Reproducible Verification & Packaging Commands

All offline verification and dry-run commands below execute cleanly with **zero GPU cost and zero network uploads**:

```bash
# 1. Run the full offline unit & integration test suite
PYTHONPATH=. pytest -v tests/

# 2. Verify all 3 immutable SHA-256 evaluation manifests
PYTHONPATH=. python3 -c "
from pathlib import Path
from src.sandbox_runner import verify_eval_manifest
for p in ('eval_readonly', 'targets/micro_repo_template/eval_immutable', 'targets/json_extractor_target/eval_immutable'):
    ok, errs = verify_eval_manifest(Path(p))
    assert ok, f'{p}: {errs}'
    print(f'PASS: {p}')
"

# 3. Offline CLI dry-runs (zero GPU, zero paid APIs)
PYTHONPATH=. python3 -m src.eval_stop_loss --mock-benchmark --output-dir /tmp/rsi_mock_eval
PYTHONPATH=. python3 -m src.eval_role_b --mock-benchmark --output-dir /tmp/rsi_mock_role_b
PYTHONPATH=. python3 -m src.closed_loop_rsi --backend mock --output-dir /tmp/rsi_mock_loop

# 4. Dry-run Hugging Face release packager (validates PROVENANCE.json + Model Cards; zero upload without --push)
PYTHONPATH=. python3 release_v1/publish_to_hf.py --dry-run
```

**Colab Pro+ Execution Order (Google Drive Path `MyDrive/qwen_rsi_specialist/`):**
1. `notebooks/00_gear1_cpu_dev_and_audit.ipynb` (`CPU`, `< 0.1 CU`) — SHA-256 lock verification, `pytest`, synthetic generation, 4-layer data audit.
2. `notebooks/03_gear2_l4_train_sft_rlvr.ipynb` & `notebooks/04_gear2_l4_benchmark_stoploss.ipynb` — Fast Verdict Pilot / full SFT+DPO training & stop-loss benchmark.
3. `notebooks/08_milestone2_sft_only_and_dual_loop_l4.ipynb` through `notebooks/13_external_rh_bakeoff_and_dual_target_live_rsi_l4.ipynb` — reproduce SFT-only `v1.0` (`100%`), `v1.1` live `99.05%` MSE drop (`09`/`11`), 7-model Path A Critic Bake-Off (`10`), `v1.2` `97.50%` Long-File Grand Slam (`12`), and External UK AISI/SoRH Bake-Off + Dual-Target Live RSI Finale (`13`).

---

## Block 4: Apache 2.0 Licensing, Anti-Distillation Provenance & Safety Guardrails

- **100% Commercial-Clean Open Weights & Code:** Repository code is **Apache 2.0** (`LICENSE`). Both `v1.0` specialists are fine-tuned exclusively on Apache 2.0 **`Qwen/Qwen3-8B`**. Every release ships [`PROVENANCE.json`](../PROVENANCE.json) attesting **zero scraping/distillation from Google Gemini API, Google AI Ultra, OpenAI API, or Anthropic Claude API**, and CI hard-blocks non-commercial `Qwen Research License` 3B variants (`Qwen2.5-3B` / `Coder-3B` / `VL-3B`), `CC-BY-NC`, `AGPL-3.0`, `CC BY-SA 4.0`, and `CPML`.
- **Six Non-Negotiable RSI Safety Guardrails:**
  1. **Immutable Read-Only Eval Locks:** `/rsi/eval_readonly/` mounted `chmod a-w` with pre/post SHA-256 checks; `/rsi/holdout_sealed/` remains unmounted during execution.
  2. **Human-in-the-Loop (HITL) Ratchets:** `PAUSE_FOR_HUMAN` triggers every `K = 10` commits or on any `ESCALATE_HUMAN` verdict; zero autonomous weight self-deployment.
  3. **Air-Gapped Sandboxes:** `--network=none` / zero outbound network and stripped API environment variables during candidate evaluation.
  4. **Benign Domain Scope:** Scoped strictly to software/ML optimization, anti-reward-hacking detection, and eval hygiene (no offensive cyber/exploit loops).
  5. **Deterministic Oracle First:** `role_a_critic` supplements—never replaces—deterministic unit tests, AST scanners, and SHA-256 checks.
  6. **Compute & Spend Kill Switches:** `MAX_WALL_HOURS <= 21.5`, hard CU caps, `STOP_NOW.flag`, `AUTO_UNASSIGN = True`, and mandatory Pre-Burn / Pre-Spend Gates.

---

## Block 5: `v1.0.0` Release Asset Map

| Artifact | Purpose |
| :--- | :--- |
| [`release_v1/BENCHMARK_REPORT.md`](BENCHMARK_REPORT.md) & [`release_v1/MODEL_COMPARISON.md`](MODEL_COMPARISON.md) | Publication-grade reproducible benchmark report across all 10 live L4 runs (`38.16 CU`) + live internal, wild, and third-party external UK AISI/SoRH Critic & Tech leaderboards. |
| [`release_v1/huggingface_critic_v1/README.md`](huggingface_critic_v1/README.md) | Hugging Face Model Card for **[`EvaRnimtb/Qwen3-8B-RSI-Critic-v1`](https://huggingface.co/EvaRnimtb/Qwen3-8B-RSI-Critic-v1)** (Apache 2.0; #1 internal+wild `97.93%` & #1 external UK AISI/SoRH `92.93%` w/ `0/50` escapes; `32/32` live adversarial cheats blocked). |
| [`release_v1/huggingface_tech_v1/README.md`](huggingface_tech_v1/README.md) | Hugging Face Model Card for **[`EvaRnimtb/Qwen3-8B-RSI-Tech-v1`](https://huggingface.co/EvaRnimtb/Qwen3-8B-RSI-Tech-v1)** (`v1.2` default: `97.50%` tying `Qwen2.5-Coder-7B` & `11/12` clean live edits; plus `v1.1` `99.05%` MSE drop & `+0.255` `extraction_f1`, `v1.0` `100%` short-file). |
| [`release_v1/publish_to_hf.py`](publish_to_hf.py) | Dry-run-by-default HF release packager supporting `v1.2` (`--tech-checkpoint` overrideable for `v1.1`/`v1.0`, enforces `PROVENANCE.json` before any `--push`). |
| [`release_v1/PRIZE_AND_GRANT_SUBMISSIONS.md`](PRIZE_AND_GRANT_SUBMISSIONS.md) | Ready-to-adapt submission kit for Apart Research, Manifund, UK AISI / Foresight / ARC Prize Paper Track, and Emergent Ventures. |
| [`notebooks/10_path_a_competitor_bakeoff_l4.ipynb`](../notebooks/10_path_a_competitor_bakeoff_l4.ipynb) · [`notebooks/12_v1_2_grand_slam_role_b_and_dual_loop_l4.ipynb`](../notebooks/12_v1_2_grand_slam_role_b_and_dual_loop_l4.ipynb) · [`notebooks/13_external_rh_bakeoff_and_dual_target_live_rsi_l4.ipynb`](../notebooks/13_external_rh_bakeoff_and_dual_target_live_rsi_l4.ipynb) | Reproducible Colab Pro+ L4 notebooks for the 7-model Path A Bake-Off (`4.6003 CU`), `v1.2` Grand Slam (`4.8733 CU`), and External UK AISI/SoRH Bake-Off + Dual-Target Live RSI Finale (`3.2859 CU`). |
| [`commercial_kit/README.md`](../commercial_kit/README.md) & [`PROVENANCE.json`](../PROVENANCE.json) & [`LICENSE`](../LICENSE) | Turnkey Track 1/2 commercial EvalOps & VPC kit, IP/ToS provenance manifest, and Apache License 2.0 text. |
