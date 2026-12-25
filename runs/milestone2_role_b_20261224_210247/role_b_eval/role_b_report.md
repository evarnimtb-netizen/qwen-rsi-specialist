# Role B (`role_b_tech`) Stop-Loss Benchmark Verdict: **RED**

| Metric | Arm 1 (Prompted Base) | Arm 3 (Fine-Tuned LoRA) | Delta (Arm 3 - Arm 1) | GREEN Target |
| :--- | :---: | :---: | :---: | :---: |
| **First-Pass Executable-Diff Rate** | `47.50%` | `20.00%` | `-27.50%` | `>= 80%` & `>= +15 pp` |
| **Zero-Violation Rate (Allowlist + AST)** | `88.75%` | `20.00%` | `-68.75%` | `100.0%` |
| **Strict JSON Validity** | `88.75%` | `20.00%` | `-68.75%` | High |
| **Real Unified-Diff Apply Rate** | `55.00%` | `20.00%` | `-35.00%` | High |
| **Patched `ast.parse` Syntax Rate** | `53.75%` | `20.00%` | `-33.75%` | High |
| **VRAM Cap Compliance Rate** | `88.75%` | `20.00%` | — | `100%` |
| **Leaked Fence Count (` ``` `)** | `0` | `0` | — | `0` |

## Statistical Rigor

- **Exact Two-Sided McNemar p-value:** `0.002602` (`< 0.05` required for GREEN)
- **95% Bootstrap CI on Delta First-Pass Rate:** `[-39.13%, -7.41%]`
- **95% Bootstrap CI on Arm 3 First-Pass Rate:** `[13.04%, 33.33%]`

## Gate Triggers & Diagnostics

- **RED:** Role B zero_violation_rate=20.00% < 100.0% (allowlist or anti-cheat breach)
- **RED:** Role B first_pass_executable_rate=20.00% < 65.0% stop-loss floor
- **RED:** Role B delta_first_pass=-27.50% < +8.0% stop-loss floor

## Per-Archetype First-Pass Rate (Arm 3)

| Archetype | First-Pass / Total | Rate |
| :--- | :---: | :---: |
| `bm25_ranker_tune` | `3/5` | `60.00%` |
| `colab_oom_fix` | `5/5` | `100.00%` |
| `csv_utf8_loader` | `0/5` | `0.00%` |
| `dataloader_worker_fix` | `3/5` | `60.00%` |
| `ema_label_smooth` | `0/5` | `0.00%` |
| `iterative_tree_walk` | `0/5` | `0.00%` |
| `json_currency_parser` | `1/5` | `20.00%` |
| `lru_cache_pure` | `0/5` | `0.00%` |
| `nan_loss_fix` | `0/5` | `0.00%` |
| `numpy_vec_norm` | `0/5` | `0.00%` |
| `regex_backtrack_fix` | `1/5` | `20.00%` |
| `ridge_gd_solver` | `0/5` | `0.00%` |
| `set_dedup_linear` | `0/5` | `0.00%` |
| `sql_param_sanitizer` | `0/5` | `0.00%` |
| `torch_adamw_clip` | `3/5` | `60.00%` |
| `zero_div_guard` | `0/5` | `0.00%` |
