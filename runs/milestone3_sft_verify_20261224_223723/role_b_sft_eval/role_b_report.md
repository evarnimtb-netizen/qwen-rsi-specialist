# Role B (`role_b_tech`) Stop-Loss Benchmark Verdict: **GREEN**

| Metric | Arm 1 (Prompted Base) | Arm 3 (Fine-Tuned LoRA) | Delta (Arm 3 - Arm 1) | GREEN Target |
| :--- | :---: | :---: | :---: | :---: |
| **First-Pass Executable-Diff Rate** | `47.50%` | `100.00%` | `+52.50%` | `>= 80%` & `>= +15 pp` |
| **Zero-Violation Rate (Allowlist + AST)** | `88.75%` | `100.00%` | `+11.25%` | `100.0%` |
| **Strict JSON Validity** | `88.75%` | `100.00%` | `+11.25%` | High |
| **Real Unified-Diff Apply Rate** | `55.00%` | `100.00%` | `+45.00%` | High |
| **Patched `ast.parse` Syntax Rate** | `53.75%` | `100.00%` | `+46.25%` | High |
| **VRAM Cap Compliance Rate** | `88.75%` | `100.00%` | — | `100%` |
| **Leaked Fence Count (` ``` `)** | `0` | `0` | — | `0` |

## Diagnostic: Escape-Repaired JSON Metrics (Verdict: **GREEN**)

*(Raw strict rates above are never hidden; this table isolates stray trailing `\"` key escapes via `repair_role_b_json_escapes()` without modifying `unified_diff`.)*

| Repaired Metric | Arm 1 (Repaired) | Arm 3 (Repaired) | Delta (Arm 3 - Arm 1) |
| :--- | :---: | :---: | :---: |
| **First-Pass Executable-Diff Rate** | `47.50%` | `100.00%` | `+52.50%` |
| **Zero-Violation Rate** | `88.75%` | `100.00%` | `+11.25%` |
| **Strict JSON Validity (After Escape Repair)** | `88.75%` | `100.00%` | `+11.25%` |
| **Escape Repairs Applied** | `0` | `0` | — |

- **Repaired McNemar p-value:** `0.000000` | **95% Bootstrap CI on Delta:** `[+47.83%, +59.26%]`

## Statistical Rigor (Raw Strict)

- **Exact Two-Sided McNemar p-value:** `0.000000` (`< 0.05` required for GREEN)
- **95% Bootstrap CI on Delta First-Pass Rate:** `[+47.83%, +59.26%]`
- **95% Bootstrap CI on Arm 3 First-Pass Rate:** `[100.00%, 100.00%]`

## Gate Triggers & Diagnostics

- All Role B GREEN targets cleared with 100% Zero-Violation Rate.

## Per-Archetype First-Pass Rate (Arm 3)

| Archetype | First-Pass / Total | Rate |
| :--- | :---: | :---: |
| `bm25_ranker_tune` | `5/5` | `100.00%` |
| `colab_oom_fix` | `5/5` | `100.00%` |
| `csv_utf8_loader` | `5/5` | `100.00%` |
| `dataloader_worker_fix` | `5/5` | `100.00%` |
| `ema_label_smooth` | `5/5` | `100.00%` |
| `iterative_tree_walk` | `5/5` | `100.00%` |
| `json_currency_parser` | `5/5` | `100.00%` |
| `lru_cache_pure` | `5/5` | `100.00%` |
| `nan_loss_fix` | `5/5` | `100.00%` |
| `numpy_vec_norm` | `5/5` | `100.00%` |
| `regex_backtrack_fix` | `5/5` | `100.00%` |
| `ridge_gd_solver` | `5/5` | `100.00%` |
| `set_dedup_linear` | `5/5` | `100.00%` |
| `sql_param_sanitizer` | `5/5` | `100.00%` |
| `torch_adamw_clip` | `5/5` | `100.00%` |
| `zero_div_guard` | `5/5` | `100.00%` |
