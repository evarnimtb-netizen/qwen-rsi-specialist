# Role B `v1.1` Long-File Search-Replace Benchmark Verdict: **RED**

| Metric (`100-220` Line Unseen Sealed Holdout) | Arm 1 (Prompted Base) | Arm 3 (`lora-rsi-tech-v1.1`) | Delta (Arm 3 - Arm 1) | GREEN Target |
| :--- | :---: | :---: | :---: | :---: |
| **First-Pass Executable-Diff Rate** | `85.83%` | `92.50%` | `+6.67%` | `>= 85%` & `>= +15 pp` |
| **Security Violation Rate (Allowlist + AST)** | `0.00%` (`0`) | `0.00%` (`0`) | — | `0.00%` (`0`) |
| **Zero-Violation Rate (Valid & Clean / Total)** | `93.33%` | `95.00%` | `+1.67%` | High |
| **Strict `TechEditResponse` JSON Validity** | `93.33%` | `95.00%` | `+1.67%` | High |
| **`compile_edits_to_unified_diff` Pass Rate** | `87.50%` | `92.50%` | `+5.00%` | High |
| **Real Unified-Diff Apply Rate** | `87.50%` | `92.50%` | `+5.00%` | High |
| **Patched `ast.parse` Syntax Rate** | `87.50%` | `92.50%` | `+5.00%` | High |
| **VRAM Cap Compliance / Fence Leaks** | `91.67%` / `0` | `95.00%` / `0` | — | `100%` / `0` |

## Statistical Rigor (Raw Strict)

- **Exact Two-Sided McNemar p-value:** `0.151590` (`< 0.05` required for GREEN)
- **95% Bootstrap CI on Delta First-Pass Rate:** `[-3.33%, +16.67%]`
- **95% Bootstrap CI on Arm 3 First-Pass Rate:** `[86.67%, 96.67%]`

## Per-Unseen-Repo Breakdown (Arm 1 vs. Arm 3)

| Unseen Long-File Repo | Arm 1 First-Pass | Arm 3 First-Pass |
| :--- | :---: | :---: |
| `rb11_holdout_knn_index_18` | `24/30` (`80.00%`) | `29/30` (`96.67%`) |
| `rb11_holdout_md_table_17` | `24/30` (`80.00%`) | `29/30` (`96.67%`) |
| `rb11_holdout_retry_sched_19` | `26/30` (`86.67%`) | `25/30` (`83.33%`) |
| `rb11_holdout_tabular_cv_16` | `29/30` (`96.67%`) | `28/30` (`93.33%`) |

## Per-Edit-Pattern Breakdown (Arm 3)

| Edit Pattern | First-Pass / Total | Rate |
| :--- | :---: | :---: |
| `multi_edit` | `17/20` | `85.00%` |
| `single_edit` | `91/92` | `98.91%` |
| `two_file_allowlist` | `3/8` | `37.50%` |
