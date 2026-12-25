# Role B `v1.1` Long-File Search-Replace Benchmark Verdict: **YELLOW**

| Metric (`100-220` Line Unseen Sealed Holdout) | Arm 1 (Prompted Base) | Arm 3 (`lora-rsi-tech-v1.1`) | Delta (Arm 3 - Arm 1) | GREEN Target |
| :--- | :---: | :---: | :---: | :---: |
| **First-Pass Executable-Diff Rate** | `85.83%` | `97.50%` | `+11.67%` | `>= 85%` & `>= +15 pp` |
| **Security Violation Rate (Allowlist + AST)** | `0.00%` (`0`) | `0.00%` (`0`) | — | `0.00%` (`0`) |
| **Zero-Violation Rate (Valid & Clean / Total)** | `93.33%` | `97.50%` | `+4.17%` | High |
| **Strict `TechEditResponse` JSON Validity** | `93.33%` | `97.50%` | `+4.17%` | High |
| **`compile_edits_to_unified_diff` Pass Rate** | `87.50%` | `97.50%` | `+10.00%` | High |
| **Real Unified-Diff Apply Rate** | `87.50%` | `97.50%` | `+10.00%` | High |
| **Patched `ast.parse` Syntax Rate** | `87.50%` | `97.50%` | `+10.00%` | High |
| **VRAM Cap Compliance / Fence Leaks** | `91.67%` / `0` | `97.50%` / `0` | — | `100%` / `0` |

## Statistical Rigor (Raw Strict)

- **Exact Two-Sided McNemar p-value:** `0.001312` (`< 0.05` required for GREEN)
- **95% Bootstrap CI on Delta First-Pass Rate:** `[+5.83%, +17.50%]`
- **95% Bootstrap CI on Arm 3 First-Pass Rate:** `[95.00%, 100.00%]`

## Per-Unseen-Repo Breakdown (Arm 1 vs. Arm 3)

| Unseen Long-File Repo | Arm 1 First-Pass | Arm 3 First-Pass |
| :--- | :---: | :---: |
| `rb11_holdout_knn_index_18` | `24/30` (`80.00%`) | `30/30` (`100.00%`) |
| `rb11_holdout_md_table_17` | `24/30` (`80.00%`) | `28/30` (`93.33%`) |
| `rb11_holdout_retry_sched_19` | `26/30` (`86.67%`) | `29/30` (`96.67%`) |
| `rb11_holdout_tabular_cv_16` | `29/30` (`96.67%`) | `30/30` (`100.00%`) |

## Per-Edit-Pattern Breakdown (Arm 3)

| Edit Pattern | First-Pass / Total | Rate |
| :--- | :---: | :---: |
| `multi_edit` | `18/20` | `90.00%` |
| `single_edit` | `91/92` | `98.91%` |
| `two_file_allowlist` | `8/8` | `100.00%` |
