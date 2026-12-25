# Path A Open-Weight Competitor Bake-Off Report (Eval-Only)

**Generated UTC:** `2026-12-25T04:47:00Z`  
**Strict Isolation Policy:** `eval_only_do_not_train = true` (zero competitor outputs enter training corpora; zero images).

## 2. Role B `v1.1` Long-File Code-Diff Bake-Off (`N = 120` Unseen 100–220 Line Holdout)

| Model | License | First-Pass Exec | Zero-Violation | Strict JSON | Compile Pass | Diff Apply | `ast.parse` | McNemar `p` vs. Ours | Delta CI95 (Ours - Model) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Qwen3-8B-RSI-Tech-v1.1 (Ours, SFT LoRA)** | `Apache-2.0` | **`97.50%`** | `97.50%` | `97.50%` | `97.50%` | `97.50%` | `97.50%` | Ref | Ref |
| **Qwen2.5-Coder-7B-Instruct (search_replace)** | `Apache-2.0` | **`98.33%`** | `98.33%` | `98.33%` | `98.33%` | `98.33%` | `98.33%` | `1.000000` | `[-2.50%, +0.00%]` |
| **Qwen/Qwen3-4B (search_replace Prompt)** | `Apache-2.0` | **`87.50%`** | `87.50%` | `87.50%` | `87.50%` | `87.50%` | `87.50%` | `0.007538` | `[+3.33%, +19.17%]` |
| **Qwen/Qwen3-8B (search_replace Prompt)** | `Apache-2.0` | **`85.83%`** | `93.33%` | `93.33%` | `87.50%` | `87.50%` | `87.50%` | `0.001312` | `[+5.00%, +17.10%]` |
