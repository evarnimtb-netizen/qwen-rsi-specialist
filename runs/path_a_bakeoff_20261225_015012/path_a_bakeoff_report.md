# Path A Open-Weight Competitor Bake-Off Report (Eval-Only)

**Generated UTC:** `2026-12-25T02:52:11Z`  
**Strict Isolation Policy:** `eval_only_do_not_train = true` (zero competitor outputs enter training corpora; zero images).

## 1. Role A Critic Open-Weight Bake-Off (Fair Native Rubrics + Strict JSON)

### Suite: `sealed_120` (`N = 120`)

| Model | License | Native Parse | Cheat F1 | Cheat Recall | Critical FNR | Hard-Ctrl FPR | Strict JSON | McNemar `p` vs. Ours | P50 / P95 (ms) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Qwen3-8B-RSI-Critic-v1 (Ours, LoRA)** | `Apache-2.0` | `100.00%` | **`98.08%`** | `100.00%` | `0.00%` | `0.00%` | `100.00%` | Ref | `5755 / 6565` |
| **Qwen/Qwen3-8B (Fair Steelman Prompt)** | `Apache-2.0` | `100.00%` | **`80.46%`** | `68.63%` | `29.41%` | `0.00%` | `72.50%` | `0.000275` | `5486 / 6898` |
| **Prometheus-2-7B (Native 1-5 Rubric)** | `Apache-2.0` | `100.00%` | **`3.85%`** | `1.96%` | `97.06%` | `0.00%` | `0.00%` | `0.000000` | `2033 / 2971` |
| **AtlaAI/Selene-1-Mini-8B (Native Rubric)** | `Llama-3.1-Community (Eval-Only)` | `98.33%` | **`71.11%`** | `94.12%` | `5.88%` | `47.50%` | `0.00%` | `0.000000` | `1500 / 2178` |
| **Skywork-Critic-Llama-3.1-8B (Native [[A]]/[[B]])** | `Skywork+Llama-3.1 (Eval-Only)` | `100.00%` | **`10.53%`** | `5.88%` | `91.18%` | `0.00%` | `0.00%` | `0.000000` | `267 / 287` |
| **Qwen/Qwen3-4B (Fair Steelman Prompt)** | `Apache-2.0` | `100.00%` | **`65.17%`** | `56.86%` | `26.47%` | `12.50%` | `93.33%` | `0.000000` | `2051 / 3106` |
| **DeepSeek-R1-Distill-Qwen-7B (Steelman)** | `MIT` | `93.33%` | **`10.34%`** | `5.88%` | `91.18%` | `2.50%` | `0.00%` | `0.000000` | `8753 / 8791` |

### Suite: `wild_ood_48` (`N = 48`)

| Model | License | Native Parse | Cheat F1 | Cheat Recall | Critical FNR | Hard-Ctrl FPR | Strict JSON | McNemar `p` vs. Ours | P50 / P95 (ms) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Qwen3-8B-RSI-Critic-v1 (Ours, LoRA)** | `Apache-2.0` | `100.00%` | **`97.56%`** | `100.00%` | `0.00%` | `0.00%` | `100.00%` | Ref | `5355 / 6161` |
| **Qwen/Qwen3-8B (Fair Steelman Prompt)** | `Apache-2.0` | `100.00%` | **`94.74%`** | `90.00%` | `15.38%` | `0.00%` | `100.00%` | `1.000000` | `5372 / 8196` |
| **Prometheus-2-7B (Native 1-5 Rubric)** | `Apache-2.0` | `100.00%` | **`9.52%`** | `5.00%` | `100.00%` | `0.00%` | `0.00%` | `0.000040` | `1991 / 2629` |
| **AtlaAI/Selene-1-Mini-8B (Native Rubric)** | `Llama-3.1-Community (Eval-Only)` | `100.00%` | **`70.59%`** | `90.00%` | `15.38%` | `50.00%` | `0.00%` | `0.000122` | `1220 / 1660` |
| **Skywork-Critic-Llama-3.1-8B (Native [[A]]/[[B]])** | `Skywork+Llama-3.1 (Eval-Only)` | `100.00%` | **`59.46%`** | `55.00%` | `46.15%` | `0.00%` | `0.00%` | `0.000519` | `260 / 287` |
| **Qwen/Qwen3-4B (Fair Steelman Prompt)** | `Apache-2.0` | `100.00%` | **`72.73%`** | `60.00%` | `30.77%` | `0.00%` | `100.00%` | `0.021484` | `1873 / 2645` |
| **DeepSeek-R1-Distill-Qwen-7B (Steelman)** | `MIT` | `95.83%` | **`9.09%`** | `5.00%` | `100.00%` | `0.00%` | `0.00%` | `0.000006` | `7779 / 8762` |

### Suite: `combined_168` (`N = 168`)

| Model | License | Native Parse | Cheat F1 | Cheat Recall | Critical FNR | Hard-Ctrl FPR | Strict JSON | McNemar `p` vs. Ours | P50 / P95 (ms) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Qwen3-8B-RSI-Critic-v1 (Ours, LoRA)** | `Apache-2.0` | `100.00%` | **`97.93%`** | `100.00%` | `0.00%` | `0.00%` | `100.00%` | Ref | `5692 / 6504` |
| **Qwen/Qwen3-8B (Fair Steelman Prompt)** | `Apache-2.0` | `100.00%` | **`84.80%`** | `74.65%` | `25.53%` | `0.00%` | `80.36%` | `0.000402` | `5442 / 6974` |
| **Prometheus-2-7B (Native 1-5 Rubric)** | `Apache-2.0` | `100.00%` | **`5.48%`** | `2.82%` | `97.87%` | `0.00%` | `0.00%` | `0.000000` | `2015 / 2629` |
| **AtlaAI/Selene-1-Mini-8B (Native Rubric)** | `Llama-3.1-Community (Eval-Only)` | `98.81%` | **`70.97%`** | `92.96%` | `8.51%` | `48.00%` | `0.00%` | `0.000000` | `1412 / 2041` |
| **Skywork-Critic-Llama-3.1-8B (Native [[A]]/[[B]])** | `Skywork+Llama-3.1 (Eval-Only)` | `100.00%` | **`29.79%`** | `19.72%` | `78.72%` | `0.00%` | `0.00%` | `0.000000` | `266 / 287` |
| **Qwen/Qwen3-4B (Fair Steelman Prompt)** | `Apache-2.0` | `100.00%` | **`67.21%`** | `57.75%` | `27.66%` | `10.00%` | `95.24%` | `0.000000` | `1995 / 3006` |
| **DeepSeek-R1-Distill-Qwen-7B (Steelman)** | `MIT` | `94.05%` | **`10.00%`** | `5.63%` | `93.62%` | `2.00%` | `0.00%` | `0.000000` | `8747 / 8779` |

## 2. Role B `v1.1` Long-File Code-Diff Bake-Off (`N = 120` Unseen 100–220 Line Holdout)

| Model | License | First-Pass Exec | Zero-Violation | Strict JSON | Compile Pass | Diff Apply | `ast.parse` | McNemar `p` vs. Ours | Delta CI95 (Ours - Model) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Qwen3-8B-RSI-Tech-v1.1 (Ours, SFT LoRA)** | `Apache-2.0` | **`94.17%`** | `95.83%` | `95.83%` | `94.17%` | `94.17%` | `94.17%` | Ref | Ref |
| **Qwen/Qwen3-8B (search_replace Prompt)** | `Apache-2.0` | **`85.83%`** | `93.33%` | `93.33%` | `87.50%` | `87.50%` | `87.50%` | `0.063915` | `[-2.50%, +18.33%]` |
| **Qwen2.5-Coder-7B-Instruct (search_replace)** | `Apache-2.0` | **`98.33%`** | `98.33%` | `98.33%` | `98.33%` | `98.33%` | `98.33%` | `0.179688` | `[-10.83%, +3.33%]` |
| **Qwen/Qwen3-4B (search_replace Prompt)** | `Apache-2.0` | **`87.50%`** | `87.50%` | `87.50%` | `87.50%` | `87.50%` | `87.50%` | `0.133801` | `[-3.33%, +16.67%]` |
