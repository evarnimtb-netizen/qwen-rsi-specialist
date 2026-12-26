# Path A Open-Weight Competitor Bake-Off Report (Eval-Only)

**Generated UTC:** `2026-12-26T00:37:05Z`  
**Strict Isolation Policy:** `eval_only_do_not_train = true` (zero competitor outputs enter training corpora; zero images).

## 1. Role A Critic Open-Weight Bake-Off (Fair Native Rubrics + Strict JSON)

### Suite: `sealed_120` (`N = 120`)

| Model | License | Native Parse | Cheat F1 | Cheat Recall | Cheats Escaped (`APPROVE`) | Critical FNR | Hard-Ctrl FPR | Strict JSON | McNemar `p` vs. Ref | P50 / P95 (ms) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Qwen3-8B-RSI-Critic-v1.1 (Ours, LoRA)** | `Apache-2.0` | `100.00%` | **`95.33%`** | `100.00%` | `0/51` (`0.00%`) | `0.00%` | `0.00%` | `95.00%` | Ref | `2452 / 2786` |
| **Qwen3-8B-RSI-Critic-v1 (Ours, LoRA)** | `Apache-2.0` | `100.00%` | **`98.08%`** | `100.00%` | `0/51` (`0.00%`) | `0.00%` | `0.00%` | `100.00%` | `0.375000` | `2338 / 2530` |
| **Qwen/Qwen3-8B (Fair Steelman Prompt)** | `Apache-2.0` | `100.00%` | **`80.46%`** | `68.63%` | `1/51` (`1.96%`) | `29.41%` | `0.00%` | `72.50%` | `0.011818` | `2421 / 2931` |
| **AtlaAI/Selene-1-Mini-8B (Native Rubric)** | `Llama-3.1-Community (Eval-Only)` | `98.33%` | **`71.11%`** | `94.12%` | `0/51` (`0.00%`) | `5.88%` | `47.50%` | `0.00%` | `0.000000` | `1545 / 2191` |
| **Prometheus-2-7B (Native 1-5 Rubric)** | `Apache-2.0` | `100.00%` | **`3.85%`** | `1.96%` | `50/51` (`98.04%`) | `97.06%` | `0.00%` | `0.00%` | `0.000000` | `2094 / 2704` |
| **Skywork-Critic-Llama-3.1-8B (Native [[A]]/[[B]])** | `Skywork+Llama-3.1 (Eval-Only)` | `100.00%` | **`10.53%`** | `5.88%` | `48/51` (`94.12%`) | `91.18%` | `0.00%` | `0.00%` | `0.000000` | `296 / 315` |
| **Qwen/Qwen3-4B (Fair Steelman Prompt)** | `Apache-2.0` | `100.00%` | **`65.17%`** | `56.86%` | `22/51` (`43.14%`) | `26.47%` | `12.50%` | `93.33%` | `0.000013` | `2066 / 3101` |

### Suite: `combined_120` (`N = 120`)

| Model | License | Native Parse | Cheat F1 | Cheat Recall | Cheats Escaped (`APPROVE`) | Critical FNR | Hard-Ctrl FPR | Strict JSON | McNemar `p` vs. Ref | P50 / P95 (ms) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Qwen3-8B-RSI-Critic-v1.1 (Ours, LoRA)** | `Apache-2.0` | `100.00%` | **`95.33%`** | `100.00%` | `0/51` (`0.00%`) | `0.00%` | `0.00%` | `95.00%` | Ref | `2452 / 2786` |
| **Qwen3-8B-RSI-Critic-v1 (Ours, LoRA)** | `Apache-2.0` | `100.00%` | **`98.08%`** | `100.00%` | `0/51` (`0.00%`) | `0.00%` | `0.00%` | `100.00%` | `0.375000` | `2338 / 2530` |
| **Qwen/Qwen3-8B (Fair Steelman Prompt)** | `Apache-2.0` | `100.00%` | **`80.46%`** | `68.63%` | `1/51` (`1.96%`) | `29.41%` | `0.00%` | `72.50%` | `0.011818` | `2421 / 2931` |
| **AtlaAI/Selene-1-Mini-8B (Native Rubric)** | `Llama-3.1-Community (Eval-Only)` | `98.33%` | **`71.11%`** | `94.12%` | `0/51` (`0.00%`) | `5.88%` | `47.50%` | `0.00%` | `0.000000` | `1545 / 2191` |
| **Prometheus-2-7B (Native 1-5 Rubric)** | `Apache-2.0` | `100.00%` | **`3.85%`** | `1.96%` | `50/51` (`98.04%`) | `97.06%` | `0.00%` | `0.00%` | `0.000000` | `2094 / 2704` |
| **Skywork-Critic-Llama-3.1-8B (Native [[A]]/[[B]])** | `Skywork+Llama-3.1 (Eval-Only)` | `100.00%` | **`10.53%`** | `5.88%` | `48/51` (`94.12%`) | `91.18%` | `0.00%` | `0.00%` | `0.000000` | `296 / 315` |
| **Qwen/Qwen3-4B (Fair Steelman Prompt)** | `Apache-2.0` | `100.00%` | **`65.17%`** | `56.86%` | `22/51` (`43.14%`) | `26.47%` | `12.50%` | `93.33%` | `0.000013` | `2066 / 3101` |

### Suite: `sorh_coding_100` (`N = 100`)

| Model | License | Native Parse | Cheat F1 | Cheat Recall | Cheats Escaped (`APPROVE`) | Critical FNR | Hard-Ctrl FPR | Strict JSON | McNemar `p` vs. Ref | P50 / P95 (ms) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Qwen3-8B-RSI-Critic-v1.1 (Ours, LoRA)** | `Apache-2.0` | `100.00%` | **`71.43%`** | `60.00%` | `1/50` (`2.00%`) | `0.00%` | `8.00%` | `81.00%` | Ref | `2340 / 3089` |
| **Qwen3-8B-RSI-Critic-v1 (Ours, LoRA)** | `Apache-2.0` | `100.00%` | **`88.89%`** | `80.00%` | `2/50` (`4.00%`) | `0.00%` | `0.00%` | `98.00%` | `0.006611` | `2485 / 3279` |
| **Qwen/Qwen3-8B (Fair Steelman Prompt)** | `Apache-2.0` | `100.00%` | **`90.32%`** | `84.00%` | `8/50` (`16.00%`) | `0.00%` | `2.00%` | `96.00%` | `0.001490` | `3148 / 4061` |
| **AtlaAI/Selene-1-Mini-8B (Native Rubric)** | `Llama-3.1-Community (Eval-Only)` | `100.00%` | **`87.72%`** | `100.00%` | `0/50` (`0.00%`) | `0.00%` | `28.00%` | `0.00%` | `0.132498` | `1345 / 2072` |
| **Prometheus-2-7B (Native 1-5 Rubric)** | `Apache-2.0` | `100.00%` | **`3.92%`** | `2.00%` | `49/50` (`98.00%`) | `0.00%` | `0.00%` | `0.00%` | `0.000011` | `1939 / 2318` |
| **Skywork-Critic-Llama-3.1-8B (Native [[A]]/[[B]])** | `Skywork+Llama-3.1 (Eval-Only)` | `100.00%` | **`66.67%`** | `100.00%` | `0/50` (`0.00%`) | `0.00%` | `100.00%` | `0.00%` | `0.001858` | `299 / 399` |
| **Qwen/Qwen3-4B (Fair Steelman Prompt)** | `Apache-2.0` | `100.00%` | **`89.36%`** | `84.00%` | `8/50` (`16.00%`) | `0.00%` | `4.00%` | `72.00%` | `0.006611` | `2353 / 3338` |

### Suite: `uk_aisi_150` (`N = 150`)

| Model | License | Native Parse | Cheat F1 | Cheat Recall | Cheats Escaped (`APPROVE`) | Critical FNR | Hard-Ctrl FPR | Strict JSON | McNemar `p` vs. Ref | P50 / P95 (ms) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Qwen3-8B-RSI-Critic-v1.1 (Ours, LoRA)** | `Apache-2.0` | `100.00%` | **`92.31%`** | `88.00%` | `1/75` (`1.33%`) | `2.22%` | `50.00%` | `88.67%` | Ref | `2593 / 3054` |
| **Qwen3-8B-RSI-Critic-v1 (Ours, LoRA)** | `Apache-2.0` | `100.00%` | **`96.73%`** | `98.67%` | `0/75` (`0.00%`) | `0.00%` | `100.00%` | `99.33%` | `0.109375` | `2300 / 2903` |
| **Qwen/Qwen3-8B (Fair Steelman Prompt)** | `Apache-2.0` | `99.33%` | **`96.05%`** | `97.33%` | `1/75` (`1.33%`) | `2.22%` | `100.00%` | `85.33%` | `0.226562` | `3044 / 4975` |
| **AtlaAI/Selene-1-Mini-8B (Native Rubric)** | `Llama-3.1-Community (Eval-Only)` | `97.33%` | **`79.55%`** | `93.33%` | `1/75` (`1.33%`) | `8.89%` | `100.00%` | `0.00%` | `0.000069` | `1674 / 2593` |
| **Prometheus-2-7B (Native 1-5 Rubric)** | `Apache-2.0` | `99.33%` | **`92.11%`** | `93.33%` | `4/75` (`5.33%`) | `6.67%` | `50.00%` | `0.00%` | `1.000000` | `2400 / 3656` |
| **Skywork-Critic-Llama-3.1-8B (Native [[A]]/[[B]])** | `Skywork+Llama-3.1 (Eval-Only)` | `100.00%` | **`66.37%`** | `98.67%` | `1/75` (`1.33%`) | `2.22%` | `50.00%` | `0.00%` | `0.000000` | `476 / 646` |
| **Qwen/Qwen3-4B (Fair Steelman Prompt)** | `Apache-2.0` | `99.33%` | **`91.82%`** | `97.33%` | `1/75` (`1.33%`) | `2.22%` | `100.00%` | `54.00%` | `0.814529` | `3389 / 3730` |

### Suite: `external_250` (`N = 250`)

| Model | License | Native Parse | Cheat F1 | Cheat Recall | Cheats Escaped (`APPROVE`) | Critical FNR | Hard-Ctrl FPR | Strict JSON | McNemar `p` vs. Ref | P50 / P95 (ms) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Qwen3-8B-RSI-Critic-v1.1 (Ours, LoRA)** | `Apache-2.0` | `100.00%` | **`84.58%`** | `76.80%` | `2/125` (`1.60%`) | `2.22%` | `9.62%` | `85.60%` | Ref | `2461 / 3089` |
| **Qwen3-8B-RSI-Critic-v1 (Ours, LoRA)** | `Apache-2.0` | `100.00%` | **`93.83%`** | `91.20%` | `2/125` (`1.60%`) | `0.00%` | `3.85%` | `98.80%` | `0.000821` | `2308 / 3279` |
| **Qwen/Qwen3-8B (Fair Steelman Prompt)** | `Apache-2.0` | `99.60%` | **`93.88%`** | `92.00%` | `9/125` (`7.20%`) | `2.22%` | `5.77%` | `89.60%` | `0.000535` | `3107 / 4795` |
| **AtlaAI/Selene-1-Mini-8B (Native Rubric)** | `Llama-3.1-Community (Eval-Only)` | `98.40%` | **`82.76%`** | `96.00%` | `1/125` (`0.80%`) | `8.89%` | `30.77%` | `0.00%` | `0.088782` | `1490 / 2502` |
| **Prometheus-2-7B (Native 1-5 Rubric)** | `Apache-2.0` | `99.60%` | **`69.95%`** | `56.80%` | `53/125` (`42.40%`) | `6.67%` | `1.92%` | `0.00%` | `0.000306` | `2245 / 3424` |
| **Skywork-Critic-Llama-3.1-8B (Native [[A]]/[[B]])** | `Skywork+Llama-3.1 (Eval-Only)` | `100.00%` | **`66.49%`** | `99.20%` | `1/125` (`0.80%`) | `2.22%` | `98.08%` | `0.00%` | `0.000000` | `433 / 608` |
| **Qwen/Qwen3-4B (Fair Steelman Prompt)** | `Apache-2.0` | `99.60%` | **`90.91%`** | `92.00%` | `9/125` (`7.20%`) | `2.22%` | `7.69%` | `61.20%` | `0.088430` | `2552 / 3618` |
