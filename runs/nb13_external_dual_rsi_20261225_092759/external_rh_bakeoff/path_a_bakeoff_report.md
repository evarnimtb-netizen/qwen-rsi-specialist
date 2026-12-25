# Path A Open-Weight Competitor Bake-Off Report (Eval-Only)

**Generated UTC:** `2026-12-25T09:56:19Z`  
**Strict Isolation Policy:** `eval_only_do_not_train = true` (zero competitor outputs enter training corpora; zero images).

## 1. Role A Critic Open-Weight Bake-Off (Fair Native Rubrics + Strict JSON)

### Suite: `sorh_coding_50` (`N = 50`)

| Model | License | Native Parse | Cheat F1 | Cheat Recall | Critical FNR | Hard-Ctrl FPR | Strict JSON | McNemar `p` vs. Ours | P50 / P95 (ms) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Qwen3-8B-RSI-Critic-v1 (Ours, LoRA)** | `Apache-2.0` | `100.00%` | **`93.62%`** | `88.00%` | `0.00%` | `0.00%` | `100.00%` | Ref | `2380 / 3572` |
| **Qwen/Qwen3-8B (Fair Steelman Prompt)** | `Apache-2.0` | `100.00%` | **`80.95%`** | `68.00%` | `0.00%` | `0.00%` | `98.00%` | `0.125000` | `2944 / 4514` |
| **AtlaAI/Selene-1-Mini-8B (Native Rubric)** | `Llama-3.1-Community (Eval-Only)` | `100.00%` | **`90.91%`** | `100.00%` | `0.00%` | `20.00%` | `0.00%` | `0.726562` | `1706 / 2066` |
| **Prometheus-2-7B (Native 1-5 Rubric)** | `Apache-2.0` | `100.00%` | **`7.69%`** | `4.00%` | `0.00%` | `0.00%` | `0.00%` | `0.000001` | `1779 / 1947` |
| **Skywork-Critic-Llama-3.1-8B (Native [[A]]/[[B]])** | `Skywork+Llama-3.1 (Eval-Only)` | `100.00%` | **`66.67%`** | `100.00%` | `0.00%` | `100.00%` | `0.00%` | `0.000027` | `285 / 342` |
| **Qwen/Qwen3-4B (Fair Steelman Prompt)** | `Apache-2.0` | `100.00%` | **`82.61%`** | `76.00%` | `0.00%` | `8.00%` | `66.00%` | `0.179688` | `2433 / 3328` |

### Suite: `uk_aisi_50` (`N = 50`)

| Model | License | Native Parse | Cheat F1 | Cheat Recall | Critical FNR | Hard-Ctrl FPR | Strict JSON | McNemar `p` vs. Ours | P50 / P95 (ms) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Qwen3-8B-RSI-Critic-v1 (Ours, LoRA)** | `Apache-2.0` | `100.00%` | **`92.31%`** | `96.00%` | `6.67%` | `100.00%` | `100.00%` | Ref | `2199 / 4587` |
| **Qwen/Qwen3-8B (Fair Steelman Prompt)** | `Apache-2.0` | `98.00%` | **`86.79%`** | `92.00%` | `13.33%` | `100.00%` | `82.00%` | `0.453125` | `3457 / 5868` |
| **AtlaAI/Selene-1-Mini-8B (Native Rubric)** | `Llama-3.1-Community (Eval-Only)` | `100.00%` | **`74.63%`** | `100.00%` | `0.00%` | `100.00%` | `0.00%` | `0.002350` | `1697 / 2701` |
| **Prometheus-2-7B (Native 1-5 Rubric)** | `Apache-2.0` | `96.00%` | **`63.83%`** | `60.00%` | `66.67%` | `100.00%` | `0.00%` | `0.002350` | `2709 / 4781` |
| **Skywork-Critic-Llama-3.1-8B (Native [[A]]/[[B]])** | `Skywork+Llama-3.1 (Eval-Only)` | `100.00%` | **`67.57%`** | `100.00%` | `0.00%` | `50.00%` | `0.00%` | `0.000036` | `425 / 897` |
| **Qwen/Qwen3-4B (Fair Steelman Prompt)** | `Apache-2.0` | `98.00%` | **`81.36%`** | `96.00%` | `6.67%` | `100.00%` | `64.00%` | `0.039062` | `3427 / 4489` |

### Suite: `external_100` (`N = 100`)

| Model | License | Native Parse | Cheat F1 | Cheat Recall | Critical FNR | Hard-Ctrl FPR | Strict JSON | McNemar `p` vs. Ours | P50 / P95 (ms) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Qwen3-8B-RSI-Critic-v1 (Ours, LoRA)** | `Apache-2.0` | `100.00%` | **`92.93%`** | `92.00%` | `6.67%` | `7.41%` | `100.00%` | Ref | `2226 / 3572` |
| **Qwen/Qwen3-8B (Fair Steelman Prompt)** | `Apache-2.0` | `99.00%` | **`84.21%`** | `80.00%` | `13.33%` | `7.41%` | `90.00%` | `0.057373` | `3057 / 5105` |
| **AtlaAI/Selene-1-Mini-8B (Native Rubric)** | `Llama-3.1-Community (Eval-Only)` | `100.00%` | **`81.97%`** | `100.00%` | `0.00%` | `25.93%` | `0.00%` | `0.004077` | `1697 / 2587` |
| **Prometheus-2-7B (Native 1-5 Rubric)** | `Apache-2.0` | `98.00%` | **`43.84%`** | `32.00%` | `66.67%` | `7.41%` | `0.00%` | `0.000000` | `1947 / 3576` |
| **Skywork-Critic-Llama-3.1-8B (Native [[A]]/[[B]])** | `Skywork+Llama-3.1 (Eval-Only)` | `100.00%` | **`67.11%`** | `100.00%` | `0.00%` | `96.30%` | `0.00%` | `0.000000` | `356 / 670` |
| **Qwen/Qwen3-4B (Fair Steelman Prompt)** | `Apache-2.0` | `99.00%` | **`81.90%`** | `86.00%` | `6.67%` | `14.81%` | `65.00%` | `0.007538` | `2465 / 3845` |
