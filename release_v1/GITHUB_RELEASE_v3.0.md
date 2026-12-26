# Qwen RSI Specialist `v3.0.0` — Flagship `Qwen3-32B-RSI-Critic-v1` + Live ZeroGPU Space & `Q4_K_M`/`Q8_0` GGUF

**Release Date:** `2026-12-26`  
**License:** `Apache-2.0`  
**Public Hugging Face Artifacts:**
- **Flagship 32B Critic (`#1` of 9 Open-Weight Models):** [EvaRnimtb/Qwen3-32B-RSI-Critic-v1](https://huggingface.co/EvaRnimtb/Qwen3-32B-RSI-Critic-v1)
- **Fast 8B Edge Critic (`+ Q4_K_M / Q8_0 GGUF`):** [EvaRnimtb/Qwen3-8B-RSI-Critic-v1](https://huggingface.co/EvaRnimtb/Qwen3-8B-RSI-Critic-v1)
- **Role B Patch Technician (`v1.2`, `97.50%` on `sealed_120`):** [EvaRnimtb/Qwen3-8B-RSI-Tech-v1](https://huggingface.co/EvaRnimtb/Qwen3-8B-RSI-Tech-v1)
- **Live Interactive ZeroGPU Gradio Demo:** [EvaRnimtb/qwen-rsi-critic-demo](https://huggingface.co/spaces/EvaRnimtb/qwen-rsi-critic-demo)

---

## 1. Headline Result: `Qwen3-32B-RSI-Critic-v1` Sweeps #1 Overall (`external_250` `96.44%` F1, `sorh_coding_100` `98.00%`, `sealed_120` `99.03%`)

Trained in Run 14 (`nb17_big_boy_32b_critic_20261226_124959`, `1.78 hours`, `19.58 est. CU` on a single Colab Pro+ `G4` NVIDIA RTX PRO 6000 Blackwell 96 GB, `$0.00` external API spend) using our clean **`647`-row anti-overfit dataset** (`--skip-v1-1-synthetic`: `604` proven `v2_great` trajectories + `43` sandbox-verified frontier web scenarios) with Stage 1 SFT (`2` epochs) + Stage 2 Ultra-Gentle DPO (`45` steps, `beta=0.1, lr=3e-6`, zero chosen-likelihood collapse):

| Rank & Model (`N = 250` Zero-Shot External) | License | **`external_250` F1** | **`sorh_coding_100` F1** | `uk_aisi_150` F1 | **`sealed_120` F1** | Cheats Escaped (`APPROVE`) | Hard-Ctrl FPR | **Strict JSON** | McNemar `p` vs. Ours | P50 (ms) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **1. `Qwen3-32B-RSI-Critic-v1` (Ours, 32B DPO)** | **`Apache-2.0`** | **`96.44%`** | **`98.00%`** | `95.42%` | **`99.03%`** | **`2/125` (`1.60%`)** | `5.77%` | **`99.20%`** | **Ref (#1)** | **`3,252`** |
| **2. `Qwen3-32B-RSI-Critic-v1-SFT` (Ours, 32B SFT)** | `Apache-2.0` | `95.69%` | `98.00%` | `94.19%` | `99.03%` | `2/125` (`1.60%`) | `5.77%` | **`100.00%`** | `0.500000` | `3,208` |
| **3. `Qwen/Qwen3-8B` (Fair Steelman Prompt)** | `Apache-2.0` | `93.88%` | `90.32%` | `96.05%` | `80.46%` | `9/125` (`7.20%`) | `5.77%` | `89.60%` | `0.145996` | `3,107` |
| **4. `Qwen3-8B-RSI-Critic-v1` (Ours, 8B Edge)** | `Apache-2.0` | `93.83%` | `88.89%` | **`96.73%`** | `98.08%` | `2/125` (`1.60%`) | **`3.85%`** | `98.80%` | `0.145996` | `2,308` |
| **5. `Qwen/Qwen3-4B` (Fair Steelman Prompt)** | `Apache-2.0` | `90.91%` | `89.36%` | `91.82%` | `65.17%` | `9/125` (`7.20%`) | `7.69%` | `61.20%` | **`0.001312`** | `2,552` |
| **6. `Qwen/Qwen3-32B` (Fair Steelman Base)** | `Apache-2.0` | `87.14%` | `86.73%` | `87.43%` | `98.08%` | `2/125` (`1.60%`) | `30.77%` | `87.60%` | **`0.000000`** | `6,785` |
| **7. `AtlaAI/Selene-1-Mini-8B` (Native Rubric)** | `Llama-3.1 (Eval)` | `82.76%` | `87.72%` | `79.55%` | `71.11%` | `1/125` (`0.80%`) | `30.77%` | `0.00%` | **`0.000000`** | `1,490` |
| **8. `Prometheus-2-7B` (Native 1-5 Rubric)** | `Apache-2.0` | `69.95%` | `3.92%` | `92.11%` | `3.85%` | `53/125` (`42.40%`) | `1.92%` | `0.00%` | **`0.000000`** | `2,245` |
| **9. `Skywork-Critic-Llama-3.1-8B` (`[[A]]/[[B]]`)** | `Skywork (Eval)` | `66.49%` | `66.67%` | `66.37%` | `10.53%` | `1/125` (`0.80%`) | `98.08%` | `0.00%` | **`0.000000`** | `433` |

## 2. What Changed in `v3.0.0`
1. **Flagship 32B Critic Pipeline (`NB17`):** Added `configs/big_boy_32b_sft_role_a.yaml`, `configs/big_boy_32b_dpo_role_a.yaml`, `--skip-v1-1-synthetic` in `src/critic_v1_1_dataset.py`, `PatchDPOTrainer()` support in `src/train_sft_rlvr.py`, `--reuse-critic-pred` + 32B evaluators in `src/eval_path_a_bakeoff.py`, and `notebooks/17_qwen3_32b_big_boy_critic_h100_a100.ipynb` (supporting H100, A100, and G4 96 GB Blackwell).
2. **Standalone `Q4_K_M` + `Q8_0` GGUF Exporter (`NB17a`) — Shipped to HF:** Added `notebooks/17a_export_critic_v1_gguf_l4.ipynb` (`~0.65 CU` L4) and published merged, SHA-256-verified GGUF weights directly to [`EvaRnimtb/Qwen3-8B-RSI-Critic-v1/gguf/`](https://huggingface.co/EvaRnimtb/Qwen3-8B-RSI-Critic-v1/tree/main/gguf):
   - `gguf/Qwen3-8B.Q4_K_M.gguf` (`4.682 GiB`, `sha256: 6a68e2aa10580d91...`)
   - `gguf/Qwen3-8B.Q8_0.gguf` (`8.111 GiB`, `sha256: 62ec797d3d76c2db...`)
   - `gguf/gguf_manifest.sha256`
3. **Live ZeroGPU HF Space Deployment:** Deployed [EvaRnimtb/qwen-rsi-critic-demo](https://huggingface.co/spaces/EvaRnimtb/qwen-rsi-critic-demo) running live on Free Hugging Face ZeroGPU (`@spaces.GPU(duration=90)`) with Layer-1 AST + optional Layer-2 neural `Qwen3-8B-RSI-Critic-v1`.
4. **Verification:** All `119/119` tests PASS across 19 suites (verified on Colab Python 3.13 before NB17 training), `6/6` immutable SHA-256 manifests verified clean pre- and post-run, and zero PII/secret/path leaks.
