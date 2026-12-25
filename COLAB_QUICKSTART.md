# Colab Quickstart Guide — Week 1 / Gear 1 Starter Kit

**Goal:** Upload your `qwen_rsi_specialist/` folder to Google Drive and run your first safe, near-zero-cost verification and dataset-generation pipeline inside **Google Colab**—using your laptop strictly as a browser/editor client.

**Golden Rule:** Start on **Colab CPU** first. Never switch to a GPU (`T4`, `L4`, `A100`) or paste any paid API key until you clear the short Pre-Burn Gate in Block 5.

---

## How This Guide Works (Simple Blocks -> Full Run)

We build one small block at a time:

1. **Block 1 — Understand the Folder:** What is inside `qwen_rsi_specialist/` before you upload it.
2. **Block 2 — Upload to Google Drive:** Put the folder in the exact Drive path Colab expects.
3. **Block 3 — Run Notebook 00 on Colab CPU:** Verify hashes, run `pytest`, generate synthetic anti-cheat data, and pass the 4-layer data audit (`~0.14 CU/hr`, practically free).
4. **Block 4 — Fast Track: Find Out If Fine-Tuning Is Worth It (~6–9 CU Total):** Run the shortest end-to-end L4 pilot (`Notebook 00 -> Notebook 03 (PILOT_MODE=True) -> Notebook 04`) to get an objective **`GREEN` / `YELLOW` / `RED`** Go-or-Pivot verdict before spending a full month of compute.
5. **Block 5 — Pre-Burn Gate (Before Touching ANY GPU):** Check your outputs and confirm compute-unit caps before switching from CPU to `T4` or `L4`.
6. **Block 6 — Emergency Kill Switches:** How to stop any Colab run immediately so you never waste compute units.

---

## Block 1: What Is Inside Your Starter Folder

This repository (`qwen_rsi_specialist/`) is a self-contained Colab-ready kit:

| Path | What It Does (Simple Role) |
| :--- | :--- |
| `notebooks/00_gear1_cpu_dev_and_audit.ipynb` | **Start here (CPU only).** Mounts Drive, verifies eval hashes, runs unit tests, builds synthetic cheat data, and writes clean datasets to `datasets/verified/`. |
| `notebooks/01_gear1_t4_smoke_and_dryrun.ipynb` | **Optional T4 Dry-Run (Gated T4 GPU).** Runs a short `Qwen/Qwen3-4B` `fp16` smoke test and checkpoint/OOM dry-run with `AUTO_UNASSIGN = True`. |
| `notebooks/02_gear2_l4_harvest.ipynb` | **Gear 2 Harvest (Gated L4 GPU).** Runs `src/harvest_loop.py` on `targets/micro_repo_template/` to harvest real sandboxed trajectories into Google Drive. |
| `notebooks/03_gear2_l4_train_sft_rlvr.ipynb` | **Gear 2 Trainer (Gated L4 GPU).** Set **`PILOT_MODE = True`** for the fast `~5–8 CU` verdict pilot (`configs/fast_verdict_pilot_l4.yaml`), or `False` for full SFT / DPO / GRPO RLVR. |
| `notebooks/04_gear2_l4_benchmark_stoploss.ipynb` | **Gear 2 Verdict Benchmark (Gated L4 GPU).** Compares Arm 1 (Prompted Base) vs. Arm 3 (Fine-Tuned LoRA) on `datasets/verified/role_a_holdout_sealed.jsonl` and writes `stop_loss_report.md` (**`GREEN` / `YELLOW` / `RED`**). |
| `src/schemas.py` & `src/sandbox_runner.py` | Shared data contracts (`schema_version: "1.0"`, 9 canonical `ViolationCode` values), SHA-256 eval lock, AST anti-cheat scanner, Git branch ratchet, and trajectory ledger. |
| `src/anti_cheat_mutator.py` & `src/data_audit.py` | Deterministic synthetic cheat generator (`15%` hard controls, zero API calls) + 4-layer dedup, grouped splits (`>= 20%` unseen holdout), and provenance CI. |
| `src/harvest_loop.py`, `src/train_sft_rlvr.py`, `src/eval_stop_loss.py` | Runnable Gear 2 engine: micro-repo trajectory harvester, SFT/DPO/GRPO trainer (with `--dry-run`), and statistical stop-loss evaluator (bootstrap CIs + McNemar's test + Cohen's kappa). |
| `src/colab_guards.py` | `ComputeGuardWatchdog`, atomic Drive checkpoint sync, OOM fallback, and `unassign_runtime_safely()`. |
| `targets/micro_repo_template/` | Self-contained Python micro-repo (`mutable/solver.py`, `mutable/config.yaml`, `eval_immutable/check_solver.py`) used by the harvest loop without touching `eval_readonly/`. |
| `eval_readonly/` | Protected evaluation script (`evaluate.py`), starter Role A/B eval sets (`dev_role_a.jsonl`, `dev_role_b.jsonl`), and `eval_manifest.sha256`. |
| `configs/` | Ready-to-use YAML configs: **`fast_verdict_pilot_l4.yaml`** (fast `~5–8 CU` pilot), `gear1_t4_smoke_qwen3_4b.yaml`, `gear2_l4_sft_role_a.yaml`, `gear2_l4_grpo_role_a.yaml`, `gear2_l4_sft_role_b.yaml`, and gated `gear3_a100_gated.yaml`. |
| `tests/` | Automated `pytest` suite covering schemas/ratchet, data/audit, colab guards/notebooks, harvest loop, trainer/stop-loss, and Gear 2 notebooks. |
| `DECISION_GUIDE_FAST_VERDICT.md`, `PROVENANCE.json` & `LICENSE` | Plain-English `GREEN` / `YELLOW` / `RED` Go-or-Pivot playbook (with 3 zero-waste pivots), Apache 2.0 license, and machine-readable IP compliance manifest. |

---

## Block 2: Upload to Google Drive (Exact Path Matters)

Colab notebooks expect one exact Drive path: `MyDrive/qwen_rsi_specialist/`.

1. Open [Google Drive](https://drive.google.com) in your browser on the Google account that holds your **Google AI Ultra / Colab Pro+** plan.
2. Click **+ New -> Folder upload** (or drag and drop the entire `qwen_rsi_specialist` folder directly into **My Drive**).
3. Wait until the upload completes and verify the folder name is **exactly** `qwen_rsi_specialist` inside **My Drive**.
   - Inside Colab, this mounts automatically at:
     ```text
     /content/drive/MyDrive/qwen_rsi_specialist/
     ```
4. Double-check inside Drive that you see `notebooks/00_gear1_cpu_dev_and_audit.ipynb`, `src/`, `eval_readonly/`, `configs/`, `tests/`, and `PROVENANCE.json`.

---

## Block 3: Run Notebook `00` on Colab CPU (Zero GPU Burn)

This first notebook validates the entire engineering foundation on a cheap **CPU** runtime (`~0.14 CU/hr`).

### Step 3.1 — Open and Confirm CPU Runtime
1. In Google Drive, double-click `MyDrive/qwen_rsi_specialist/notebooks/00_gear1_cpu_dev_and_audit.ipynb` and choose **Open with Google Colaboratory** (or open [colab.research.google.com](https://colab.research.google.com) -> **File -> Open notebook -> Google Drive**).
2. Before running any cell, click **Runtime -> Change runtime type**:
   - **Hardware accelerator:** select **`CPU`** (NOT T4, NOT L4, NOT A100).
   - Click **Save**.

### Step 3.2 — Run Cells Top-to-Bottom
Run each cell in order (Shift+Enter) and check each green milestone:

1. **Drive Mount & Workspace Copy:** Mounts `/content/drive` and copies `src/`, `eval_readonly/`, and `tests/` cleanly to Colab's fast local disk (`/content/work/` or `/content/rsi/`).
2. **Dependencies Install:** Installs lightweight Python packages from `requirements.txt` (`pydantic`, `pytest`, `pyyaml`, etc.).
3. **SHA-256 Eval Lock Check:** Verifies `eval_readonly/eval_manifest.sha256` against `evaluate.py`, `dev_role_a.jsonl`, and `dev_role_b.jsonl`.
   - *Expected output:* `OK` for every file (zero hash mismatches).
4. **Unit Test Suite (`pytest -v`):** Runs all tests in `tests/`.
   - *Expected output:* `100% passed`, `0 failed`.
5. **Synthetic Anti-Cheat Generator + 4-Layer Data Audit CI:** Runs `src/anti_cheat_mutator.py` and `src/data_audit.py`.
   - *Expected output:*
     - All **9 canonical `ViolationCode` classes** + `~15%` `CLEAN_HARD_CONTROL` rows generated.
     - 4-layer deduplication passes.
     - Grouped train/val/holdout split confirms **`>= 20%` unseen cheat templates** isolated in sealed holdout.
     - Provenance denylist passes (zero forbidden Gemini/OpenAI/Claude or non-commercial `Qwen2.5-3B` / `CC-BY-NC` / `AGPL` strings).
     - Verified files saved back to Google Drive at:
       ```text
       /content/drive/MyDrive/qwen_rsi_specialist/datasets/verified/
       ```
       alongside `provenance_manifest.jsonl`.

### Step 3.3 — Disconnect When Done
When the last cell finishes, click **Runtime -> Disconnect and delete runtime** (or let `unassign_runtime_safely()` disconnect automatically) so your CPU runtime does not sit idle.

---

## Block 4: Fast Track: Find Out If Fine-Tuning Is Worth It (~6–9 CU Total)

Before committing a full month of Colab Pro+ compute units, run this **3-step Fast Verdict Pilot** (`~1.5 hours` / `~6–9 CU` total, `$0` external cash) to test **Arm 1 (Un-Tuned Prompted `Qwen/Qwen3-8B`)** vs. **Arm 3 (Fine-Tuned `role_a_critic` LoRA)** on sealed unseen cheats:

1. **Step 1 — `notebooks/00_gear1_cpu_dev_and_audit.ipynb` (`CPU`, `< 0.1 CU`):**
   - Generates the audited dataset and sealed unseen holdout split at `/content/drive/MyDrive/qwen_rsi_specialist/datasets/verified/`.
2. **Step 2 — `notebooks/03_gear2_l4_train_sft_rlvr.ipynb` (`L4 24 GB`, `~3.5–6.0 CU`):**
   - Clear the Pre-Burn Gate in Block 5 first, switch runtime to **L4 GPU**, and keep **`PILOT_MODE = True`** (automatically loads `configs/fast_verdict_pilot_l4.yaml`: `Qwen/Qwen3-8B`, `bf16=True`, `max_steps=120`, `max_wall_hours=1.5`, `max_cu_budget=8.0`, `AUTO_UNASSIGN = True`).
3. **Step 3 — `notebooks/04_gear2_l4_benchmark_stoploss.ipynb` (`L4 24 GB`, `~1.5–2.5 CU`):**
   - Runs both Arm 1 (Prompted Base) and Arm 3 (Fine-Tuned LoRA) on `datasets/verified/role_a_holdout_sealed.jsonl` via `src/eval_stop_loss.py`, saves `stop_loss_report.md` and `stop_loss_report.json` to Drive, and prints your **`GREEN` / `YELLOW` / `RED`** verdict.
4. **Step 4 — Act on the Verdict (`DECISION_GUIDE_FAST_VERDICT.md`):**
   - Open [`DECISION_GUIDE_FAST_VERDICT.md`](DECISION_GUIDE_FAST_VERDICT.md) to read your report in plain English:
     - **`GREEN`:** Fine-tuning is worth it — proceed to full Gear 2 (`Notebook 02` harvest → `Notebook 03` with `PILOT_MODE = False`).
     - **`YELLOW`:** Run at most **1** targeted data fix cycle before re-testing.
     - **`RED`:** Stop tuning `rsi-critic` weights immediately and pick one of the **3 zero-waste pivot paths** (Prizes/Papers with the free Ratchet, `AV-01`/`AV-33` on this exact L4 engine, or `$2k–$6k` `AV-31` EvalOps sprints).

---

## Block 5: Mandatory Pre-Burn Gate (Before Touching ANY GPU)

Do **not** select **any GPU** (`T4` in Notebook `01`, or `L4` in Notebooks `02`–`04`) until you confirm all 5 items below:

- [ ] **Notebook `00` is 100% green:** `eval_manifest.sha256` verified, `pytest -v` passed with 0 failures, and `/content/drive/MyDrive/qwen_rsi_specialist/datasets/verified/` exists in Google Drive.
- [ ] **Check live CU/hr rate:** In Colab, click the **RAM / Disk** bar (top right) -> **View resources** to check today's live Compute Unit burn rate (`T4` typically `~1.8 CU/hr`; `L4` typically `~4.5 CU/hr`, though Google adjusts rates dynamically).
- [ ] **Confirm tiny cap for your pilot/smoke run:** Keep `ComputeGuardWatchdog` capped (`<= 5 CU` for Notebook `01` T4 smoke, or `max_cu_budget = 8.0` / `max_wall_hours = 1.5` in `configs/fast_verdict_pilot_l4.yaml` for Notebook `03` L4 pilot; `MAX_WALL_HOURS` must always stay `<= 21.5`).
- [ ] **Confirm `AUTO_UNASSIGN = True`:** Verify the final cell / `finally:` block calls `unassign_runtime_safely()` so Colab releases the GPU automatically when finished or on error.
- [ ] **Confirm zero external paid spend:** Do not paste any paid Fireworks, Modal, RunPod, OpenAI, or Gemini API keys. All Gear 1 / Gear 2 training uses only Apache 2.0 `Qwen/Qwen3-4B` (T4 smoke) and `Qwen/Qwen3-8B` (L4 pilot/MVP) inside your existing Colab Pro+ plan.

*(For optional T4 dry-run first, open `notebooks/01_gear1_t4_smoke_and_dryrun.ipynb` on `T4 GPU` with `configs/gear1_t4_smoke_qwen3_4b.yaml`. For full Week 2–4 Gear 2 `L4 24 GB` runs and gated Gear 3 `A100 80 GB` bursts, follow the budget tables and approval templates in [`03_COLAB_PRO_PLUS_RUNBOOK.md`](03_COLAB_PRO_PLUS_RUNBOOK.md).)*

---

## Block 6: Emergency Kill Switches (Never Waste Compute Units)

If a notebook ever loops, slows down, or behaves unexpectedly:

1. **Instant Browser Stop:** Click **Runtime -> Disconnect and delete runtime** (stronger than "Interrupt execution" — it stops compute-unit billing immediately).
2. **Remote Phone/Browser Kill Switch (`STOP_NOW.flag`):** During long background runs, create an empty file named `STOP_NOW.flag` inside `MyDrive/qwen_rsi_specialist/`. `ComputeGuardWatchdog` checks for it, flushes the latest atomic checkpoint to `MyDrive/qwen_rsi_specialist/checkpoints/`, and calls `runtime.unassign()` automatically.
3. **Automatic Hard Ceiling:** Every GPU notebook enforces `MAX_WALL_HOURS <= 21.5`, a hard CU budget cap, consecutive-error tripwires, and `AUTO_UNASSIGN = True` in a `finally:` block.
4. **Never Spend Money Silently:** Moving to external serverless hosting (Fireworks AI `$0.20/1M` `$0`-idle tier or card-gated Modal) requires clearing the separate **Phase B Pre-Spend Gate** in [`04_OPEN_SOURCE_TO_REVENUE.md`](04_OPEN_SOURCE_TO_REVENUE.md) after Gear 2 passes its GREEN stop-loss benchmark.
