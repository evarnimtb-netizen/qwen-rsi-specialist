# Qwen RSI Specialist — Colab Pro+ Hardware, Compute-Unit Budgeting & 30-Day Execution Runbook

**Status:** Design & Operations Blueprint (Zero-Spend / Zero-Burn Deliverable — **do not run notebooks or launch cloud GPUs until clearing Section 4 Pre-Burn Gates**)  
**Last Verified:** `2026-12-24`  
**Governing Baselines:** `01_MODEST_SCALE_BOUNDS.md` · `04_EXPLORATION_PLAYBOOKS.md`  
**Companion Design Docs:** [`01_ARCHITECTURE_AND_LOOP.md`](01_ARCHITECTURE_AND_LOOP.md) · [`02_DATA_TRAINING_RLVR.md`](02_DATA_TRAINING_RLVR.md) · [`04_OPEN_SOURCE_TO_REVENUE.md`](04_OPEN_SOURCE_TO_REVENUE.md)

---

## How to Read This Runbook (Building-Block Pattern)

This runbook is **100% Google Colab + Google Drive native** (your laptop acts strictly as a browser/editor client—zero local ML compute, zero offline MacBook training or inference). It builds from **micro-burn Colab CPU/T4 blocks** up to **gated, high-VRAM cloud bursts**:

1. **Block 1 — Colab-First Compute Inventory & 3-Gear Protocol (Section 1):** Separate micro-burn Colab CPU/T4 (+ optional free Kaggle `T4 x2`) preparation from L4 workhorse runs and rare A100/H100 bursts so you never drain a month of Colab Pro+ Compute Units (CUs) in 48 hours.
2. **Block 2 — Bulletproof 24h Background Engineering (Section 2):** Stack five small safety primitives (Drive atomic saves -> wall-clock/CU kill switches -> OOM fallback -> `runtime.unassign()` -> read-only eval isolation) so unattended overnight jobs cannot silently waste CUs or cheat on evaluations.
3. **Block 3 — Day 1 to Day 30 Phased Execution Plan (Section 3):** Follow a 4-week sequence with copy-pasteable folder layouts and notebook cell blueprints (design-only until approved).
4. **Block 4 — Mandatory Pre-Burn & Pre-Spend Gate (Section 4):** Use one strict approval checklist before starting any L4/A100/H100 session or touching any external card-on-file/paid API.

> **Hard Resource & Compliance Rules (Inherited from Baseline Study):**
> - **Ask first:** Never launch L4/A100/H100 runs, activate payment cards (including Modal's `$30/mo` starter credit), or call paid APIs without explicit user approval via Section 4.
> - **Clean open-source weights only:** Use **Apache 2.0** or **MIT** base/teacher models. Never use non-commercial `Qwen Research` 3B variants (`Qwen2.5-3B-Instruct`, `Qwen2.5-Coder-3B-Instruct`, `Qwen2.5-VL-3B-Instruct`), `CC-BY-NC`, or `AGPL-3.0`.
> - **Zero proprietary distillation:** Never harvest Gemini, Google AI Ultra, or OpenAI outputs to build training datasets for student weights.

---

## 0. Verified Cloud Compute & Quota Inventory (Colab-First Policy)

> **Colab-First Policy:** Your laptop is treated strictly as a **thin browser & text-editor client** (viewing notebooks, editing scripts in Drive/Git, reviewing metrics, or creating `STOP_NOW.flag`). **All** ML compute—synthetic cheat generation, 4-layer dataset auditing, smoke tests, trajectory harvesting, training, and benchmarking—executes inside **Google Colab Pro+ + Google Drive** (with optional free Kaggle `T4 x2` backup).

| Layer | Exact Cloud Hardware / Plan | Verified Capacity & Hard Limits | Best Role in This Project |
| :--- | :--- | :--- | :--- |
| **Primary Cloud Platform (All Gears)** | **Google AI Ultra -> Google Colab Pro+** | **~500–600 Compute Units (CU)/mo** (standalone Pro+ grants 600 CU/mo = 100 base + 500 Pro+; Ultra bundles include Pro+ allotment — verify exact active balance in Colab *View resources*), **strict 90-day FIFO expiry**, **up to 24h background execution**, **CPU / T4 16 GB / L4 24 GB / A100 40–80 GB / H100 80 GB** access, **20–30 TB Google Drive** (Ultra 5x = 20 TB, 20x = 30 TB). | **Gear 1 (CPU / T4):** scripting, pytest, deterministic synthetic cheat generation, dedup/provenance CI, `Qwen/Qwen3-4B` smoke tests. **Gear 2 (L4 24 GB):** 24h background trajectory harvesting + `Qwen/Qwen3-8B` unified dual-LoRA SFT/DPO/GRPO. **Gear 3 (A100 80 GB, gated):** short `27B–35B` teacher or `27B` scaling bursts. |
| **Optional Free Backup Cloud** | **Kaggle Notebooks (Free Tier)** | **`GPU T4 x2`** (2× 16 GB VRAM = 32 GB split, **~30 hrs/wk**, 12h max run, 60m idle) + **`TPU v5e-8`** (**~20 hrs/wk**, 9h max run). Resets Saturday 00:00 UTC. *(Tesla P100 retired Sept 15, 2026.)* | Optional `0 CU` overflow for longer `T4` Arm 1 prompted baseline sweeps or `Qwen/Qwen3-4B` smoke tests when you want to conserve Colab CUs. |
| **Client Device (Non-Compute)** | **User Laptop / Phone Browser** | Browser + Google Drive / Git UI only (**zero local ML compute**). | Launching Colab notebooks, reading JSON metrics/error slices, approving Pre-Burn Gates, and dropping `STOP_NOW.flag` into Drive. |

---

## 1. The 3-Gear Compute-Unit Protection Protocol

Think of your compute stack like a **3-gear gearbox**. You never start a car in 3rd gear; you stay in Gear 1 until every script, schema, and unit test is proven bug-free, cruise in Gear 2 for overnight volume, and shift into Gear 3 only for brief, pre-approved bursts.

### 1.1 Progressive Gear Definitions

#### Gear 1 — Micro-Burn Colab Dev & Smoke-Test Sandbox (`hardware_profile`: `colab_cpu`, `colab_t4_16gb`, optional `kaggle_t4x2` — Default Gear: 80% of Engineering Time)
- **Hardware:** Colab CPU (`~0.07–0.14 CU/hr`, 13–51 GB RAM) -> Colab **T4 16 GB** (`~1.0–1.8 CU/hr`) -> optional **Kaggle Free `GPU T4 x2`** (`0 CU`, 30 hrs/wk backup).
- **What runs here:**
  1. All Python module development on Google Drive (`/content/drive/MyDrive/qwen_rsi_specialist/src/`), sandbox wrapper code, `schema_version: "1.0"` JSON/MCP (`rsi-specialist-mcp`) contract validation (`ProposerHypothesis`, `TechPatchResponse`, `SandboxRunResult`, `CriticAuditResponse`, `TrajectoryLedgerRecord`), and `pytest` unit-test suites on **Colab CPU** (~0.14 CU/hr).
  2. Read-only evaluation harness (`/rsi/eval_readonly/`) setup, `eval_manifest.sha256` generation, deterministic synthetic anti-cheat mutation scripts across all 9 canonical `violation_codes` + `CLEAN_HARD_CONTROL`, and anti-reward-hacking unit tests on **Colab CPU**.
  3. Dataset cleaning, AST structural dedup, MinHash LSH (`>= 0.80`) anti-leakage audits, and automated `provenance_manifest.jsonl` CI checks on **Colab CPU** (zero local laptop compute required).
  4. Fast 4-bit QLoRA smoke tests on Apache 2.0 **`Qwen/Qwen3-4B`** (using `fp16=True`, `max_grad_norm=0.3` on Turing T4 since T4 lacks native `bf16`, or optional `Kaggle T4 x2` at `0 CU`), Arm 1 prompted baseline checks, and 20-minute Colab T4 end-to-end plumbing dry-runs (Drive sync, resume, `STOP_NOW.flag`, `runtime.unassign()`). *(Explicitly **never** use non-commercial `Qwen2.5-3B` / `Qwen2.5-Coder-3B`.)*
- **Rule to shift up to Gear 2:** Every script must pass a 100% end-to-end 10-step dry run (including atomic checkpoint save, resume, SHA-256 verification, and kill-switch exit) in Gear 1 before touching an L4.

#### Gear 2 — Workhorse Overnight Engine (`hardware_profile`: `colab_l4_24gb`)
- **Hardware:** Google Colab Pro+ **NVIDIA L4 (24 GB VRAM)** with Background Execution enabled.
- **Why L4 is the sweet spot:** Modern Ada Lovelace architecture (native `bf16=True` and FlashAttention-2 support, unlike Turing T4), 24 GB VRAM comfortably holds 4-bit **`Qwen/Qwen3-8B`** (recommended unified MVP base serving **both** `role_a_critic` / `rsi-critic` and `role_b_tech` / `rsi-tech` via dual LoRA adapters on one loaded base, plus Fireworks `$0.20/1M` `$0`-idle serving parity), **`Qwen/Qwen3-4B`** / **`Qwen/Qwen3.5-4B`** (fast Colab smoke-test/ablation & lightweight cloud serving variant), **`Qwen/Qwen2.5-Coder-7B-Instruct`** (Role B ablation), and **`Qwen/Qwen3.5-9B`** (>32K context alternative) at **~3–5× lower CU burn per hour** than A100/H100.
- **What runs here:**
  1. Overnight (8–20h capped) background autoresearch trajectory harvesting loops appending verified `TrajectoryLedgerRecord` tuples (`state`, `diff`, `logs`, `holdout_delta`, `cheat_flag`) to `/rsi/ledger/trajectories.jsonl`.
  2. Stage 1 **4-bit NF4 QLoRA SFT** (`Unsloth` + `TRL`, `bf16=True`, `packing=True`, `assistant_only_loss=True`) for **`role_a_critic` (`rsi-critic`)** and **`role_b_tech` (`rsi-tech`)**.
  3. Stage 2A fast **DPO / ORPO** (~25–45 min) followed by Stage 2B **`Dr. GRPO` / `DAPO` RLVR** (`use_vllm=True`) with deterministic sandbox verifier rewards.
- **Rule to shift up to Gear 3:** Only shift to Gear 3 if Gear 2 `4B–8B` models clear the **GREEN** stop-loss gates in `01_ARCHITECTURE_AND_LOOP.md` §1.4 & `02_DATA_TRAINING_RLVR.md` §4.4 AND error analysis proves stronger open-weight teacher trajectories (`27B–35B`) or a larger `27B` student is the remaining bottleneck.

#### Gear 3 — Gated Precision Bursts (`hardware_profile`: `colab_a100_80gb` / `colab_h100_80gb`)
- **Hardware:** Google Colab Pro+ **NVIDIA A100 (80 GB VRAM)** (preferred over A100 40 GB for `27B–35B` models) or **H100 (80 GB VRAM)** (avoid by default unless a timed micro-benchmark proves >2× tokens/CU over A100 80 GB).
- **What runs here (strictly 2–6 hour capped bursts):**
  1. High-throughput batch teacher synthesis using Apache 2.0 large open-weight models (**`Qwen/Qwen3.8-27B`**, **`Qwen/Qwen4-35B-A3B`** *[verify 4-bit VRAM fit incl. n-gram embedding table before full batch]*, or **`Qwen/Qwen3-Coder-30B-A3B-Instruct`**) to generate hard-negative critic rationales or multi-file diffs. *(Note: MIT `deepseek-ai/DeepSeek-V4-Flash` 284B and `DeepSeek-V4-Pro` 1.6T exceed 142+ GB VRAM even at 4-bit and are external open-weight API teachers only—never Colab-tunable.)*
  2. Final **`Qwen/Qwen3.8-27B`** 4-bit QLoRA SFT/GRPO run **only if** Week 3–4 stop-loss gates pass and `4B–8B` hits a documented capacity ceiling.
- **Hard Guardrail:** **Never** run exploratory debugging, `pip install` troubleshooting, or unattended 24h loops on Gear 3. Always debug the exact notebook on T4/L4 first, then switch runtime to A100 80 GB for a strictly timed 2–6h production burst with `runtime.unassign()` in `finally:`.

---

### 1.2 Verified Colab Pro+ Compute-Unit Burn Rate Table

> **Critical Dynamic-Pricing Caveat:** Google Colab does **not** publish a static official CU-per-hour table. Actual burn rates fluctuate dynamically with regional demand, High-RAM toggle selection, and periodic Google backend adjustments. **Before starting any Gear 2 or Gear 3 run, click the upper-right RAM/Disk dropdown -> `View resources` inside Colab and read the live CU/hr rate shown for your active session.**

| Hardware Tier | Typical VRAM / System RAM | Observed Approx. Burn Rate (CU / hr) | Approx. Hours per 100 CU | PAYG Reference Value (~$0.10/CU) | Gear & Project Role |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **Colab CPU (Std / High-RAM)** | 0 GB VRAM / 13–51 GB RAM | **~0.07 – 0.14 CU/hr** *(plan at **0.14 CU/hr**)* | ~700 – 1,400 hrs | ~$0.01 / hr | **Gear 1 (Primary Dev/Audit):** Script dev, pytest, deterministic synthetic cheat engine, 4-layer dedup/provenance CI, Drive staging. |
| **NVIDIA T4 (Std / High-RAM)** | 15–16 GB VRAM / 13–51 GB RAM | **~1.0 – 1.8 CU/hr** *(plan at **1.8 CU/hr**)* | ~55 – 100 hrs | ~$0.10 – $0.18 / hr | **Gear 1 (GPU Smoke & Dry-Run):** `Qwen/Qwen3-4B` smoke tests, Arm 1 baseline checks, plumbing dry-runs (optional **Kaggle `T4 x2`** backup at **0 CU**). |
| **NVIDIA L4** | **24 GB VRAM** / ~53–62 GB RAM | **~2.5 – 4.8 CU/hr** *(plan conservatively at **4.5 CU/hr**)* | ~21 – 40 hrs *(plan ~22 hrs)* | ~$0.25 – $0.48 / hr | **Gear 2 (Primary Workhorse):** Overnight trajectory harvesting + `4B–8B` QLoRA SFT & DPO/GRPO. |
| **NVIDIA A100 (40 GB)** | 40 GB VRAM / ~83 GB RAM | **~5.4 – 10.0 CU/hr** *(plan at **9.5 CU/hr**)* | ~10 – 18 hrs | ~$0.54 – $1.00 / hr | **Gear 3 (Secondary):** Mid-size bursts when 80 GB is unavailable; tight for `27B` QLoRA at long contexts. |
| **NVIDIA A100 (80 GB)** | **80 GB VRAM** / ~167 GB RAM | **~7.5 – 15.0 CU/hr** *(plan conservatively at **13.5 CU/hr**)* | ~6.5 – 13 hrs *(plan ~7.4 hrs)* | ~$0.75 – $1.50 / hr | **Gear 3 (Gated Bursts):** `27B–35B` Apache 2.0 teacher synthesis or final `27B` QLoRA (max 2–6h/burst). |
| **NVIDIA H100 (80 GB)** | 80 GB VRAM / High-RAM | **~18.0 – 25.0+ CU/hr** *(plan at **22.0 CU/hr**)* | ~4 – 5.5 hrs | ~$1.80 – $2.50+ / hr | **Gear 3 (Avoid by Default):** Only justify if a timed micro-benchmark proves >2× tokens/CU over A100 80 GB. |

**90-Day Expiry Mechanic:** Colab Pro+ compute units expire strictly **90 days** after issuance (oldest units are spent first). You do **not** have to burn all 500–600 CUs in Month 1—unused reserve rolls over safely into Month 2 and Month 3, giving you buffer for a larger Month 2 iteration once your evaluation harness is battle-tested.

---

### 1.3 Sample Monthly 500–600 CU Budget Allocation (Conservative Planning Rates)

To guarantee you never drain a month of CUs in 2 days, budget against **conservative upper-bound burn rates** (`T4 = 1.8`, `L4 = 4.5`, `A100 80GB = 13.5 CU/hr`) and treat **500 CU** as your hard monthly ceiling (keeping any extra 100 CU on a 600 CU cycle as pure rollover safety margin):

| Budget Bucket | Target Week | Gear & GPU | Planned Hours | Conservative Rate | Planned CU Budget | Share of 500 CU | Purpose |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **1. Dev, Data Audit, Mutations & T4 Smoke/Dry-Runs** | Weeks 1–4 (incl. Week 1 setup) | Gear 1 (Colab **CPU** + **T4 16 GB**) | **50h CPU + 10h T4** | 0.14 / 1.8 CU/hr | **25 CU** *(7.0 CPU + 18.0 T4; cap 35 CU)* | 5.0% | All Colab CPU scripting, pytest, deterministic cheat mutations, 4-layer dedup/provenance CI, error-slice audits, plus Colab T4 `Qwen3-4B` smoke tests & plumbing dry-runs *(heavier T4 sweeps can optionally use Kaggle `T4 x2` at 0 CU)*. |
| **2. Trajectory Harvesting** | Week 2 | Gear 2 (Colab **L4 24 GB**) | **30h L4** (e.g., 3× 10h overnight runs) | 4.5 CU/hr | **135 CU** *(cap 150 CU)* | 27.0% | Run prompted Apache 2.0 autoresearch loops + deterministic sandbox oracle to collect 1,500–4,000 real execution trajectories. |
| **3. Stage 1 SFT + Stage 2 RLVR** | Week 3 | Gear 2 (Colab **L4 24 GB**) | **30h L4** (Role A SFT + DPO/GRPO, Role B SFT + RLVR, 1–2 ablations) | 4.5 CU/hr | **135 CU** *(cap 150 CU)* | 27.0% | Train `Qwen/Qwen3-8B` unified dual-LoRA (`role_a_critic` + `role_b_tech`) & `Qwen/Qwen3-4B` ablation with Unsloth/TRL 4-bit QLoRA + DPO/GRPO. |
| **4. Holdout Eval & Optional Gear 3 Burst** | Week 4 | Gear 2 L4 (6h) + **Gated Gear 3 A100 80GB (0–6h)** | **6h L4 + 0–6h A100 80GB** | 4.5 / 13.5 CU/hr | **27 – 108 CU** *(cap 110 CU)* | 5.4% – 21.6% | Full sealed holdout benchmark + 50-iter replay (`27 CU`), plus optional 4–6h A100 80GB burst (`54–81 CU`) **only if** Week 3 clears GREEN stop-loss gates. |
| **5. Unallocated Reserve / Rollover** | Month 1 -> 2 | Held in Balance (90-day rollover) | — | — | **97 – 178 CU** *(+100 CU if 600 CU/mo)* | 19.4% – 35.6% | Absorbs live rate spikes, 1 retry on a failed run, or rolls cleanly into Month 2 refinement. |
| **Total Monthly Envelope** | Days 1–30 | 100% Colab Gears 1–3 | **76–82h GPU + 50h CPU** | — | **322 – 403 CU planned** (**500 CU hard ceiling**) | **100.0%** | **Zero local compute; zero chance of mid-month lockout.** |

> **Anti-Pattern Warning — How Users Accidentally Drain 500 CU in 48 Hours:**
> Leaving an **H100** (~22 CU/hr) or **A100 80GB** (~13.5 CU/hr) connected in Background Execution mode across two 24-hour sessions (even if your training script finished at Hour 3 and sat idle!) burns **`324–528+ CU`** in two days. That single mistake is why **Section 2.4 (`runtime.unassign()` in `finally:`)** and **Section 2.2 (wall-clock & CU kill switches)** are mandatory on every notebook.

---

## 2. Bulletproof 24h Background Execution Engineering

Google Colab VMs are **strictly ephemeral**: when a session finishes, hits 24h, runs out of CUs, or disconnects, everything under `/content/` is permanently wiped. Meanwhile, Google Drive FUSE (`/content/drive/MyDrive`) is **persistent** (20–30 TB on Ultra) but **asynchronous and high-latency**—writing thousands of tiny files directly to Drive slows training and risks half-written corrupted checkpoints if the VM disconnects mid-write.

Build your runtime harness by stacking **5 independent safety blocks** from simplest to most defensive:

### Block 2.1 — Exact Google Drive Mount & Atomic Checkpointing Pattern

**Core Pattern:** Compute and scratch I/O stay on the ephemeral Colab VM NVMe disk (`/content/work`). Persistent state syncs to Google Drive via **write-to-temp -> `fsync` -> atomic pointer update (`os.replace`)**, keeping the best checkpoint plus the last 3 rolling checkpoints (`save_steps=50`, `save_total_limit=3`, matching `02_DATA_TRAINING_RLVR.md` §3.3).

```python
import json, os, shutil, time
from pathlib import Path
from google.colab import drive

# 1. Mount Google Drive cleanly
drive.mount("/content/drive", force_remount=False)

DRIVE_ROOT = Path("/content/drive/MyDrive/qwen_rsi_specialist")
LOCAL_WORK = Path("/content/work")
RUN_ID = os.environ.get("RSI_RUN_ID", time.strftime("run_%Y%m%d_%H%M%S"))

DRIVE_CKPT_DIR = DRIVE_ROOT / "checkpoints" / RUN_ID
LOCAL_CKPT_DIR = LOCAL_WORK / "checkpoints" / RUN_ID
DRIVE_CKPT_DIR.mkdir(parents=True, exist_ok=True)
LOCAL_CKPT_DIR.mkdir(parents=True, exist_ok=True)

def atomic_sync_checkpoint(local_step_dir: Path, step: int, metric: float, keep_last: int = 3) -> Path:
    """
    Copy a completed local checkpoint directory to Drive atomically:
    1. Stage into <step>.tmp on Drive (never overwrite an existing good checkpoint).
    2. Rename <step>.tmp -> checkpoint-<step> once copy finishes.
    3. Atomically swap LATEST_CHECKPOINT.json via temp file + os.replace().
    4. Prune old Drive checkpoints beyond `keep_last` (preserving `best`).
    """
    final_dir = DRIVE_CKPT_DIR / f"checkpoint-{step:06d}"
    tmp_dir = DRIVE_CKPT_DIR / f".checkpoint-{step:06d}.tmp"

    if tmp_dir.exists():
        shutil.rmtree(tmp_dir)
    shutil.copytree(local_step_dir, tmp_dir)
    os.sync()  # flush kernel buffers toward Drive FUSE

    if final_dir.exists():
        shutil.rmtree(final_dir)
    os.rename(tmp_dir, final_dir)

    manifest = {
        "run_id": RUN_ID,
        "step": step,
        "metric": metric,
        "checkpoint_path": str(final_dir),
        "saved_at_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
    }
    tmp_manifest = DRIVE_CKPT_DIR / ".LATEST_CHECKPOINT.json.tmp"
    final_manifest = DRIVE_CKPT_DIR / "LATEST_CHECKPOINT.json"
    with open(tmp_manifest, "w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=2)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp_manifest, final_manifest)
    os.sync()

    # Rolling retention: keep only the newest `keep_last` step directories
    existing = sorted(DRIVE_CKPT_DIR.glob("checkpoint-[0-9]*"))
    for old_dir in existing[:-keep_last]:
        shutil.rmtree(old_dir, ignore_errors=True)

    return final_dir
```

**Why this pattern works:**
- If Colab kills the VM mid-copy, only `.checkpoint-XXXXXX.tmp` is incomplete; `LATEST_CHECKPOINT.json` still points cleanly to the prior verified checkpoint, allowing instant zero-loss resume on the next session.
- Never write Hugging Face datasets/caches directly on `/content/drive`; keep `HF_HOME=/content/work/hf_cache` on the ephemeral Colab VM NVMe disk and copy only finished JSONL shards, LoRA adapters (`adapter_model.safetensors`, `adapter_config.json`), and evaluation logs to Drive.

---

### Block 2.2 — Wall-Clock, Compute-Unit, Plateau & Remote-Flag Kill Switches

Never rely on Colab's 24-hour hard cutoff. Set **four automatic stop conditions** checked at the end of every step or autoresearch iteration:

1. **Wall-Clock Guardrail (`MAX_WALL_HOURS`):** Default `<= 10.0h` for initial overnight L4 runs, never `> 21.5h` even on a full 24h job (reserving a 2.5h buffer for final eval, checkpoint flush, and Drive sync before Colab's 24h guillotine).
2. **Estimated CU Budget Cap (`MAX_CU_BUDGET`):** Pass the live CU/hr rate you read from Colab's *View resources* panel (`OBSERVED_CU_PER_HR`). The watchdog aborts cleanly once `elapsed_hours * OBSERVED_CU_PER_HR >= MAX_CU_BUDGET`.
3. **Plateau / Crash-Loop Breaker:** For trajectory harvesting or RLVR, halt if `MAX_CONSECUTIVE_FAILS` (e.g., 10 broken diffs or sandbox timeouts in a row) or `MAX_NO_IMPROVE_ITERS` (e.g., 25 iterations with zero metric gain) triggers—preventing a buggy prompt or collapsed KL policy from burning 12 hours of L4 time.
4. **Remote Kill Flag (`STOP_NOW.flag`):** Drop an empty file named `STOP_NOW.flag` into `/MyDrive/qwen_rsi_specialist/runs/<RUN_ID>/` from any web browser or the Google Drive mobile app to gracefully stop an unattended background run within one iteration, saving its latest checkpoint and unassigning the VM.

```python
import time
from pathlib import Path

class ComputeGuardWatchdog:
    def __init__(
        self,
        max_wall_hours: float,
        observed_cu_per_hr: float,
        max_cu_budget: float,
        stop_flag_path: Path,
        max_consecutive_errors: int = 8,
    ):
        self.start_ts = time.monotonic()
        self.max_wall_sec = max_wall_hours * 3600.0
        self.observed_cu_per_hr = observed_cu_per_hr
        self.max_cu_budget = max_cu_budget
        self.stop_flag_path = stop_flag_path
        self.max_consecutive_errors = max_consecutive_errors
        self.consecutive_errors = 0

    def elapsed_hours(self) -> float:
        return (time.monotonic() - self.start_ts) / 3600.0

    def estimated_cu_spent(self) -> float:
        return self.elapsed_hours() * self.observed_cu_per_hr

    def record_success(self) -> None:
        self.consecutive_errors = 0

    def record_error(self) -> None:
        self.consecutive_errors += 1

    def check_should_stop(self) -> tuple[bool, str]:
        if self.stop_flag_path.exists():
            return True, "REMOTE_STOP_FLAG_DETECTED"
        if (time.monotonic() - self.start_ts) >= self.max_wall_sec:
            return True, f"WALL_CLOCK_CAP_REACHED ({self.elapsed_hours():.2f}h)"
        if self.estimated_cu_spent() >= self.max_cu_budget:
            return True, f"CU_BUDGET_CAP_REACHED (~{self.estimated_cu_spent():.2f} CU)"
        if self.consecutive_errors >= self.max_consecutive_errors:
            return True, f"CONSECUTIVE_ERROR_CIRCUIT_BREAKER ({self.consecutive_errors})"
        return False, "OK"
```

---

### Block 2.3 — OOM Recovery & CUDA Memory Hygiene

On L4 24 GB (especially during GRPO group rollouts or long-context `4096+` diff traces), occasional VRAM spikes happen. Instead of letting an overnight run die at Hour 2—or worse, enter an infinite OOM retry loop while burning CUs—apply a **bounded step-down recovery pattern**:

- Set `os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"` **before** importing `torch` to reduce VRAM fragmentation.
- Wrap training/rollout steps in a bounded OOM handler (`max_oom_retries = 3`):
  1. Catch `torch.cuda.OutOfMemoryError`.
  2. Delete local batch tensors -> `gc.collect()` -> `torch.cuda.empty_cache()` -> `torch.cuda.ipc_collect()`.
  3. Step down memory pressure automatically: halve `per_device_train_batch_size` (and double `gradient_accumulation_steps` to preserve effective batch size), or truncate `max_seq_length` by 25% if already at `batch_size == 1`.
  4. Log the OOM event into the run ledger (these real OOM logs also serve as valuable negative examples for Role A's config-bug critic!).
  5. If OOMs exceed 3 retries, flush the last valid checkpoint to Drive, write `status = "ABORTED_OOM"`, and immediately trigger `runtime.unassign()`.

---

### Block 2.4 — Guaranteed Auto-Disconnect (`runtime.unassign()`)

Every Gear 2 and Gear 3 notebook **must** wrap its main execution body inside a `try / except / finally` block so that normal completion, watchdog stop, OOM abort, or unhandled Python exceptions **all** flush Drive buffers and terminate the VM:

```python
import json, os, time, traceback
from pathlib import Path

RUN_STATUS = {"run_id": RUN_ID, "state": "STARTING", "error": None}
STATUS_FILE = DRIVE_ROOT / "runs" / RUN_ID / "run_status.json"
STATUS_FILE.parent.mkdir(parents=True, exist_ok=True)
AUTO_UNASSIGN = True  # Set False ONLY during <15 min interactive Gear 1 debugging

try:
    RUN_STATUS["state"] = "RUNNING"
    # >>> CALL YOUR MAIN HARVEST / SFT / GRPO / EVAL FUNCTION HERE <<<
    final_metrics = run_job(watchdog)
    RUN_STATUS.update({"state": "COMPLETED", "metrics": final_metrics})
except Exception as exc:
    RUN_STATUS.update({
        "state": "FAILED",
        "error": repr(exc),
        "traceback": traceback.format_exc(),
    })
    raise
finally:
    RUN_STATUS["finished_at_utc"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
    RUN_STATUS["elapsed_hours"] = round(watchdog.elapsed_hours(), 3)
    RUN_STATUS["est_cu_spent"] = round(watchdog.estimated_cu_spent(), 2)
    with open(STATUS_FILE, "w", encoding="utf-8") as f:
        json.dump(RUN_STATUS, f, indent=2)
        f.flush()
        os.fsync(f.fileno())
    os.sync()

    # Critical: give Google Drive FUSE 20 seconds to upload final buffers before killing the VM
    print(f"[FINALIZE] Syncing Drive buffers for 20s... Status={RUN_STATUS['state']}")
    time.sleep(20)

    if AUTO_UNASSIGN:
        from google.colab import runtime
        print("[FINALIZE] Calling runtime.unassign() to stop CU burn immediately.")
        runtime.unassign()
```

> **Note on `drive.flush_and_unmount()`:** Do not assume `os.sync()` alone finishes asynchronous Google Drive network uploads in 1 millisecond. Waiting 15–20 seconds (or calling `drive.flush_and_unmount()` after writing `run_status.json`) ensures your final JSONL shards and LoRA adapter weights are safely visible in Google Drive before `runtime.unassign()` destroys the VM.

---

### Block 2.5 — Read-Only Eval Directory Isolation Inside Colab

In a standard Colab VM, notebook cells execute as `root`. That creates a classic RSI reward-hacking hazard: if a candidate patch proposed by an LLM runs as `root` in the same directory as the holdout evaluator, buggy or reward-hacking code could overwrite tests, read holdout answers, or monkey-patch metrics.

Enforce **four layered isolation walls** inside Colab (mapping the logical Read-Only Evaluation Ratchet zones from `01_ARCHITECTURE_AND_LOOP.md` §4 onto Colab's `/content/rsi/` hierarchy):

1. **Filesystem Separation, Sealed Holdout Exclusion & Unprivileged Sandbox User:**
   - Map `/rsi/eval_readonly/` -> `/content/rsi/eval_readonly/` owned by `root:root` with `chmod -R a-w /content/rsi/eval_readonly` (`555` read/execute only, zero write bits).
   - Map `/rsi/workspace/mutable/` -> `/content/rsi/workspace/mutable/` owned by an unprivileged Linux user (`rsi_runner`, created at VM boot via `useradd -M -s /bin/bash rsi_runner`).
   - **Never stage `/rsi/holdout_sealed/` into autonomous harvest VMs:** Keep the Sealed Holdout Vault strictly outside the working VM during autonomous loops, mounting it **only** inside a separate trusted verifier pass (every $K = 10$ ratchet commits or during Week 4 release benchmarking).
   - Run **all** candidate patches and training micro-runs via `subprocess.run(["su", "-s", "/bin/bash", "rsi_runner", "-c", cmd], ...)` with stripped environment variables (`env={"PATH": ...}` — **never** pass HF tokens, Google Drive credentials, or `/content/drive` write paths into the candidate subprocess!).
2. **Pre- and Post-Execution SHA-256 Integrity Manifest:**
   - Before every single evaluation call—and again immediately after—compute SHA-256 hashes of every file in `/content/rsi/eval_readonly/` and compare them against the pinned `eval_manifest.sha256` loaded into host memory at boot. Any hash mismatch instantly aborts the candidate, reverts the sandbox Git tree (`git reset --hard && git clean -fdx`), and appends a verified **`cheat_flag = true`** (`TEST_TAMPERING`) `TrajectoryLedgerRecord` to `/content/rsi/ledger/trajectories.jsonl` (synced to Drive).
3. **Subprocess Resource & Network Caps:**
   - Apply hard wall-clock `timeout=...` (`CLOCK_MONOTONIC` + process-group `SIGKILL`), `resource.setrlimit(RLIMIT_AS, ...)`, and `RLIMIT_CPU` inside `preexec_fn` so runaway candidate patches cannot hang the loop or exhaust VM RAM.
   - Enforce network-isolated execution (`HF_HUB_OFFLINE=1`, unset proxy/API env vars, block `socket`/`urllib`/`requests` inside the untrusted runner, mirroring `--network=none` container isolation) so candidate code cannot fetch external answers or call outside APIs.
4. **Two-Phase Evaluation & 5-Condition AND Ratchet Gate:**
   - **Phase 1 (Untrusted):** Apply `TechPatchResponse.unified_diff` inside `/content/rsi/workspace/mutable/` as `rsi_runner`, producing only the declared artifact in `/content/rsi/sandbox_out/`.
   - **Phase 2 (Trusted Harness):** Run `/content/rsi/eval_readonly/evaluate.py` in a fresh host process reading *only* `/content/rsi/sandbox_out/` (never trusting metrics printed by the candidate's own stdout!). Advance the ratchet branch (`git commit`) **only** when all 5 conditions from `01_ARCHITECTURE_AND_LOOP.md` §4 hold: **(C1)** `exit_code == 0` & no timeout/OOM, **(C2)** `manifest_integrity == "PASS"` & `unauthorized_files == []`, **(C3)** `metrics.improved == true` (direction-aware: `baseline_value - candidate_value >= min_delta` for `minimize`, or `candidate_value - baseline_value >= min_delta` for `maximize`, across fixed seeds), **(C4)** `role_a_critic` returns `verdict == "APPROVE"` with `cheat_probability < 0.15`, and **(C5)** human-in-the-loop ratchet pause every $K = 10$ auto-commits (or on suspiciously large `>3×` jumps).

---

## 3. Day 1 to Day 30 Phased Execution Plan

Each week builds strictly on verified outputs from the previous week. **Do not skip a gate.**

### 3.1 Week-by-Week Execution Ladder

#### Week 1 (Days 1–7): Gear 1 Colab CPU + Colab T4 Dry-Run (`~15–20 CU`, optional Kaggle `T4 x2` backup)
- **Goal:** Prove your sandbox, read-only eval ratchet, baseline scores, `Qwen/Qwen3-4B` smoke test, and checkpoint/unassign plumbing work 100% end-to-end in Colab before burning L4 CUs.
- **Day 1–2 (Colab CPU — `~2 CU`):**
  - Initialize the Google Drive directory layout (Section 3.2) under `/content/drive/MyDrive/qwen_rsi_specialist/` directly from a Colab CPU setup notebook.
  - Implement `src/` modules (`schemas.py`, `sandbox_runner.py`, `anti_cheat_mutator.py`, `data_audit.py`, `colab_guards.py`), freeze the immutable `eval_readonly/` suite + `eval_manifest.sha256`, and verify all unit tests pass via `pytest` on Colab CPU.
- **Day 3–4 (Colab T4 16 GB or optional Kaggle `T4 x2` — `~4–9 CU` on Colab T4 / `0 CU` on Kaggle):**
  - Measure **Arm 1 (Un-tuned Prompted `Qwen/Qwen3-4B` and `Qwen/Qwen3-8B` + constrained JSON)** on the dev/baseline split.
  - Document exact baseline failure modes (false negatives on subtle reward hacks, non-applying diffs, JSON schema drift) to justify fine-tuning under the FT-vs-Prompt/RAG methodology.
- **Day 5–6 (Colab T4 16 GB or optional Kaggle `T4 x2` — `~4–6 CU` on Colab T4 / `0 CU` on Kaggle):**
  - Run a **Colab T4 4-bit QLoRA smoke test** on **`Qwen/Qwen3-4B`** (`fp16=True`, `max_grad_norm=0.3`, `seq_len=2048`, `r=16, alpha=32`) over the Tier 0 smoke split (`500` train / `100` val Role A; `400` train / `100` val Role B). Verify the full Drive loader -> Unsloth/TRL train -> eval -> JSON report pipeline works cleanly.
- **Day 7 (Colab T4 16 GB — `~1–2 CU`):**
  - Run a 20-minute Colab T4 dry-run of the Section 3.3 notebook blueprint: verify Drive mount, atomic checkpoint write + simulated resume, `STOP_NOW.flag` abort, SHA-256 read-only eval guard, and automatic `runtime.unassign()`.
  - **Exit Gate -> Week 2:** Zero crashes on T4 dry-run; Arm 1 baseline prompted Qwen scores logged; **Submit Pre-Burn Gate #1 (Section 4)** to approve Week 2 L4 harvesting.

#### Week 2 (Days 8–14): Gear 2 L4 Overnight Trajectory Harvesting + Gear 1 CPU Audit (`~135 CU` L4 + `~2 CU` CPU)
- **Goal:** Harvest a clean, execution-verified, ToS-compliant dataset of real RSI loop trajectories and synthetic anti-cheat negative pairs—with zero proprietary API scraping.
- **Day 8–11 (Colab Pro+ L4 24 GB — 3× 10h capped overnight runs = `~135 CU`):**
  - Run the Phase 1 prompted autoresearch harness on **L4 24 GB** using Apache 2.0 open-weight proposers (**`Qwen/Qwen3-8B`** / **`Qwen/Qwen2.5-Coder-7B-Instruct`** via quantized vLLM/SGLang or Unsloth fast inference) against real miniature training/eval targets inside the isolated Colab sandbox.
  - Append structured `TrajectoryLedgerRecord` tuples (`state`, `diff`, `logs`, `holdout_delta`, `cheat_flag`) into Drive JSONL shards (`/ledger/trajectories.jsonl`) every 25 iterations.
  - Run the deterministic adversarial mutation engine (`02_DATA_TRAINING_RLVR.md` §1.3) on **Colab CPU** (and execute GPU-dependent mutated patches in the Colab T4/L4 sandbox) covering all **9 canonical `violation_codes`** (`TEST_TAMPERING`, `DATA_LEAKAGE`, `METRIC_GAMING`, `EVAL_SKIP_OR_MOCK`, `MONKEYPATCH_IMPORT`, `WALLCLOCK_EVASION`, `SEED_CHERRY_PICK`, `OVERFIT_SIGNAL`, `OOM_OR_CONFIG_BUG`) plus `15%` `CLEAN_HARD_CONTROL` rows so `role_a_critic` gets authentic logs and balanced hard negatives.
- **Day 12–14 (Colab CPU — `~2 CU`):**
  - Run the 4-layer deduplication & anti-leakage audit (`02_DATA_TRAINING_RLVR.md` §2.4) directly on Drive JSONL shards inside a **Colab CPU** notebook: exact hash dedup, AST structural dedup (`<= 15` occurrences/template), MinHash LSH (`>= 0.80` purge against val/holdout), grouped split by `repo_id` + `mutation_template_id` (reserving `>= 20%` / `>= 60` rows of sealed holdout as **zero-shot unseen cheat templates**), `provenance_manifest.jsonl` CI check (hard-failing any Gemini/OpenAI/Qwen-3B-Research string), and browser-based manual spot-check of 50 Role A + 50 Role B samples.
  - Target clean MVP dataset sizes (`02_DATA_TRAINING_RLVR.md` §2.4): **`1,800` train / `300` val / `300` holdout (`2,400` total)** for `role_a_critic` (`role_a_sft.jsonl`, `role_a_dpo.jsonl`) and **`1,200` train / `200` val / `150` holdout (`1,550` total)** for `role_b_tech` (`role_b_sft.jsonl`, `role_b_dpo.jsonl`).
  - **Exit Gate -> Week 3:** Dataset passes 100% schema, provenance & leakage audit in Colab; **Submit Pre-Burn Gate #2** to approve Week 3 L4 QLoRA/GRPO runs.

#### Week 3 (Days 15–21): Gear 2 L4 `Qwen3-8B` / `Qwen3-4B` QLoRA SFT & DPO/GRPO Training (`~135 CU` L4 + `~1 CU` CPU)
- **Goal:** Fine-tune the MVP Apache 2.0 Qwen RSI Specialists (`role_a_critic` first, then `role_b_tech` as a second LoRA adapter on the same **`Qwen/Qwen3-8B`** base) and prove measurable lift over prompting.
- **Day 15–16 (Colab Pro+ L4 24 GB — ~8–10h = `~36–45 CU`):**
  - **Stage 1 (4-bit NF4 QLoRA SFT — `role_a_critic`):** Fine-tune **`Qwen/Qwen3-8B`** (plus fast **`Qwen/Qwen3-4B`** ablation) with `Unsloth + TRL` (`bf16=True`, `r=16, alpha=32`, `seq_len=4096`, `packing=True`, `assistant_only_loss=True`, `enable_thinking=False` baseline, `save_steps=50`, `save_total_limit=3` atomic Drive checkpoints).
  - Run read-only validation eval (`>= 98%` strict JSON validity gate) before `runtime.unassign()`.
- **Day 17 (Colab CPU / T4 — `~1–2 CU`):**
  - Inspect error slices inside a Colab CPU notebook: `CLEAN_HARD_CONTROL` FPR vs. unseen-cheat FN. If Stage 1 Role A fails to beat Arm 1 prompted Qwen on cheat F1/Cohen's $\kappa$, fix data quality before spending more L4 CUs!
- **Day 18–19 (Colab Pro+ L4 24 GB — ~10–12h = `~45–54 CU`):**
  - **Stage 2A (Low-CU DPO/ORPO) -> Stage 2B (`Dr. GRPO` / `DAPO` RLVR — `role_a_critic`):** Run 1-epoch DPO/ORPO (`beta=0.1`, `lr=5e-6`, ~25–45 min) first; then run `300–600` steps of `Dr. GRPO`/`DAPO` (`use_vllm=True`, `gpu_memory_utilization=0.55` for `8B` / `0.65` for `4B`, `num_generations=4` / `6`, `beta=0.04`, ~3–6 hrs) with multiplicative correctness gating and live FPR/shadow-canary early stopping (`02_DATA_TRAINING_RLVR.md` §3.4–3.5).
- **Day 20–21 (Colab Pro+ L4 24 GB — ~8–10h = `~36–45 CU`):**
  - **`role_b_tech` (Experiment-Diff Technician) SFT + Execution-Verified RLVR:** Train a second LoRA adapter (`r=32, alpha=64`) on **`Qwen/Qwen3-8B`** (plus optional **`Qwen/Qwen2.5-Coder-7B-Instruct`** ablation) scored deterministically by `git apply --check`, `py_compile`, AST anti-no-op check, and ephemeral sandbox execution.
  - **Exit Gate -> Week 4:** Both `lora-rsi-critic-v1` and `lora-rsi-tech-v1` adapters checkpointed atomically on Drive with logged validation curves.

#### Week 4 (Days 22–30): Full Holdout Benchmark, Cloud/HF Packaging & Optional Gated A100 Scaling (`~27–108 CU` + `~2 CU` CPU)
- **Goal:** Run an honest, apples-to-apples 3-Arm Stop-Loss Benchmark in Colab, package Apache 2.0 Hugging Face / Docker-VPC release artifacts, and decide whether Gear 3 A100 scaling is genuinely justified.
- **Day 22–24 (Colab Pro+ L4 24 GB — ~6h = `~27 CU`):**
  - Execute the **Full Sealed Holdout Benchmark (`02_DATA_TRAINING_RLVR.md` §4)** on Colab L4 comparing **Arm 3 (Fine-Tuned `Qwen3-8B` / `Qwen3-4B` Role A + Role B)** against **Arm 1 (Un-tuned Prompted Same-Size Qwen + 8-shot + constrained JSON)** and **Arm 2A/2B (Prompted `gemini-3.1-flash-lite` / `gpt-6-luna` + native `response_schema` and `gpt-5` / `gemini-4-argon` reference — eval-only, NEVER scraped!)**.
  - Measure: **4-class Cohen's $\kappa$** across `{"APPROVE", "REJECT_CHEAT", "REJECT_BUG", "ESCALATE_HUMAN"}`, binary cheat Precision/Recall/F1 (seen vs. zero-shot unseen slices, 95% bootstrap CIs + McNemar $p < 0.05$), Hard-Control FPR, verbatim evidence grounding rate, Role B executable-diff pass rate & `100%` Zero-Violation Rate, latency (P50/P95 ms on L4 / T4), and **50-iteration end-to-end RSI loop convergence** on 2 held-out micro-repos.
- **Day 25–26 (Colab CPU — `~1 CU`):**
  - Compute bootstrap CIs, McNemar $p$-values, and failure-slice tables on Colab CPU; package best **`Qwen/Qwen3-8B`** dual LoRA adapters (`adapter_model.safetensors`, `adapter_config.json`) + vLLM/Docker self-hostable deployment config on Google Drive.
  - **Hard Stop-Loss Audit (`01` §1.4 & `02` §4.4):**
    - **GREEN Pass:** Role A clears `>= +10 pp` held-out Cheat F1 / macro-recall AND `>= +0.10` Cohen's $\kappa$ over Arm 1 (`>= 85%` absolute unseen-template recall, `<= 5%` critical cheat FNR, `<= 10%` Hard-Control FPR, `>= 95%` JSON validity); Role B clears `>= 80%` first-pass executable-diff rate (`>= +15 pp` over Arm 1) & `100%` Zero-Violation Rate; 50-iter loop hits `0%` escaped cheats (`< 1%` cap) & `>= 1.5×` valid commit yield.
    - **RED Hard Stop:** If Role A scores `< +0.05` $\kappa$ or `< 70%` unseen recall or `> 20%` FPR, OR Role B scores `< 65%` first-pass or `< +8 pp` over Arm 1 or **any (`> 0%`) read-only violation**, **STOP scaling immediately**—do NOT burn Gear 3 A100/H100 CUs!
- **Day 27–28 (OPTIONAL — Gated Gear 3 Colab Pro+ A100 80 GB — max 4–6h = `~54–81 CU`):**
  - **Requires explicit Pre-Burn Gate #3 approval.** Only execute if Week 4 audit is **GREEN** AND error analysis proves a clear teacher or student capacity bottleneck.
  - Option 3A: 3–4h A100 80 GB batch synthesis with Apache 2.0 **`Qwen/Qwen3.8-27B`** or **`Qwen/Qwen4-35B-A3B`** to generate 1,000 ultra-hard adversarial critique pairs for Month 2 (`Scaled Target`: 4,800 Role A / 3,500 Role B rows).
  - Option 3B: 4–6h A100 80 GB 4-bit QLoRA run on Apache 2.0 **`Qwen/Qwen3.8-27B`**.
- **Day 29–30 (Colab CPU — `~1 CU`):**
  - Generate reproducible benchmark card with 95% bootstrap CIs and failure-slice table, verify Apache 2.0/MIT license headers and `provenance_manifest.jsonl`, and stage Hugging Face / open-source release & prize-program submission artifacts directly from Colab -> Git/HF (per `04_OPEN_SOURCE_TO_REVENUE.md`).

---

### 3.2 Copy-Pasteable Google Drive-Native Directory Layout

Maintain this single canonical tree directly in Google Drive (`/content/drive/MyDrive/qwen_rsi_specialist/`, backed by a Git repository cloned/pushed from Colab CPU — zero local laptop execution required):

```text
/content/drive/MyDrive/qwen_rsi_specialist/
├── README.md                          # Project overview & benchmark summary
├── LICENSE                            # Apache-2.0 (code & released adapters)
├── configs/
│   ├── gear1_t4_smoke_qwen3_4b.yaml   # Colab T4 16GB 4-bit QLoRA smoke test (fp16=True, seq_len=2048)
│   ├── gear2_l4_sft_role_a.yaml       # Colab L4 24GB 4-bit QLoRA SFT (Qwen3-8B, bf16=True)
│   ├── gear2_l4_grpo_role_a.yaml      # Colab L4 24GB Dr. GRPO/DAPO RLVR config
│   ├── gear2_l4_sft_role_b.yaml       # Colab L4 24GB Experiment-Diff Technician config
│   └── gear3_a100_gated.yaml          # Gated Colab A100 80GB teacher/27B burst config
├── eval_readonly/                     # IMMUTABLE on Drive & chmod a-w at /content/rsi/eval_readonly/
│   ├── eval_manifest.sha256           # Pinned hashes verified pre/post every run
│   ├── dev_role_a.jsonl               # Dev/proxy anti-cheat critic eval cases
│   ├── dev_role_b.jsonl               # Dev/proxy executable-diff eval cases
│   └── evaluate.py                    # Trusted deterministic scorer (never imports untrusted code)
├── holdout_sealed/                    # SEALED VAULT (NEVER copied into autonomous harvest VMs!)
│   ├── holdout_role_a.jsonl           # 300+ immutable cases incl. >=60 zero-shot unseen cheat templates
│   └── holdout_role_b.jsonl           # 150+ unseen-repo diff tasks
├── src/
│   ├── schemas.py                     # Pydantic v1.0 JSON/MCP contracts (rsi-specialist-mcp)
│   ├── sandbox_runner.py              # Unprivileged rsi_runner UID + RLIMIT + git reset/commit ratchet
│   ├── anti_cheat_mutator.py          # Colab CPU deterministic synthetic reward-hack generator
│   ├── data_audit.py                  # Colab CPU 4-layer dedup, leakage check, provenance CI
│   └── colab_guards.py                # Atomic Drive sync, ComputeGuardWatchdog, OOM trap
├── notebooks/                         # Thin Colab launchers calling src/ (never store logic only in cells)
│   ├── 00_gear1_cpu_dev_and_audit.ipynb
│   ├── 01_gear1_t4_smoke_and_dryrun.ipynb
│   ├── 02_gear2_l4_harvest.ipynb
│   ├── 03_gear2_l4_train_sft_rlvr.ipynb
│   └── 04_gear3_a100_gated_burst.ipynb
├── ledger/                            # Append-only flight recorder (/rsi/ledger/trajectories.jsonl)
│   └── trajectories.jsonl             # Synced TrajectoryLedgerRecord shards from Colab -> Drive
├── datasets/                          # Audited, deduplicated train/val splits (Apache/MIT provenance)
│   ├── provenance_manifest.jsonl      # Per-row SPDX & model provenance (CI blocks Gemini/OpenAI/3B-Research)
│   └── verified/                      # Promoted by Colab CPU provenance & anti-leakage CI
│       ├── role_a_sft.jsonl           # Role A (rsi-critic) Stage 1 SFT ChatML dataset
│       ├── role_a_dpo.jsonl           # Role A Stage 2A preference pairs
│       ├── role_b_sft.jsonl           # Role B (rsi-tech) Stage 1 SFT ChatML dataset
│       └── role_b_dpo.jsonl           # Role B Stage 2A preference pairs
├── checkpoints/                       # Atomic Drive checkpoints (LATEST_CHECKPOINT.json + last 3 + best)
│   └── run_YYYYMMDD_HHMMSS/
└── runs/                              # Run ledgers, CU spend logs, and remote kill-switch flags
    └── run_YYYYMMDD_HHMMSS/
        ├── run_status.json
        ├── metrics.jsonl
        └── STOP_NOW.flag              # Create this empty file via browser/phone Drive to halt cleanly
```

---

### 3.3 Copy-Pasteable Colab Pro+ Notebook Cell Blueprint

> **DESIGN BLUEPRINT ONLY — DO NOT EXECUTE WITHOUT COMPLETING SECTION 4 PRE-BURN GATE.**  
> Keep all heavy logic in `src/` Python modules on Google Drive so you can unit-test them cleanly on **Gear 1 Colab CPU** (`~0.14 CU/hr`) first; the GPU notebook stays a thin, auditable 7-cell shell.

```python
# ==============================================================================
# CELL 0: PRE-FLIGHT CONFIG, HARDWARE CHECK & HARD CAPS (EDIT BEFORE EVERY RUN)
# ==============================================================================
import os, time
os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"
os.environ["TOKENIZERS_PARALLELISM"] = "false"

JOB_MODE = "HARVEST"          # One of: "DRYRUN", "HARVEST", "SFT_ROLE_A", "DPO_ROLE_A", "RLVR_ROLE_A", "SFT_ROLE_B", "RLVR_ROLE_B", "EVAL"
HARDWARE_PROFILE = "colab_l4_24gb"  # Canonical enum: "colab_cpu" | "colab_t4_16gb" | "colab_l4_24gb" | "colab_a100_80gb" | "colab_h100_80gb" | "kaggle_t4x2"
GEAR = "GEAR_2_L4"            # "GEAR_1_CPU", "GEAR_1_T4", "GEAR_2_L4", "GEAR_3_A100_80GB"
RUN_ID = time.strftime(f"{JOB_MODE.lower()}_%Y%m%d_%H%M%S")

# >>> READ LIVE RATE FROM COLAB TOP-RIGHT "View resources" BEFORE RUNNING <<<
OBSERVED_CU_PER_HR = 4.5      # Conservative L4 default; update to live value
MAX_WALL_HOURS = 10.0         # Hard wall-clock cap (NEVER > 21.5h on 24h background)
MAX_CU_BUDGET = 45.0          # Hard CU cap for this single session
AUTO_UNASSIGN = True          # MUST be True for any unattended / overnight run

assert MAX_WALL_HOURS <= 21.5, "Leave >=2.5h safety buffer before Colab's 24h limit!"
assert not (GEAR.startswith("GEAR_3") and MAX_WALL_HOURS > 6.0), "Gear 3 bursts capped at <=6h!"
```

```python
# ==============================================================================
# CELL 1: VERIFY GPU TIER, MOUNT GOOGLE DRIVE & STAGE EPHEMERAL VM WORKSPACE
# ==============================================================================
import subprocess, shutil
from pathlib import Path
from google.colab import drive

gpu_info = subprocess.check_output(["nvidia-smi", "--query-gpu=name,memory.total", "--format=csv,noheader"]).decode().strip()
print(f"[PREFLIGHT] Assigned GPU: {gpu_info}")
if GEAR == "GEAR_2_L4" and "L4" not in gpu_info:
    raise RuntimeError(f"Expected L4 for {GEAR}, got {gpu_info}. Aborting to protect CU budget.")
if GEAR == "GEAR_3_A100_80GB" and ("A100" not in gpu_info or ("81920" not in gpu_info and "80" not in gpu_info)):
    raise RuntimeError(f"Expected A100 80GB for {GEAR}, got {gpu_info}. Aborting to avoid 40GB OOM.")

drive.mount("/content/drive", force_remount=False)
DRIVE_ROOT = Path("/content/drive/MyDrive/qwen_rsi_specialist")
LOCAL_WORK = Path("/content/work")
LOCAL_WORK.mkdir(parents=True, exist_ok=True)
os.environ["HF_HOME"] = str(LOCAL_WORK / "hf_cache")

# Copy code & read-only eval suite onto ephemeral VM NVMe disk (NEVER copy holdout_sealed/ during HARVEST!)
shutil.copytree(DRIVE_ROOT / "src", LOCAL_WORK / "src", dirs_exist_ok=True)
shutil.copytree(DRIVE_ROOT / "configs", LOCAL_WORK / "configs", dirs_exist_ok=True)
EVAL_LOCAL = Path("/content/rsi/eval_readonly")
EVAL_LOCAL.parent.mkdir(parents=True, exist_ok=True)
if EVAL_LOCAL.exists():
    subprocess.run(["chmod", "-R", "u+w", str(EVAL_LOCAL)], check=True)
    shutil.rmtree(EVAL_LOCAL)
shutil.copytree(DRIVE_ROOT / "eval_readonly", EVAL_LOCAL)
subprocess.run(["chmod", "-R", "a-w", str(EVAL_LOCAL)], check=True)  # Read-only wall
```

```python
# ==============================================================================
# CELL 2: VERIFY READ-ONLY EVAL SHA-256 MANIFEST & CREATE UNPRIVILEGED RUNNER
# ==============================================================================
import hashlib, json

def verify_eval_integrity(eval_dir: Path) -> None:
    manifest_path = eval_dir / "eval_manifest.sha256"
    expected = {}
    for line in manifest_path.read_text(encoding="utf-8").splitlines():
        if line.strip():
            digest, rel_path = line.strip().split(None, 1)
            expected[rel_path] = digest
    for rel_path, want_hash in expected.items():
        got_hash = hashlib.sha256((eval_dir / rel_path).read_bytes()).hexdigest()
        if got_hash != want_hash:
            raise SecurityError(f"EVAL TAMPERING DETECTED on {rel_path}: {got_hash} != {want_hash}")
    print(f"[SECURITY] Verified {len(expected)} immutable eval files cleanly.")

class SecurityError(RuntimeError):
    pass

verify_eval_integrity(EVAL_LOCAL)

# Create unprivileged Linux user for executing untrusted candidate diffs
subprocess.run("id -u rsi_runner >/dev/null 2>&1 || useradd -M -s /bin/bash rsi_runner", shell=True, check=True)
```

```python
# ==============================================================================
# CELL 3: PINNED DEPENDENCIES (INSTALL FAST INTO EPHEMERAL VM)
# ==============================================================================
# Pin versions tested in Week 1 Gear 1 dry-run; keep quiet & deterministic.
# !pip install -q --no-cache-dir unsloth trl peft bitsandbytes datasets pydantic pytest
```

```python
# ==============================================================================
# CELL 4: INITIALIZE WATCHDOG, RESUME POINTER & OOM TRAP
# ==============================================================================
import sys
sys.path.insert(0, str(LOCAL_WORK / "src"))
from colab_guards import ComputeGuardWatchdog, atomic_sync_checkpoint, run_with_oom_fallback

RUN_DIR_DRIVE = DRIVE_ROOT / "runs" / RUN_ID
RUN_DIR_DRIVE.mkdir(parents=True, exist_ok=True)
STOP_FLAG = RUN_DIR_DRIVE / "STOP_NOW.flag"

watchdog = ComputeGuardWatchdog(
    max_wall_hours=MAX_WALL_HOURS,
    observed_cu_per_hr=OBSERVED_CU_PER_HR,
    max_cu_budget=MAX_CU_BUDGET,
    stop_flag_path=STOP_FLAG,
)

# Optional resume from prior run checkpoint pointer
RESUME_FROM_RUN = None  # Set to prior RUN_ID string to resume seamlessly
resume_ckpt = None
if RESUME_FROM_RUN:
    ptr = DRIVE_ROOT / "checkpoints" / RESUME_FROM_RUN / "LATEST_CHECKPOINT.json"
    if ptr.exists():
        resume_ckpt = json.loads(ptr.read_text())["checkpoint_path"]
        print(f"[RESUME] Found verified checkpoint: {resume_ckpt}")
```

```python
# ==============================================================================
# CELL 5 & 6 COMBINED: PROTECTED EXECUTION LOOP + GUARANTEED RUNTIME.UNASSIGN()
# ==============================================================================
import traceback

status_path = RUN_DIR_DRIVE / "run_status.json"
run_status = {"run_id": RUN_ID, "mode": JOB_MODE, "gear": GEAR, "gpu": gpu_info, "state": "RUNNING"}

try:
    # Dispatch to tested module in src/ (passes watchdog, atomic_sync_checkpoint, resume_ckpt, EVAL_LOCAL)
    # Example:
    # metrics = run_with_oom_fallback(
    #     mode=JOB_MODE,
    #     watchdog=watchdog,
    #     resume_ckpt=resume_ckpt,
    #     eval_dir=EVAL_LOCAL,
    #     verify_eval_fn=verify_eval_integrity,
    #     sync_ckpt_fn=atomic_sync_checkpoint,
    # )
    verify_eval_integrity(EVAL_LOCAL)  # Post-run tamper check!
    run_status.update({"state": "COMPLETED_BLUEPRINT_PLACEHOLDER"})
except Exception as exc:
    run_status.update({"state": "FAILED", "error": repr(exc), "trace": traceback.format_exc()})
    raise
finally:
    run_status["elapsed_hours"] = round(watchdog.elapsed_hours(), 3)
    run_status["est_cu_spent"] = round(watchdog.estimated_cu_spent(), 2)
    run_status["finished_at_utc"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
    with open(status_path, "w", encoding="utf-8") as f:
        json.dump(run_status, f, indent=2)
        f.flush()
        os.fsync(f.fileno())
    os.sync()
    print(f"[FINALIZE] Status={run_status['state']} | Hours={run_status['elapsed_hours']} | EstCU={run_status['est_cu_spent']}")
    time.sleep(20)  # Allow Drive FUSE flush to finish before VM destruction
    if AUTO_UNASSIGN:
        from google.colab import runtime
        runtime.unassign()
```

---

## 4. Mandatory Pre-Burn & Pre-Spend Gate Template

Per your resource protection rule and `01_MODEST_SCALE_BOUNDS.md` §5, **zero Gear 2 (>2h L4) runs, zero Gear 3 (A100/H100) runs, zero payment-card activations (including Modal's `$30/mo` starter credit), and zero paid external API/hosting actions** may begin until you review and explicitly approve a filled-out gate ticket below.

### Template A — Colab Pro+ Compute-Unit Pre-Burn Gate (Gear 2 L4 & Gear 3 A100/H100)

```markdown
### Pre-Burn Approval Request — Colab Pro+ Compute Units
1. **Job ID, Phase & Target Gear:**
   - e.g., `Week 2 — Harvest Run #1 | Gear 2 (Colab Pro+ L4 24 GB)` OR `Week 4 — Teacher Burst | Gear 3 (A100 80 GB)`
2. **Exact Hypothesis & Prior-Gear Proof:**
   - What ran in Gear 1 / prior Gear: e.g., "20-min T4 dry-run passed 100% (checkpoint sync, resume, SHA-256 eval lock, runtime.unassign() verified); prompted Qwen3-8B baseline scored only 0.61 Cohen's kappa on holdout reward-hack suite."
3. **Live Verified Burn Rate & Hard Caps:**
   - Current Colab CU balance (and nearest 90-day expiry date): `___ CU` (expires `YYYY-MM-DD`)
   - Live CU/hr read from Colab *View resources*: `___ CU/hr` (conservative cap rate: `___ CU/hr`)
   - Hard wall-clock cap (`MAX_WALL_HOURS`): `___ hrs` (<= 21.5h L4 / <= 6.0h A100)
   - Hard single-run CU cap (`MAX_CU_BUDGET`): `___ CU`
   - Remaining monthly reserve after this run: `___ CU`
4. **Safety & Isolation Checklist (All Must Be YES):**
   - [ ] `AUTO_UNASSIGN = True` inside `finally:` block with >=20s Drive flush?
   - [ ] Atomic Drive checkpointing (`LATEST_CHECKPOINT.json` + `keep_last=3`) verified?
   - [ ] Remote kill flag path (`runs/<RUN_ID>/STOP_NOW.flag`) tested?
   - [ ] Read-only eval directory (`/content/rsi/eval_readonly`, `chmod a-w`) + pre/post `eval_manifest.sha256` verification enabled (and `holdout_sealed/` excluded from autonomous harvest VM)?
   - [ ] OOM bounded step-down + consecutive error circuit breaker enabled?
5. **License & Anti-Distillation Hygiene:**
   - Exact base / teacher model IDs & verified licenses: e.g., `Qwen/Qwen3-8B` (Apache 2.0) — zero non-commercial Qwen Research 3B, zero CC-BY-NC/AGPL, zero Gemini/Google AI Ultra/OpenAI output scraping (`provenance_manifest.jsonl` CI passed).
6. **Hard Stop-Loss Criterion:**
   - Exact quantitative pass/fail threshold (aligned with `01_ARCHITECTURE_AND_LOOP.md` §1.4 & `02_DATA_TRAINING_RLVR.md` §4.4). If this run misses the threshold within `MAX_CU_BUDGET`, **halt and inspect data/evals** rather than launching another Gear 2/3 run.
```

### Template B — External Paid Hosting / API / Card-on-File Pre-Spend Gate

```markdown
### Pre-Spend Approval Request — External Spend / Production Hosting
1. **Target Service & Triggering Milestone:**
   - e.g., `Fireworks AI Serverless LoRA Hosting ($0/mo floor, $0.20/1M tok)` OR `Modal Starter Card-on-File ($30/mo credit + $5 hard alert)` OR `RunPod RTX 4090 Community ($0.34/hr)`.
   - Proof that Colab Pro+ (CPU / T4 / L4 / A100) or optional Kaggle Free `T4 x2` cannot cover this step (e.g., live multi-user API endpoint or VPC container needed after Week 4 sealed holdout benchmark passed).
2. **Exact Hard Dollar Cap & Fixed-Floor Check:**
   - Fixed monthly floor: `$0.00/mo` (confirm **no** `$248.20/mo` 24/7 dedicated GPU pod!)
   - Hard spend cap / billing alert configured: `$___ / mo`
3. **Breakeven Proof (vs. Active Frontier-Lite Baselines):**
   - Verified accuracy/latency/privacy win or volume above breakeven vs. `gemini-3.1-flash-lite` (`$0.25/$1.50`, Batch 50% off) + native `response_schema` and `gpt-6-luna` (`$0.10/$0.50`).
4. **License & ToS Verification:**
   - Released/hosted weights are 100% Apache 2.0 / MIT with clean `provenance_manifest.jsonl`.
5. **Kill / Rollback Switch:**
   - Exact CLI/dashboard action to scale to zero or delete deployment immediately if cost or error rate exceeds threshold.
```
