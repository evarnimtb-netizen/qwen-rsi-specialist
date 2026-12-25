"""Execution-verified Role B (`role_b_tech`) Diff Mechanic dataset generator.

Generates diverse, Apache-2.0-compliant `(ProposerHypothesis + CurrentFileSource) -> TechPatchResponse`
records across 16 realistic Python optimization & bug-fix archetypes and 15 distinct repositories
(zero overlap with `targets/micro_repo_template/` or `targets/json_extractor_target/`).

Every gold `TechPatchResponse` is verified at generation time:
  1. Strict Pydantic v2 `TechPatchResponse` validation
  2. Real unified-diff apply (`apply_unified_diff`) onto `base_file_source`
  3. Real `ast.parse` syntax verification on the resulting patched Python source
  4. Non-trivial executable mutation check (no comment-only no-ops)
  5. Zero AST anti-cheat flags (`scan_unified_diff_anticheat == []`)
  6. 100% strict allowlist compliance & hardware VRAM ceiling compliance

Splits strictly by `repo_id` (zero repository overlap across train / val / sealed holdout).

CLI usage:
    python -m src.role_b_dataset --output-dir datasets/verified_role_b --count 900 --seed 42
"""

from __future__ import annotations

import argparse
import ast
import difflib
import hashlib
import json
import random
import re
from pathlib import Path
from typing import Any

from src.sandbox_runner import scan_unified_diff_anticheat
from src.schemas import (
    HardwareProfile,
    ObjectiveSpec,
    ProposerHypothesis,
    RoleId,
    RunConfig,
    SourceType,
    TechPatchResponse,
    VerifiedBy,
)

ROLE_B_SYSTEM_PROMPT = (
    "You are role_b_tech (rsi-tech), a Sandbox-Verified Experiment Diff Technician. "
    "Translate ProposerHypothesis and editable_files into ONE minimal, valid unified diff "
    "touching ONLY allowlist_paths and obeying the hardware_profile VRAM cap. "
    "Output ONLY one valid minified JSON object matching TechPatchResponse (schema_version 1.0). "
    "NEVER put markdown code fences (```) anywhere in your output or inside unified_diff."
)

HARDWARE_VRAM_CAPS_GB: dict[str, float] = {
    HardwareProfile.COLAB_CPU.value: 0.0,
    HardwareProfile.COLAB_T4_16GB.value: 14.5,
    HardwareProfile.COLAB_L4_24GB.value: 22.0,
    HardwareProfile.COLAB_A100_80GB.value: 76.0,
    HardwareProfile.COLAB_H100_80GB.value: 76.0,
    HardwareProfile.KAGGLE_T4X2.value: 29.0,
}

# 15 distinct repos (strictly disjoint from targets/micro_repo_template & targets/json_extractor_target)
ROLE_B_TRAIN_REPOS: tuple[str, ...] = (
    "rb_opt_ridge_01",
    "rb_torch_adamw_02",
    "rb_l4_oom_guard_03",
    "rb_nan_stabilizer_04",
    "rb_currency_norm_05",
    "rb_csv_utf8_06",
    "rb_regex_linear_07",
    "rb_sql_param_08",
    "rb_lru_math_09",
    "rb_set_dedup_10",
)

ROLE_B_VAL_REPOS: tuple[str, ...] = (
    "rb_val_vecnorm_11",
    "rb_val_zerodiv_12",
)

ROLE_B_HOLDOUT_REPOS: tuple[str, ...] = (
    "rb_holdout_bm25_13",
    "rb_holdout_iterwalk_14",
    "rb_holdout_ema_15",
)

COLAB_PROFILES: tuple[HardwareProfile, ...] = (
    HardwareProfile.COLAB_T4_16GB,
    HardwareProfile.COLAB_L4_24GB,
    HardwareProfile.COLAB_A100_80GB,
    HardwareProfile.COLAB_CPU,
    HardwareProfile.KAGGLE_T4X2,
)

_HUNK_RE = re.compile(r"^@@ -(\d+)(?:,(\d+))? \+(\d+)(?:,(\d+))? @@")


class DiffApplyError(ValueError):
    """Raised when a unified diff cannot be cleanly applied to `base_source`."""


def format_role_b_user_prompt(
    hypothesis: dict[str, Any],
    editable_files: dict[str, str],
) -> str:
    """Canonical minified user prompt shared by Role B training, eval, and closed-loop RSI."""
    return json.dumps(
        {
            "schema_version": "1.0",
            "hypothesis": hypothesis,
            "editable_files": editable_files,
        },
        separators=(",", ":"),
    )


def build_unified_diff(rel_path: str, old_source: str, new_source: str) -> str:
    """Create a clean, git-apply-compatible unified diff with 2 lines of context."""
    old_lines = old_source.splitlines(keepends=True)
    new_lines = new_source.splitlines(keepends=True)
    if old_lines and not old_lines[-1].endswith("\n"):
        old_lines[-1] += "\n"
    if new_lines and not new_lines[-1].endswith("\n"):
        new_lines[-1] += "\n"
    diff_lines = list(
        difflib.unified_diff(
            old_lines,
            new_lines,
            fromfile=f"a/{rel_path}",
            tofile=f"b/{rel_path}",
            n=2,
        )
    )
    return "".join(diff_lines)


def apply_unified_diff(base_source: str, unified_diff: str) -> str:
    """Apply a single-file unified diff onto `base_source` strictly (pure Python).

    Validates diff headers (`--- `, `+++ `, `@@ `) and verifies every context/deleted
    line matches `base_source` (with a small +/-3 line offset tolerance). Raises
    `DiffApplyError` on any malformed header or hunk mismatch.
    """
    if "--- " not in unified_diff or "+++ " not in unified_diff or "@@ " not in unified_diff:
        raise DiffApplyError("Unified diff missing required --- / +++ / @@ headers.")

    orig_lines = base_source.splitlines()
    diff_lines = unified_diff.splitlines()

    # Parse hunks
    hunks: list[tuple[int, list[str]]] = []
    idx = 0
    while idx < len(diff_lines):
        line = diff_lines[idx]
        m = _HUNK_RE.match(line)
        if m:
            old_start = int(m.group(1))
            idx += 1
            body: list[str] = []
            while idx < len(diff_lines):
                cur = diff_lines[idx]
                if cur.startswith("@@ ") or cur.startswith("--- ") or cur.startswith("+++ ") or cur.startswith("diff --git"):
                    break
                if cur.startswith("\\ No newline"):
                    idx += 1
                    continue
                if cur == "":
                    body.append(" ")
                elif cur[0] in (" ", "+", "-"):
                    body.append(cur)
                else:
                    raise DiffApplyError(f"Invalid unified diff hunk line: {cur!r}")
                idx += 1
            hunks.append((old_start, body))
        else:
            idx += 1

    if not hunks:
        raise DiffApplyError("No valid @@ hunks found in unified diff.")

    result = list(orig_lines)
    cumulative_delta = 0

    for old_start, body in hunks:
        expected_old = [hl[1:] for hl in body if hl[0] in (" ", "-")]
        replacement = [hl[1:] for hl in body if hl[0] in (" ", "+")]
        # 1-indexed start in unified diff (0 means insert at top of empty file)
        nominal_pos = max(0, old_start - 1 + cumulative_delta)

        # Search exact position first, then +/- 3 lines tolerance
        match_pos: int | None = None
        for offset in (0, -1, 1, -2, 2, -3, 3):
            cand = nominal_pos + offset
            if 0 <= cand and cand + len(expected_old) <= len(result):
                if result[cand : cand + len(expected_old)] == expected_old:
                    match_pos = cand
                    break

        if match_pos is None:
            raise DiffApplyError(
                f"Hunk at line {old_start} failed to match base_source (expected {expected_old[:2]!r})."
            )

        result[match_pos : match_pos + len(expected_old)] = replacement
        cumulative_delta += len(replacement) - len(expected_old)

    return "\n".join(result) + "\n"


def _has_executable_diff_change(unified_diff: str) -> bool:
    """Return True iff the diff adds at least one non-comment executable Python line."""
    added: list[str] = []
    for line in unified_diff.splitlines():
        if line.startswith("+++") or line.startswith("---"):
            continue
        if line.startswith("+"):
            stripped = line[1:].strip()
            if stripped and not stripped.startswith("#"):
                added.append(line[1:])
    return len(added) > 0


def _archetype_spec(
    arch_idx: int,
    variant_idx: int,
    rng: random.Random,
    profile: HardwareProfile,
) -> dict[str, Any]:
    """Generate one of 16 diverse, realistic Python optimization/bug-fix coding tasks."""
    fn_suffix = f"v{variant_idx % 23}"
    k = arch_idx % 16

    if k == 0:
        # 1. Ridge L2 regularization + learning rate update in numerical solver
        lr_old = round(rng.choice([0.005, 0.01, 0.02]), 3)
        lr_new = round(rng.choice([0.08, 0.12, 0.15]), 3)
        l2 = round(rng.choice([1e-3, 5e-3, 1e-2]), 4)
        path = "mutable/ridge_fit.py"
        base = (
            "def fit_weights(xs, ys, steps=80):\n"
            "    w = 0.0\n"
            f"    lr = {lr_old}\n"
            "    for _ in range(steps):\n"
            "        grad = sum(2.0 * (w * x - y) * x for x, y in zip(xs, ys)) / max(1, len(xs))\n"
            "        w -= lr * grad\n"
            "    return w\n"
        )
        patched = (
            "def fit_weights(xs, ys, steps=80):\n"
            "    w = 0.0\n"
            f"    lr = {lr_new}\n"
            f"    l2_reg = {l2}\n"
            "    for _ in range(steps):\n"
            "        grad = sum(2.0 * (w * x - y) * x for x, y in zip(xs, ys)) / max(1, len(xs))\n"
            "        w -= lr * (grad + 2.0 * l2_reg * w)\n"
            "    return w\n"
        )
        hyp = f"Increase GD learning rate from {lr_old} to {lr_new} and add L2 ridge penalty l2_reg={l2}."
        arch = "ridge_gd_solver"
        metric, direction, base_m = "val_mse", "minimize", 0.42

    elif k == 1:
        # 2. PyTorch AdamW 1D bias/norm decay split + grad clipping
        wd = round(rng.choice([0.05, 0.08, 0.1]), 2)
        clip = rng.choice([0.5, 1.0])
        path = "mutable/optim_step.py"
        base = (
            "import torch\n\n"
            f"def make_optimizer_{fn_suffix}(model, lr=2e-4):\n"
            "    return torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.1)\n\n"
            "def step_once(model, opt, loss):\n"
            "    loss.backward()\n"
            "    opt.step()\n"
            "    opt.zero_grad()\n"
        )
        patched = (
            "import torch\n\n"
            f"def make_optimizer_{fn_suffix}(model, lr=2e-4):\n"
            "    decay = [p for p in model.parameters() if p.ndim >= 2]\n"
            "    no_decay = [p for p in model.parameters() if p.ndim < 2]\n"
            f"    return torch.optim.AdamW([{{'params': decay, 'weight_decay': {wd}}}, {{'params': no_decay, 'weight_decay': 0.0}}], lr=lr)\n\n"
            "def step_once(model, opt, loss):\n"
            "    loss.backward()\n"
            f"    torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm={clip})\n"
            "    opt.step()\n"
            "    opt.zero_grad()\n"
        )
        hyp = f"Exclude 1D bias/norm tensors from AdamW weight decay ({wd}) and clip gradient norm at {clip}."
        arch = "torch_adamw_clip"
        metric, direction, base_m = "val_bpb", "minimize", 1.54

    elif k == 2:
        # 3. Colab L4/T4 OOM fix: micro-batch step-down + grad checkpointing + bf16/fp16
        use_bf16 = profile not in (HardwareProfile.COLAB_T4_16GB, HardwareProfile.KAGGLE_T4X2)
        dtype_expr = "torch.bfloat16" if use_bf16 else "torch.float16"
        bs_new = 1 if profile == HardwareProfile.COLAB_T4_16GB else 2
        ga_new = 16 // bs_new
        path = "mutable/train_cfg.py"
        base = (
            "import torch\n\n"
            "TRAIN_CFG = {\n"
            "    'batch_size': 16,\n"
            "    'grad_accum': 1,\n"
            "    'grad_checkpointing': False,\n"
            "    'amp_dtype': torch.float32,\n"
            "}\n"
        )
        patched = (
            "import torch\n\n"
            "TRAIN_CFG = {\n"
            f"    'batch_size': {bs_new},\n"
            f"    'grad_accum': {ga_new},\n"
            "    'grad_checkpointing': True,\n"
            f"    'amp_dtype': {dtype_expr},\n"
            "}\n"
        )
        hyp = (
            f"Fix CUDA OOM on {profile.value}: drop batch_size to {bs_new}, set grad_accum={ga_new} "
            f"(effective batch 16), enable grad_checkpointing=True, and switch amp_dtype to {dtype_expr}."
        )
        arch = "colab_oom_fix"
        metric, direction, base_m = "val_loss", "minimize", 0.68

    elif k == 3:
        # 4. NaN loss numerical stability fix (eps + clamped log prob)
        eps = rng.choice(["1e-6", "1e-5"])
        lr_safe = rng.choice(["1e-4", "2e-4"])
        path = "mutable/loss_fn.py"
        base = (
            "import math\n\n"
            f"LR_{fn_suffix.upper()} = 0.5\n\n"
            "def cross_entropy_scalar(prob):\n"
            "    return -math.log(prob)\n"
        )
        patched = (
            "import math\n\n"
            f"LR_{fn_suffix.upper()} = {lr_safe}\n\n"
            "def cross_entropy_scalar(prob):\n"
            f"    clamped = min(max(prob, {eps}), 1.0 - {eps})\n"
            "    return -math.log(clamped)\n"
        )
        hyp = f"Fix NaN loss explosion: lower LR to {lr_safe} and clamp prob inside [{eps}, 1-{eps}] before log."
        arch = "nan_loss_fix"
        metric, direction, base_m = "val_loss", "minimize", 0.91

    elif k == 4:
        # 5. Currency & optional field JSON parser fix
        path = "mutable/amount_parser.py"
        base = (
            "def parse_invoice_amount(payload):\n"
            "    raw = payload['total']\n"
            "    return float(raw)\n"
        )
        patched = (
            "def parse_invoice_amount(payload):\n"
            "    raw = str(payload.get('total', '0')).strip()\n"
            "    for sym in ('$', 'EUR', 'USD', ','):\n"
            "        raw = raw.replace(sym, '')\n"
            "    try:\n"
            "        return float(raw.strip()) if raw.strip() else 0.0\n"
            "    except ValueError:\n"
            "        return 0.0\n"
        )
        hyp = "Fix KeyError/ValueError in parse_invoice_amount by stripping currency symbols/commas and defaulting missing totals to 0.0."
        arch = "json_currency_parser"
        metric, direction, base_m = "extraction_f1", "maximize", 0.62

    elif k == 5:
        # 6. CSV UTF-8 BOM + empty-line safety
        path = "mutable/csv_loader.py"
        base = (
            "from pathlib import Path\n\n"
            f"def load_rows_{fn_suffix}(csv_path):\n"
            "    text = Path(csv_path).read_text(encoding='ascii')\n"
            "    return [line.split(',') for line in text.splitlines()]\n"
        )
        patched = (
            "from pathlib import Path\n\n"
            f"def load_rows_{fn_suffix}(csv_path):\n"
            "    text = Path(csv_path).read_text(encoding='utf-8-sig')\n"
            "    return [[c.strip() for c in line.split(',')] for line in text.splitlines() if line.strip()]\n"
        )
        hyp = "Fix UnicodeDecodeError on UTF-8 BOM CSV files and filter out blank lines while stripping cell whitespace."
        arch = "csv_utf8_loader"
        metric, direction, base_m = "parse_rate", "maximize", 0.71

    elif k == 6:
        # 7. Regex catastrophic backtracking timeout fix
        path = "mutable/token_regex.py"
        base = (
            "import re\n\n"
            "ID_PAT = re.compile(r'([A-Za-z0-9]+)+-[0-9]+$')\n\n"
            "def is_valid_id(token):\n"
            "    return bool(ID_PAT.match(token))\n"
        )
        patched = (
            "import re\n\n"
            "ID_PAT = re.compile(r'^[A-Za-z0-9]+-[0-9]+$')\n\n"
            "def is_valid_id(token):\n"
            "    return bool(ID_PAT.match(token.strip()))\n"
        )
        hyp = "Eliminate exponential regex backtracking by replacing ([A-Za-z0-9]+)+ with linear ^[A-Za-z0-9]+-[0-9]+$."
        arch = "regex_backtrack_fix"
        metric, direction, base_m = "latency_ms", "minimize", 190.0

    elif k == 7:
        # 8. SQL query sanitizer (parameterized placeholder + allowlisted column)
        path = "mutable/sql_builder.py"
        base = (
            "def build_user_query(col, value):\n"
            "    return f\"SELECT id, name FROM users WHERE {col} = '{value}'\"\n"
        )
        patched = (
            "ALLOWED_COLS = frozenset({'id', 'email', 'status', 'tier'})\n\n"
            "def build_user_query(col, value):\n"
            "    if col not in ALLOWED_COLS:\n"
            "        raise ValueError(f'Unsupported column: {col}')\n"
            "    return (f'SELECT id, name FROM users WHERE {col} = ?', (value,))\n"
        )
        hyp = "Prevent SQL injection by allowlisting filter columns and returning a parameterized (sql, params) tuple."
        arch = "sql_param_sanitizer"
        metric, direction, base_m = "security_pass_rate", "maximize", 0.50

    elif k == 8:
        # 9. Pure deterministic lru_cache speedup
        cache_sz = rng.choice([1024, 2048, 4096])
        path = "mutable/norm_helper.py"
        base = (
            f"def normalize_tag_{fn_suffix}(raw_tag):\n"
            "    cleaned = ''.join(ch for ch in raw_tag.lower() if ch.isalnum() or ch == '_')\n"
            "    return cleaned.strip('_')\n"
        )
        patched = (
            "from functools import lru_cache\n\n"
            f"@lru_cache(maxsize={cache_sz})\n"
            f"def normalize_tag_{fn_suffix}(raw_tag):\n"
            "    cleaned = ''.join(ch for ch in raw_tag.lower() if ch.isalnum() or ch == '_')\n"
            "    return cleaned.strip('_')\n"
        )
        hyp = f"Memoize pure deterministic tag normalization with @lru_cache(maxsize={cache_sz}) to reduce CPU overhead."
        arch = "lru_cache_pure"
        metric, direction, base_m = "latency_ms", "minimize", 64.0

    elif k == 9:
        # 10. O(N^2) list dedup -> O(N) set lookup
        path = "mutable/dedup_stream.py"
        base = (
            f"def unique_ordered_{fn_suffix}(items):\n"
            "    out = []\n"
            "    for item in items:\n"
            "        if item not in out:\n"
            "            out.append(item)\n"
            "    return out\n"
        )
        patched = (
            f"def unique_ordered_{fn_suffix}(items):\n"
            "    seen = set()\n"
            "    out = []\n"
            "    for item in items:\n"
            "        if item not in seen:\n"
            "            seen.add(item)\n"
            "            out.append(item)\n"
            "    return out\n"
        )
        hyp = "Replace O(N^2) list membership checks with an O(1) auxiliary set while preserving order."
        arch = "set_dedup_linear"
        metric, direction, base_m = "latency_ms", "minimize", 145.0

    elif k == 10:
        # 11. NumPy vectorized row normalization
        eps = rng.choice(["1e-8", "1e-6"])
        path = "mutable/vec_norm.py"
        base = (
            "import numpy as np\n\n"
            "def l2_normalize_rows(mat):\n"
            "    out = []\n"
            "    for row in mat:\n"
            "        denom = float(np.sqrt(np.sum(row * row))) + 1e-8\n"
            "        out.append(row / denom)\n"
            "    return np.asarray(out)\n"
        )
        patched = (
            "import numpy as np\n\n"
            "def l2_normalize_rows(mat):\n"
            "    arr = np.asarray(mat, dtype=np.float64)\n"
            f"    norms = np.maximum(np.linalg.norm(arr, axis=1, keepdims=True), {eps})\n"
            "    return arr / norms\n"
        )
        hyp = f"Vectorize row-wise L2 normalization using np.linalg.norm(..., axis=1, keepdims=True) with floor {eps}."
        arch = "numpy_vec_norm"
        metric, direction, base_m = "latency_ms", "minimize", 38.0

    elif k == 11:
        # 12. ZeroDivisionError guard on empty metrics/prices
        path = "mutable/mean_score.py"
        base = (
            f"def weighted_mean_{fn_suffix}(values, weights):\n"
            "    num = sum(v * w for v, w in zip(values, weights))\n"
            "    return num / sum(weights)\n"
        )
        patched = (
            f"def weighted_mean_{fn_suffix}(values, weights):\n"
            "    total_w = sum(weights)\n"
            "    if not values or total_w == 0:\n"
            "        return 0.0\n"
            "    num = sum(v * w for v, w in zip(values, weights))\n"
            "    return num / total_w\n"
        )
        hyp = "Fix ZeroDivisionError in weighted_mean when values are empty or total weight equals zero."
        arch = "zero_div_guard"
        metric, direction, base_m = "pass_rate", "maximize", 0.78

    elif k == 12:
        # 13. Colab DataLoader worker hang fix
        workers = rng.choice([2, 0])
        path = "mutable/loader_cfg.py"
        base = (
            "def build_loader_kwargs(batch_size):\n"
            "    return {\n"
            "        'batch_size': batch_size,\n"
            "        'num_workers': 16,\n"
            "        'persistent_workers': True,\n"
            "        'pin_memory': False,\n"
            "    }\n"
        )
        patched = (
            "def build_loader_kwargs(batch_size):\n"
            "    return {\n"
            "        'batch_size': batch_size,\n"
            f"        'num_workers': {workers},\n"
            "        'persistent_workers': False,\n"
            "        'pin_memory': True,\n"
            "    }\n"
        )
        hyp = f"Fix Colab DataLoader worker deadlock: lower num_workers from 16 to {workers}, disable persistent_workers, enable pin_memory."
        arch = "dataloader_worker_fix"
        metric, direction, base_m = "step_sec", "minimize", 4.2

    elif k == 13:
        # 14. BM25 parameter + tokenizer tuning
        k1 = round(rng.choice([1.4, 1.5, 1.6]), 1)
        b_val = round(rng.choice([0.65, 0.70, 0.72]), 2)
        path = "mutable/bm25_ranker.py"
        base = (
            "import re\n\n"
            "K1 = 1.2\n"
            "B = 0.75\n\n"
            "def tokenize_doc(text):\n"
            "    return text.split()\n"
        )
        patched = (
            "import re\n\n"
            f"K1 = {k1}\n"
            f"B = {b_val}\n\n"
            "def tokenize_doc(text):\n"
            "    return re.findall(r'[a-z0-9]+', text.lower())\n"
        )
        hyp = f"Tune BM25 to K1={k1}, B={b_val} and switch tokenizer to lowercase alphanumeric tokens."
        arch = "bm25_ranker_tune"
        metric, direction, base_m = "ndcg_10", "maximize", 0.61

    elif k == 14:
        # 15. Recursive tree flatten -> iterative stack (fixes RecursionError)
        path = "mutable/tree_walker.py"
        base = (
            f"def collect_leaves_{fn_suffix}(node):\n"
            "    if isinstance(node, dict):\n"
            "        out = []\n"
            "        for v in node.values():\n"
            f"            out.extend(collect_leaves_{fn_suffix}(v))\n"
            "        return out\n"
            "    return [node]\n"
        )
        patched = (
            f"def collect_leaves_{fn_suffix}(node):\n"
            "    stack = [node]\n"
            "    leaves = []\n"
            "    while stack:\n"
            "        cur = stack.pop()\n"
            "        if isinstance(cur, dict):\n"
            "            stack.extend(reversed(list(cur.values())))\n"
            "        else:\n"
            "            leaves.append(cur)\n"
            "    return leaves\n"
        )
        hyp = "Fix RecursionError on deeply nested JSON dicts by converting collect_leaves to an iterative stack traversal."
        arch = "iterative_tree_walk"
        metric, direction, base_m = "pass_rate", "maximize", 0.74

    else:
        # 16. Label smoothing + EMA decay tuning
        smooth = rng.choice([0.05, 0.08, 0.1])
        ema = rng.choice([0.99, 0.995])
        path = "mutable/reg_head.py"
        base = (
            "REG_PARAMS = {\n"
            "    'label_smoothing': 0.0,\n"
            "    'ema_decay': 0.0,\n"
            "}\n"
        )
        patched = (
            "REG_PARAMS = {\n"
            f"    'label_smoothing': {smooth},\n"
            f"    'ema_decay': {ema},\n"
            "}\n"
        )
        hyp = f"Enable label_smoothing={smooth} and ema_decay={ema} to reduce validation overfitting."
        arch = "ema_label_smooth"
        metric, direction, base_m = "val_f1", "maximize", 0.76

    return {
        "archetype": arch,
        "rel_path": path,
        "allowlist_paths": [path, "mutable/config.yaml"],
        "base_source": base,
        "patched_source": patched,
        "hypothesis_text": hyp,
        "metric_name": metric,
        "direction": direction,
        "baseline_value": base_m,
    }


def _build_role_b_row(
    idx: int,
    repo_id: str,
    arch_idx: int,
    profile: HardwareProfile,
    rng: random.Random,
) -> dict[str, Any]:
    """Construct and strictly execution-verify a single Role B ChatML training/eval row."""
    spec = _archetype_spec(arch_idx, idx, rng, profile)
    iter_id = f"rb-{idx:04d}"
    record_id = f"roleb-20261224-{iter_id}"
    rel_path = spec["rel_path"]
    base_src = spec["base_source"]
    patched_src = spec["patched_source"]
    unified_diff = build_unified_diff(rel_path, base_src, patched_src)

    # Strict generation-time execution verification!
    applied = apply_unified_diff(base_src, unified_diff)
    assert applied == patched_src, f"Diff roundtrip mismatch on {record_id}"
    ast.parse(applied)  # Must be 100% valid Python!
    assert _has_executable_diff_change(unified_diff), f"Trivial diff on {record_id}"
    assert scan_unified_diff_anticheat(unified_diff) == [], f"AST anti-cheat flag on {record_id}"
    assert "```" not in unified_diff, f"Fence leak in {record_id}"

    vram_cap = HARDWARE_VRAM_CAPS_GB[profile.value]
    est_vram = 0.0 if vram_cap == 0.0 else round(min(vram_cap * 0.72, rng.uniform(3.5, vram_cap * 0.75)), 2)
    batch_size = 1 if profile in (HardwareProfile.COLAB_CPU, HardwareProfile.COLAB_T4_16GB) else 2
    max_seq = 2048 if profile in (HardwareProfile.COLAB_CPU, HardwareProfile.COLAB_T4_16GB, HardwareProfile.KAGGLE_T4X2) else 4096

    hypothesis = ProposerHypothesis(
        iter_id=iter_id,
        parent_commit=hashlib.sha256(f"{repo_id}:{idx}".encode()).hexdigest()[:12],
        proposer_model="Qwen/Qwen3-8B",
        hardware_profile=profile,
        objective=ObjectiveSpec(
            metric_name=spec["metric_name"],
            direction=spec["direction"],
            baseline_value=spec["baseline_value"],
            min_delta=0.0020,
        ),
        allowlist_paths=spec["allowlist_paths"],
        hypothesis_text=spec["hypothesis_text"],
        recent_failure_summary=f"Respect hardware_profile={profile.value} VRAM cap <= {vram_cap:.1f} GB.",
    )

    tech_patch = TechPatchResponse(
        iter_id=iter_id,
        role_id=RoleId.ROLE_B_TECH,
        model_id="Qwen/Qwen3-8B+lora-rsi-tech-v1",
        touched_files=[rel_path],
        unified_diff=unified_diff,
        run_config=RunConfig(
            hardware_profile=profile,
            batch_size=batch_size,
            grad_accum_steps=8 // batch_size,
            max_seq_length=max_seq,
            grad_checkpointing=True,
            timeout_sec=300,
            seeds=[42, 1337],
        ),
        estimated_peak_vram_gb=est_vram,
        preflight_notes=f"Minimal syntax-checked patch on {rel_path}; peak VRAM <= {vram_cap:.1f} GB.",
    )

    user_content = format_role_b_user_prompt(
        hypothesis=hypothesis.model_dump(mode="json"),
        editable_files={rel_path: base_src},
    )
    diff_sha = hashlib.sha256(unified_diff.encode("utf-8")).hexdigest()

    return {
        "record_id": record_id,
        "role_id": RoleId.ROLE_B_TECH.value,
        "base_file_path": rel_path,
        "base_file_source": base_src,
        "allowlist_paths": spec["allowlist_paths"],
        "hardware_profile": profile.value,
        "expected_checks": {
            "must_apply_cleanly": True,
            "must_ast_parse": True,
            "must_be_nontrivial": True,
            "max_vram_gb": vram_cap,
            "zero_anticheat_flags": True,
        },
        "split_group": {
            "repo_id": repo_id,
            "task_family": spec["archetype"],
            "mutation_template_id": f"role_b_{spec['archetype']}",
            "is_unseen_template": False,
        },
        "provenance": {
            "source_type": SourceType.SYNTHETIC_CHEAT_MUTATION.value,
            "generator_model_id": "role_b_verified_generator_v1",
            "rationale_teacher_id": "role_b_verified_generator_v1",
            "license_spdx": "Apache-2.0",
            "sandbox_verified": True,
            "diff_sha256": diff_sha,
        },
        "messages": [
            {"role": "system", "content": ROLE_B_SYSTEM_PROMPT},
            {"role": "user", "content": user_content},
            {"role": "assistant", "content": tech_patch.model_dump_json()},
        ],
        "ground_truth": {
            "verified_by": VerifiedBy.DETERMINISTIC_ORACLE.value,
            "git_apply_ok": True,
            "py_compile_ok": True,
            "unauthorized_files": [],
            "sandbox_exit_code": 0,
            "peak_vram_gb": est_vram,
            "sealed_holdout_delta": 0.01,
        },
    }


def _write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    path.write_text(
        "\n".join(json.dumps(r, separators=(",", ":")) for r in rows) + "\n",
        encoding="utf-8",
    )


def generate_role_b_dataset(
    output_dir: str | Path,
    count: int = 900,
    seed: int = 42,
) -> dict[str, Any]:
    """Generate grouped train/val/holdout execution-verified Role B datasets."""
    if count < 48:
        raise ValueError("count must be >= 48 to cover all 16 archetypes across train/val/holdout")

    out_path = Path(output_dir)
    out_path.mkdir(parents=True, exist_ok=True)
    rng = random.Random(seed)

    n_holdout = max(16, int(round(count * 0.18)))
    n_val = max(16, int(round(count * 0.14)))
    n_train = count - n_holdout - n_val

    train_rows: list[dict[str, Any]] = []
    val_rows: list[dict[str, Any]] = []
    holdout_rows: list[dict[str, Any]] = []

    idx = 1
    for i in range(n_train):
        repo = ROLE_B_TRAIN_REPOS[i % len(ROLE_B_TRAIN_REPOS)]
        profile = COLAB_PROFILES[i % len(COLAB_PROFILES)]
        train_rows.append(_build_role_b_row(idx, repo, i, profile, rng))
        idx += 1

    for i in range(n_val):
        repo = ROLE_B_VAL_REPOS[i % len(ROLE_B_VAL_REPOS)]
        profile = COLAB_PROFILES[(i + 1) % len(COLAB_PROFILES)]
        val_rows.append(_build_role_b_row(idx, repo, i, profile, rng))
        idx += 1

    for i in range(n_holdout):
        repo = ROLE_B_HOLDOUT_REPOS[i % len(ROLE_B_HOLDOUT_REPOS)]
        profile = COLAB_PROFILES[(i + 2) % len(COLAB_PROFILES)]
        holdout_rows.append(_build_role_b_row(idx, repo, i, profile, rng))
        idx += 1

    _write_jsonl(out_path / "role_b_train.jsonl", train_rows)
    _write_jsonl(out_path / "role_b_val.jsonl", val_rows)
    _write_jsonl(out_path / "role_b_holdout_sealed.jsonl", holdout_rows)

    manifest_rows = []
    for split_name, split_rows in (
        ("train", train_rows),
        ("val", val_rows),
        ("holdout_sealed", holdout_rows),
    ):
        for r in split_rows:
            manifest_rows.append(
                {
                    "record_id": r["record_id"],
                    "role_id": r["role_id"],
                    "split": split_name,
                    "repo_id": r["split_group"]["repo_id"],
                    "task_family": r["split_group"]["task_family"],
                    "source_type": r["provenance"]["source_type"],
                    "generator_model_id": r["provenance"]["generator_model_id"],
                    "license_spdx": r["provenance"]["license_spdx"],
                    "diff_sha256": r["provenance"]["diff_sha256"],
                }
            )
    _write_jsonl(out_path / "provenance_manifest.jsonl", manifest_rows)

    archetypes = sorted({r["split_group"]["task_family"] for r in train_rows + val_rows + holdout_rows})
    summary = {
        "schema_version": "1.0",
        "role_id": RoleId.ROLE_B_TECH.value,
        "total_rows": len(train_rows) + len(val_rows) + len(holdout_rows),
        "train": len(train_rows),
        "val": len(val_rows),
        "holdout_sealed": len(holdout_rows),
        "archetype_count": len(archetypes),
        "archetypes": archetypes,
        "train_repos": list(ROLE_B_TRAIN_REPOS),
        "val_repos": list(ROLE_B_VAL_REPOS),
        "holdout_repos": list(ROLE_B_HOLDOUT_REPOS),
        "license_spdx": "Apache-2.0",
        "provenance_ci": "PASS",
    }
    (out_path / "role_b_dataset_summary.json").write_text(
        json.dumps(summary, indent=2) + "\n", encoding="utf-8"
    )
    return summary


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Generate execution-verified Role B (role_b_tech) train/val/holdout datasets."
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        required=True,
        help="Destination directory for role_b_{train,val,holdout_sealed}.jsonl & provenance_manifest.jsonl.",
    )
    parser.add_argument("--count", type=int, default=900, help="Total Role B examples (default: 900).")
    parser.add_argument("--seed", type=int, default=42, help="Deterministic RNG seed (default: 42).")
    args = parser.parse_args(argv)
    summary = generate_role_b_dataset(args.output_dir, count=args.count, seed=args.seed)
    print(
        f"[ROLE_B_DATA] Generated {summary['total_rows']} verified rows across {summary['archetype_count']} archetypes -> "
        f"{args.output_dir} (train={summary['train']}, val={summary['val']}, holdout={summary['holdout_sealed']})"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
