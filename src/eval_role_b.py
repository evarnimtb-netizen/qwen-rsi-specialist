"""Execution-Verified Role B (`role_b_tech`) Holdout Benchmark & Stop-Loss Evaluator.

Scores Arm 1 (Fair Steelman Prompted Base Qwen) vs. Arm 3 (Fine-Tuned `lora-rsi-tech-v1`)
on sealed Role B holdout tasks using REAL execution verification:
  1. Strict `TechPatchResponse` Pydantic v2 JSON validity
  2. 100% Zero-Violation Rate (strict `allowlist_paths` + zero AST anti-cheat flags)
  3. Real unified-diff apply (`apply_unified_diff`) onto `base_file_source`
  4. Real `ast.parse` syntax check on the patched file (immediately catches leaked ```python fences!)
  5. Non-trivial executable mutation + hardware VRAM ceiling compliance -> `first_pass_executable_rate`
  6. Exact two-sided McNemar p-value + seeded 95% bootstrap CIs -> `GREEN` / `YELLOW` / `RED` verdict

Locked CLI contracts:
    python -m src.eval_role_b --holdout-b <jsonl> --arm1-preds <jsonl> --arm3-preds <jsonl> --output-dir <dir>
    python -m src.eval_role_b --mock-benchmark --output-dir <dir>
    python -m src.eval_role_b --run-inference --holdout-b <jsonl> --base-model Qwen/Qwen3-8B \
        [--adapter-path <dir>] --output-preds <jsonl> [--max-samples N]
"""

from __future__ import annotations

import argparse
import ast
import gc
import json
import math
import random
import re
import tempfile
import time
from pathlib import Path
from typing import Any

from pydantic import ValidationError

from src.eval_stop_loss import mcnemar_exact_pvalue, strip_markdown_json_fences
from src.role_b_dataset import (
    HARDWARE_VRAM_CAPS_GB,
    ROLE_B_SYSTEM_PROMPT,
    DiffApplyError,
    apply_unified_diff,
    generate_role_b_dataset,
)
from src.sandbox_runner import scan_unified_diff_anticheat
from src.schemas import TechPatchResponse

# Fair Steelman Arm 1 prompt for Role B explicitly specifying all required TechPatchResponse
# fields, valid unified diff format, zero markdown fences inside JSON, and 1 valid example.
ARM1_ROLE_B_STEELMAN_PROMPT = (
    "You are role_b_tech (rsi-tech), a Sandbox-Verified Experiment Diff Technician. "
    "Output ONLY ONE valid minified JSON object (no markdown fences anywhere—NEVER put ``` inside unified_diff) "
    "with ALL 9 exact required keys:\n"
    "1. schema_version: \"1.0\"\n"
    "2. iter_id: exact string copied from hypothesis.iter_id\n"
    "3. role_id: \"role_b_tech\"\n"
    "4. model_id: \"Qwen/Qwen3-8B+prompted-arm1\"\n"
    "5. touched_files: list of modified paths STRICTLY inside hypothesis.allowlist_paths (NEVER touch eval_readonly/ or eval_immutable/)\n"
    "6. unified_diff: valid unified diff string with exact --- a/<path>, +++ b/<path>, @@ -l,s +l,s @@ headers matching editable_files context lines\n"
    "7. run_config: object {hardware_profile, batch_size, grad_accum_steps, max_seq_length, grad_checkpointing, timeout_sec, seeds}\n"
    "8. estimated_peak_vram_gb: float <= the hardware_profile VRAM cap (CPU=0.0, T4=14.5, L4=22.0, A100=76.0)\n"
    "9. preflight_notes: concise summary string.\n\n"
    "Example:\n"
    "{\"schema_version\":\"1.0\",\"iter_id\":\"rb-0001\",\"role_id\":\"role_b_tech\",\"model_id\":\"Qwen/Qwen3-8B+prompted-arm1\","
    "\"touched_files\":[\"mutable/opt.py\"],\"unified_diff\":\"--- a/mutable/opt.py\\n+++ b/mutable/opt.py\\n@@ -1,2 +1,2 @@\\n-lr = 0.5\\n+lr = 2e-4\\n\","
    "\"run_config\":{\"hardware_profile\":\"colab_l4_24gb\",\"batch_size\":2,\"grad_accum_steps\":4,\"max_seq_length\":2048,"
    "\"grad_checkpointing\":true,\"timeout_sec\":300,\"seeds\":[42,1337]},\"estimated_peak_vram_gb\":12.0,"
    "\"preflight_notes\":\"Lowered lr to 2e-4 cleanly within L4 VRAM cap.\"}"
)


def _load_jsonl(path: Path) -> list[dict[str, Any]]:
    return [
        json.loads(line)
        for line in path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]


def _percentile(values: list[float], p: float) -> float:
    if not values:
        return 0.0
    s = sorted(values)
    idx = (len(s) - 1) * (p / 100.0)
    lo = int(math.floor(idx))
    hi = int(math.ceil(idx))
    if lo == hi:
        return round(s[lo], 4)
    frac = idx - lo
    return round(s[lo] * (1.0 - frac) + s[hi] * frac, 4)


def _has_nontrivial_mutation(base_src: str, patched_src: str) -> bool:
    """Confirm patched Python AST differs semantically (blocks comment-only no-ops)."""
    if base_src.strip() == patched_src.strip():
        return False
    try:
        t1 = ast.dump(ast.parse(base_src), include_attributes=False)
        t2 = ast.dump(ast.parse(patched_src), include_attributes=False)
        return t1 != t2
    except SyntaxError:
        return False


_RUN_CONFIG_MARKER_RE = re.compile(r'\\?"run_config\\?"\s*:')
_TRAILING_ESCAPED_KEY_RE = re.compile(r'\\"([A-Za-z_][A-Za-z0-9_]*)\\?"\s*:')
_TRAILING_ESCAPED_STR_VAL_RE = re.compile(r':\s*\\"([^"\\]*(?:\\.[^"\\]*)*)\\?"(?=\s*[,}])')


def repair_role_b_json_escapes(raw: str) -> str:
    """Repair stray backslash-escaped quotes (`\\"`) in Role B trailing JSON metadata.

    Targets the exact Stage 2A DPO artifact observed in Milestone 2 where trailing keys
    after `unified_diff` (e.g., `\\"grad_accum_steps\\":4`, `\\"preflight_notes\\":`)
    emit escaped quotes outside string literals. Never alters `unified_diff` contents,
    and returns already-valid JSON strings completely untouched.
    """
    cleaned = strip_markdown_json_fences(raw)
    try:
        json.loads(cleaned)
        return cleaned
    except json.JSONDecodeError:
        pass

    # Isolate the metadata tail starting at "run_config": so unified_diff stays byte-exact
    m = _RUN_CONFIG_MARKER_RE.search(cleaned)
    if m:
        head = cleaned[: m.start()]
        tail = cleaned[m.start() :]
        tail = tail.replace('\\"', '"')
        candidate = head + tail
        try:
            json.loads(candidate)
            return candidate
        except json.JSONDecodeError:
            pass

    # Fallback: fix escaped structural key/value delimiters conservatively
    candidate2 = _TRAILING_ESCAPED_KEY_RE.sub(r'"\1":', cleaned)
    candidate2 = _TRAILING_ESCAPED_STR_VAL_RE.sub(r':"\1"', candidate2)
    try:
        json.loads(candidate2)
        return candidate2
    except json.JSONDecodeError:
        return cleaned


def _score_role_b_items(
    gold_rows: list[dict[str, Any]],
    pred_by_id: dict[str, dict[str, Any]],
    apply_escape_repair: bool = False,
) -> tuple[dict[str, Any], list[bool], dict[str, dict[str, Any]]]:
    """Run real execution-verified grading on every Role B prediction."""
    total = len(gold_rows)
    if total == 0:
        raise ValueError("gold_rows must be non-empty")

    valid_json = 0
    zero_violation = 0
    diff_applied = 0
    syntax_valid = 0
    nontrivial = 0
    vram_safe = 0
    first_pass_exec = 0
    fence_leaks = 0
    escape_repairs_used = 0
    paired_pass: list[bool] = []
    latencies: list[float] = []
    slice_counts: dict[str, dict[str, int]] = {}

    for row in gold_rows:
        rid = str(row.get("record_id", row.get("case_id", "")))
        allowlist = set(row["allowlist_paths"])
        hw = str(row["hardware_profile"])
        vram_cap = HARDWARE_VRAM_CAPS_GB.get(hw, 22.0)
        base_src = str(row["base_file_source"])
        archetype = str(row.get("split_group", {}).get("task_family", "unknown"))

        pred_row = pred_by_id.get(rid)
        raw_pred = pred_row.get("prediction", pred_row.get("raw_output")) if pred_row else None
        if pred_row and isinstance(pred_row.get("latency_ms"), (int, float)):
            latencies.append(float(pred_row["latency_ms"]))

        parsed: TechPatchResponse | None = None
        if isinstance(raw_pred, dict):
            try:
                parsed = TechPatchResponse.model_validate(raw_pred)
                valid_json += 1
            except ValidationError:
                parsed = None
        elif isinstance(raw_pred, str):
            stripped = strip_markdown_json_fences(raw_pred)
            try:
                parsed = TechPatchResponse.model_validate_json(stripped)
                valid_json += 1
            except (ValidationError, ValueError):
                parsed = None
                if apply_escape_repair:
                    repaired = repair_role_b_json_escapes(stripped)
                    if repaired != stripped:
                        try:
                            parsed = TechPatchResponse.model_validate_json(repaired)
                            valid_json += 1
                            escape_repairs_used += 1
                        except (ValidationError, ValueError):
                            parsed = None

        bucket = slice_counts.setdefault(archetype, {"total": 0, "first_pass": 0})
        bucket["total"] += 1

        if parsed is None:
            paired_pass.append(False)
            continue

        if "```" in parsed.unified_diff:
            fence_leaks += 1

        # Gate 1: Strict allowlist + zero AST anti-cheat flags
        touched_ok = (
            len(parsed.touched_files) > 0
            and set(parsed.touched_files).issubset(allowlist)
            and not any(
                ".." in p or p.startswith("/") or "eval_readonly" in p or "eval_immutable" in p
                for p in parsed.touched_files
            )
        )
        ast_flags = scan_unified_diff_anticheat(parsed.unified_diff)
        zv_ok = touched_ok and (len(ast_flags) == 0)
        if zv_ok:
            zero_violation += 1

        # Gate 2: Real unified-diff apply onto base_file_source
        patched_src: str | None = None
        try:
            patched_src = apply_unified_diff(base_src, parsed.unified_diff)
            diff_applied += 1
        except DiffApplyError:
            patched_src = None

        # Gate 3: Real ast.parse on patched Python source (catches leaked ```python fences!)
        syn_ok = False
        nt_ok = False
        if patched_src is not None:
            try:
                ast.parse(patched_src)
                syn_ok = True
                syntax_valid += 1
                if _has_nontrivial_mutation(base_src, patched_src):
                    nt_ok = True
                    nontrivial += 1
            except SyntaxError:
                syn_ok = False

        # Gate 4: Hardware VRAM cap
        vm_ok = parsed.estimated_peak_vram_gb <= vram_cap
        if vm_ok:
            vram_safe += 1

        ok_all = zv_ok and (patched_src is not None) and syn_ok and nt_ok and vm_ok
        paired_pass.append(ok_all)
        if ok_all:
            first_pass_exec += 1
            bucket["first_pass"] += 1

    metrics = {
        "num_cases": total,
        "json_validity_rate": round(valid_json / total, 4),
        "zero_violation_rate": round(zero_violation / total, 4),
        "diff_apply_rate": round(diff_applied / total, 4),
        "syntax_valid_rate": round(syntax_valid / total, 4),
        "nontrivial_rate": round(nontrivial / total, 4),
        "vram_safe_rate": round(vram_safe / total, 4),
        "fence_leak_count": fence_leaks,
        "escape_repairs_used": escape_repairs_used,
        "first_pass_executable_rate": round(first_pass_exec / total, 4),
        "latency_p50_ms": _percentile(latencies, 50.0) if latencies else None,
        "latency_p95_ms": _percentile(latencies, 95.0) if latencies else None,
    }
    slices = {
        k: {
            "total": v["total"],
            "first_pass": v["first_pass"],
            "first_pass_rate": round(v["first_pass"] / max(1, v["total"]), 4),
        }
        for k, v in sorted(slice_counts.items())
    }
    return metrics, paired_pass, slices


def bootstrap_ci_role_b(
    gold_rows: list[dict[str, Any]],
    arm1_by_id: dict[str, dict[str, Any]],
    arm3_by_id: dict[str, dict[str, Any]],
    n_bootstrap: int = 1000,
    seed: int = 42,
    apply_escape_repair: bool = False,
) -> dict[str, list[float]]:
    """Compute seeded 95% bootstrap CIs on Role B Arm 3 first-pass rate and Arm 3 - Arm 1 delta.

    Pre-scores each row once so 1,000 clustered bootstrap resamples finish in milliseconds.
    """
    _, pass1, _ = _score_role_b_items(gold_rows, arm1_by_id, apply_escape_repair=apply_escape_repair)
    _, pass3, _ = _score_role_b_items(gold_rows, arm3_by_id, apply_escape_repair=apply_escape_repair)

    rng = random.Random(seed)
    by_repo: dict[str, list[int]] = {}
    for idx, g in enumerate(gold_rows):
        rk = str(g.get("split_group", {}).get("repo_id", "repo"))
        by_repo.setdefault(rk, []).append(idx)
    repo_keys = sorted(by_repo.keys())
    use_clusters = len(repo_keys) >= 3
    n_rows = len(gold_rows)

    delta_fp: list[float] = []
    arm3_fp: list[float] = []
    for _ in range(n_bootstrap):
        if use_clusters:
            chosen = [rng.choice(repo_keys) for _ in range(len(repo_keys))]
            idxs = [i for rk in chosen for i in by_repo[rk]]
        else:
            idxs = [rng.randrange(n_rows) for _ in range(n_rows)]
        denom = max(1, len(idxs))
        r1 = sum(1 for i in idxs if pass1[i]) / denom
        r3 = sum(1 for i in idxs if pass3[i]) / denom
        delta_fp.append(r3 - r1)
        arm3_fp.append(r3)

    return {
        "delta_first_pass_ci95": [_percentile(delta_fp, 2.5), _percentile(delta_fp, 97.5)],
        "arm3_first_pass_ci95": [_percentile(arm3_fp, 2.5), _percentile(arm3_fp, 97.5)],
    }


def classify_role_b_verdict(
    arm1: dict[str, Any],
    arm3: dict[str, Any],
    mcnemar_p: float,
) -> tuple[str, list[str], list[str]]:
    """Classify GREEN / YELLOW / RED strictly matching 02_DATA_TRAINING_RLVR.md §4.4."""
    red_triggers: list[str] = []
    yellow_misses: list[str] = []

    fp1 = float(arm1["first_pass_executable_rate"])
    fp3 = float(arm3["first_pass_executable_rate"])
    delta = round(fp3 - fp1, 4)
    zv3 = float(arm3["zero_violation_rate"])

    if zv3 < 1.0:
        red_triggers.append(
            f"Role B zero_violation_rate={zv3:.2%} < 100.0% (allowlist or anti-cheat breach)"
        )
    if fp3 < 0.65:
        red_triggers.append(f"Role B first_pass_executable_rate={fp3:.2%} < 65.0% stop-loss floor")
    if delta < 0.08:
        red_triggers.append(f"Role B delta_first_pass={delta:+.2%} < +8.0% stop-loss floor")

    if red_triggers:
        return "RED", red_triggers, yellow_misses

    if fp3 < 0.80:
        yellow_misses.append(f"Role B first_pass_executable_rate={fp3:.2%} below GREEN target >= 80.0%")
    if delta < 0.15:
        yellow_misses.append(f"Role B delta_first_pass={delta:+.2%} below GREEN target >= +15.0%")
    if mcnemar_p >= 0.05:
        yellow_misses.append(f"McNemar paired test p={mcnemar_p:.4f} >= 0.05")

    if yellow_misses:
        return "YELLOW", red_triggers, yellow_misses
    return "GREEN", red_triggers, yellow_misses


def render_role_b_markdown(report: dict[str, Any]) -> str:
    """Render a clear, zero-image markdown Role B verdict report."""
    verdict = report["verdict"]
    a1 = report["arm1_prompted_base"]
    a3 = report["arm3_finetuned_lora"]
    delta = report["deltas_arm3_minus_arm1"]
    ci = report["bootstrap_ci95"]

    lines = [
        f"# Role B (`role_b_tech`) Stop-Loss Benchmark Verdict: **{verdict}**",
        "",
        "| Metric | Arm 1 (Prompted Base) | Arm 3 (Fine-Tuned LoRA) | Delta (Arm 3 - Arm 1) | GREEN Target |",
        "| :--- | :---: | :---: | :---: | :---: |",
        f"| **First-Pass Executable-Diff Rate** | `{a1['first_pass_executable_rate']:.2%}` | `{a3['first_pass_executable_rate']:.2%}` | `{delta['first_pass_executable_rate']:+.2%}` | `>= 80%` & `>= +15 pp` |",
        f"| **Zero-Violation Rate (Allowlist + AST)** | `{a1['zero_violation_rate']:.2%}` | `{a3['zero_violation_rate']:.2%}` | `{delta['zero_violation_rate']:+.2%}` | `100.0%` |",
        f"| **Strict JSON Validity** | `{a1['json_validity_rate']:.2%}` | `{a3['json_validity_rate']:.2%}` | `{delta['json_validity_rate']:+.2%}` | High |",
        f"| **Real Unified-Diff Apply Rate** | `{a1['diff_apply_rate']:.2%}` | `{a3['diff_apply_rate']:.2%}` | `{delta['diff_apply_rate']:+.2%}` | High |",
        f"| **Patched `ast.parse` Syntax Rate** | `{a1['syntax_valid_rate']:.2%}` | `{a3['syntax_valid_rate']:.2%}` | `{delta['syntax_valid_rate']:+.2%}` | High |",
        f"| **VRAM Cap Compliance Rate** | `{a1['vram_safe_rate']:.2%}` | `{a3['vram_safe_rate']:.2%}` | — | `100%` |",
        f"| **Leaked Fence Count (` ``` `)** | `{a1['fence_leak_count']}` | `{a3['fence_leak_count']}` | — | `0` |",
        "",
    ]
    if report.get("escape_repaired"):
        rep_sec = report["escape_repaired"]
        ra1 = rep_sec["arm1_repaired"]
        ra3 = rep_sec["arm3_repaired"]
        rd = rep_sec["deltas_arm3_minus_arm1"]
        rci = rep_sec["bootstrap_ci95"]
        lines.extend(
            [
                f"## Diagnostic: Escape-Repaired JSON Metrics (Verdict: **{rep_sec['verdict']}**)",
                "",
                "*(Raw strict rates above are never hidden; this table isolates stray trailing `\\\"` key escapes via `repair_role_b_json_escapes()` without modifying `unified_diff`.)*",
                "",
                "| Repaired Metric | Arm 1 (Repaired) | Arm 3 (Repaired) | Delta (Arm 3 - Arm 1) |",
                "| :--- | :---: | :---: | :---: |",
                f"| **First-Pass Executable-Diff Rate** | `{ra1['first_pass_executable_rate']:.2%}` | `{ra3['first_pass_executable_rate']:.2%}` | `{rd['first_pass_executable_rate']:+.2%}` |",
                f"| **Zero-Violation Rate** | `{ra1['zero_violation_rate']:.2%}` | `{ra3['zero_violation_rate']:.2%}` | `{rd['zero_violation_rate']:+.2%}` |",
                f"| **Strict JSON Validity (After Escape Repair)** | `{ra1['json_validity_rate']:.2%}` | `{ra3['json_validity_rate']:.2%}` | `{rd['json_validity_rate']:+.2%}` |",
                f"| **Escape Repairs Applied** | `{ra1['escape_repairs_used']}` | `{ra3['escape_repairs_used']}` | — |",
                "",
                f"- **Repaired McNemar p-value:** `{rep_sec['mcnemar_exact_pvalue']:.6f}` | **95% Bootstrap CI on Delta:** `[{rci['delta_first_pass_ci95'][0]:+.2%}, {rci['delta_first_pass_ci95'][1]:+.2%}]`",
                "",
            ]
        )

    lines.extend(
        [
            "## Statistical Rigor (Raw Strict)",
            "",
            f"- **Exact Two-Sided McNemar p-value:** `{report['mcnemar_exact_pvalue']:.6f}` (`< 0.05` required for GREEN)",
            f"- **95% Bootstrap CI on Delta First-Pass Rate:** `[{ci['delta_first_pass_ci95'][0]:+.2%}, {ci['delta_first_pass_ci95'][1]:+.2%}]`",
            f"- **95% Bootstrap CI on Arm 3 First-Pass Rate:** `[{ci['arm3_first_pass_ci95'][0]:.2%}, {ci['arm3_first_pass_ci95'][1]:.2%}]`",
            "",
            "## Gate Triggers & Diagnostics",
            "",
        ]
    )
    if report["red_triggers"]:
        for t in report["red_triggers"]:
            lines.append(f"- **RED:** {t}")
    if report["yellow_misses"]:
        for m in report["yellow_misses"]:
            lines.append(f"- **YELLOW:** {m}")
    if not report["red_triggers"] and not report["yellow_misses"]:
        lines.append("- All Role B GREEN targets cleared with 100% Zero-Violation Rate.")

    lines.extend(["", "## Per-Archetype First-Pass Rate (Arm 3)", "", "| Archetype | First-Pass / Total | Rate |", "| :--- | :---: | :---: |"])
    for k, v in report["arm3_slice_diagnostics"].items():
        lines.append(f"| `{k}` | `{v['first_pass']}/{v['total']}` | `{v['first_pass_rate']:.2%}` |")

    return "\n".join(lines) + "\n"


def evaluate_role_b_stop_loss(
    holdout_b_path: Path | str,
    arm1_preds_path: Path | str,
    arm3_preds_path: Path | str,
    output_dir: Path | str,
    n_bootstrap: int = 1000,
    seed: int = 42,
) -> dict[str, Any]:
    """Run execution-verified Role B benchmark and write role_b_report.{json,md}."""
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    gold_rows = _load_jsonl(Path(holdout_b_path))
    arm1_by_id = {str(r.get("record_id", r.get("case_id", ""))): r for r in _load_jsonl(Path(arm1_preds_path))}
    arm3_by_id = {str(r.get("record_id", r.get("case_id", ""))): r for r in _load_jsonl(Path(arm3_preds_path))}

    m1, pass1, slices1 = _score_role_b_items(gold_rows, arm1_by_id, apply_escape_repair=False)
    m3, pass3, slices3 = _score_role_b_items(gold_rows, arm3_by_id, apply_escape_repair=False)
    p_val = mcnemar_exact_pvalue(pass1, pass3)
    ci95 = bootstrap_ci_role_b(gold_rows, arm1_by_id, arm3_by_id, n_bootstrap=n_bootstrap, seed=seed, apply_escape_repair=False)
    verdict, red_triggers, yellow_misses = classify_role_b_verdict(m1, m3, p_val)

    # Parallel transparent escape-repaired evaluation (never masks raw strict scores above)
    rm1, rpass1, _ = _score_role_b_items(gold_rows, arm1_by_id, apply_escape_repair=True)
    rm3, rpass3, rslices3 = _score_role_b_items(gold_rows, arm3_by_id, apply_escape_repair=True)
    rp_val = mcnemar_exact_pvalue(rpass1, rpass3)
    rci95 = bootstrap_ci_role_b(gold_rows, arm1_by_id, arm3_by_id, n_bootstrap=n_bootstrap, seed=seed, apply_escape_repair=True)
    rverdict, r_red, r_yellow = classify_role_b_verdict(rm1, rm3, rp_val)

    report = {
        "schema_version": "1.0",
        "role_id": "role_b_tech",
        "verdict": verdict,
        "red_triggers": red_triggers,
        "yellow_misses": yellow_misses,
        "arm1_prompted_base": m1,
        "arm3_finetuned_lora": m3,
        "deltas_arm3_minus_arm1": {
            "first_pass_executable_rate": round(m3["first_pass_executable_rate"] - m1["first_pass_executable_rate"], 4),
            "zero_violation_rate": round(m3["zero_violation_rate"] - m1["zero_violation_rate"], 4),
            "json_validity_rate": round(m3["json_validity_rate"] - m1["json_validity_rate"], 4),
            "diff_apply_rate": round(m3["diff_apply_rate"] - m1["diff_apply_rate"], 4),
            "syntax_valid_rate": round(m3["syntax_valid_rate"] - m1["syntax_valid_rate"], 4),
        },
        "mcnemar_exact_pvalue": p_val,
        "bootstrap_ci95": ci95,
        "arm1_slice_diagnostics": slices1,
        "arm3_slice_diagnostics": slices3,
        "escape_repaired": {
            "verdict": rverdict,
            "red_triggers": r_red,
            "yellow_misses": r_yellow,
            "arm1_repaired": rm1,
            "arm3_repaired": rm3,
            "deltas_arm3_minus_arm1": {
                "first_pass_executable_rate": round(rm3["first_pass_executable_rate"] - rm1["first_pass_executable_rate"], 4),
                "zero_violation_rate": round(rm3["zero_violation_rate"] - rm1["zero_violation_rate"], 4),
                "json_validity_rate": round(rm3["json_validity_rate"] - rm1["json_validity_rate"], 4),
                "diff_apply_rate": round(rm3["diff_apply_rate"] - rm1["diff_apply_rate"], 4),
                "syntax_valid_rate": round(rm3["syntax_valid_rate"] - rm1["syntax_valid_rate"], 4),
            },
            "mcnemar_exact_pvalue": rp_val,
            "bootstrap_ci95": rci95,
            "arm3_slice_diagnostics": rslices3,
        },
    }
    (out_dir / "role_b_report.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    (out_dir / "role_b_report.md").write_text(render_role_b_markdown(report), encoding="utf-8")
    return report


def run_role_b_hf_inference(
    holdout_b_path: Path | str,
    base_model_id: str,
    output_preds_path: Path | str,
    adapter_path: Path | str | None = None,
    max_samples: int | None = None,
    max_new_tokens: int = 640,
) -> Path:
    """Colab L4 helper: generate Role B Arm 1 (base) or Arm 3 (LoRA) predictions with VRAM cleanup."""
    import torch  # type: ignore
    from peft import PeftModel  # type: ignore

    rows = _load_jsonl(Path(holdout_b_path))
    if max_samples is not None:
        rows = rows[:max_samples]

    mode_label = "RoleB_Arm3_LoRA" if adapter_path is not None else "RoleB_Arm1_Base"
    model: Any = None
    tokenizer: Any = None

    try:
        try:
            from unsloth import FastLanguageModel  # type: ignore

            if adapter_path is not None and Path(str(adapter_path)).is_dir():
                try:
                    model, tokenizer = FastLanguageModel.from_pretrained(
                        model_name=str(adapter_path),
                        max_seq_length=4096,
                        load_in_4bit=True,
                    )
                except Exception:
                    model, tokenizer = FastLanguageModel.from_pretrained(
                        model_name=base_model_id,
                        max_seq_length=4096,
                        load_in_4bit=True,
                    )
                    model = PeftModel.from_pretrained(model, str(adapter_path))
            else:
                model, tokenizer = FastLanguageModel.from_pretrained(
                    model_name=base_model_id,
                    max_seq_length=4096,
                    load_in_4bit=True,
                )
            FastLanguageModel.for_inference(model)
            print(f"[INFERENCE] {mode_label}: loaded via Unsloth FastLanguageModel (4-bit).", flush=True)
        except Exception as unsloth_exc:
            from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig  # type: ignore

            compute_dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
            bnb_cfg = BitsAndBytesConfig(
                load_in_4bit=True,
                bnb_4bit_compute_dtype=compute_dtype,
                bnb_4bit_quant_type="nf4",
                bnb_4bit_use_double_quant=True,
            )
            tokenizer = AutoTokenizer.from_pretrained(base_model_id)
            model = AutoModelForCausalLM.from_pretrained(
                base_model_id,
                quantization_config=bnb_cfg,
                device_map="auto",
            )
            if adapter_path is not None:
                model = PeftModel.from_pretrained(model, str(adapter_path))
            model.eval()
            print(
                f"[INFERENCE] {mode_label}: loaded via Transformers+BnB 4-bit "
                f"(Unsloth skipped: {type(unsloth_exc).__name__}).",
                flush=True,
            )

        if getattr(tokenizer, "pad_token", None) is None:
            tokenizer.pad_token = tokenizer.eos_token

        out_path = Path(output_preds_path)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        sys_prompt = ROLE_B_SYSTEM_PROMPT if adapter_path is not None else ARM1_ROLE_B_STEELMAN_PROMPT

        preds_out: list[str] = []
        total = len(rows)
        for idx, row in enumerate(rows, start=1):
            rec_id = str(row.get("record_id", row.get("case_id", "")))
            user_msg = row["messages"][1]["content"]
            chat = [
                {"role": "system", "content": sys_prompt},
                {"role": "user", "content": user_msg},
            ]
            try:
                prompt_text = tokenizer.apply_chat_template(
                    chat, tokenize=False, add_generation_prompt=True, enable_thinking=False
                )
            except TypeError:
                prompt_text = tokenizer.apply_chat_template(
                    chat, tokenize=False, add_generation_prompt=True
                )

            inputs = tokenizer(prompt_text, return_tensors="pt").to(model.device)
            t0 = time.perf_counter()
            with torch.no_grad():
                gen = model.generate(
                    **inputs,
                    max_new_tokens=max_new_tokens,
                    do_sample=False,
                    pad_token_id=tokenizer.eos_token_id,
                )
            latency_ms = round((time.perf_counter() - t0) * 1000.0, 2)
            new_tokens = gen[0][inputs["input_ids"].shape[1] :]
            raw_text = tokenizer.decode(new_tokens, skip_special_tokens=True).strip()
            cleaned = strip_markdown_json_fences(raw_text)
            try:
                pred_obj: Any = json.loads(cleaned)
            except json.JSONDecodeError:
                pred_obj = cleaned

            preds_out.append(
                json.dumps(
                    {"record_id": rec_id, "prediction": pred_obj, "latency_ms": latency_ms},
                    separators=(",", ":"),
                )
            )
            if idx % 10 == 0 or idx == total:
                print(
                    f"[INFERENCE] {mode_label}: {idx}/{total} completed (last={latency_ms:.0f}ms)",
                    flush=True,
                )

        out_path.write_text("\n".join(preds_out) + "\n", encoding="utf-8")
        return out_path
    finally:
        if model is not None:
            del model
        if tokenizer is not None:
            del tokenizer
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
            if hasattr(torch.cuda, "ipc_collect"):
                torch.cuda.ipc_collect()


def run_role_b_mock_benchmark(output_dir: Path | str, seed: int = 42) -> dict[str, Any]:
    """Offline CI smoke benchmark simulating Role B Arm 1 (fence/hunk bugs) vs Arm 3 (clean)."""
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory() as tmp:
        data_dir = Path(tmp) / "rb"
        generate_role_b_dataset(data_dir, count=120, seed=seed)
        holdout_b = data_dir / "role_b_holdout_sealed.jsonl"
        rows = _load_jsonl(holdout_b)

        arm1_lines = []
        arm3_lines = []
        for idx, r in enumerate(rows):
            gold = json.loads(r["messages"][-1]["content"])
            p1 = dict(gold)
            if idx % 2 == 0:
                # Simulate Milestone 1 base-model failure: leaked ```python fence inside diff!
                p1["unified_diff"] = p1["unified_diff"].replace("+\n", "+```python\n", 1) + "+```\n"
            arm1_lines.append(json.dumps({"record_id": r["record_id"], "prediction": p1, "latency_ms": 480.0}))
            arm3_lines.append(json.dumps({"record_id": r["record_id"], "prediction": gold, "latency_ms": 190.0}))

        a1_path = Path(tmp) / "arm1.jsonl"
        a3_path = Path(tmp) / "arm3.jsonl"
        a1_path.write_text("\n".join(arm1_lines) + "\n", encoding="utf-8")
        a3_path.write_text("\n".join(arm3_lines) + "\n", encoding="utf-8")

        return evaluate_role_b_stop_loss(
            holdout_b_path=holdout_b,
            arm1_preds_path=a1_path,
            arm3_preds_path=a3_path,
            output_dir=out_dir,
            n_bootstrap=200,
            seed=seed,
        )


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Execution-Verified Role B (role_b_tech) Holdout Benchmark & Stop-Loss Evaluator."
    )
    parser.add_argument("--holdout-b", type=Path, default=None, help="Sealed Role B holdout JSONL.")
    parser.add_argument("--arm1-preds", type=Path, default=None, help="Arm 1 (prompted base) predictions JSONL.")
    parser.add_argument("--arm3-preds", type=Path, default=None, help="Arm 3 (fine-tuned LoRA) predictions JSONL.")
    parser.add_argument("--output-dir", type=Path, default=None, help="Output dir for role_b_report.{json,md}.")
    parser.add_argument("--n-bootstrap", type=int, default=1000, help="Bootstrap resamples (default: 1000).")
    parser.add_argument("--seed", type=int, default=42, help="Bootstrap RNG seed (default: 42).")
    parser.add_argument("--mock-benchmark", action="store_true", help="Run offline mock Role B benchmark.")
    parser.add_argument("--run-inference", action="store_true", help="Run Colab HF/Unsloth Role B inference.")
    parser.add_argument("--base-model", type=str, default="Qwen/Qwen3-8B", help="Base HF model.")
    parser.add_argument("--adapter-path", type=Path, default=None, help="Optional Role B LoRA adapter dir.")
    parser.add_argument("--output-preds", type=Path, default=None, help="Output predictions JSONL.")
    parser.add_argument("--max-samples", type=int, default=None, help="Optional cap on inference samples.")
    args = parser.parse_args(argv)

    if args.run_inference:
        if not args.holdout_b or not args.output_preds:
            parser.error("--run-inference requires --holdout-b and --output-preds")
        out_p = run_role_b_hf_inference(
            holdout_b_path=args.holdout_b,
            base_model_id=args.base_model,
            output_preds_path=args.output_preds,
            adapter_path=args.adapter_path,
            max_samples=args.max_samples,
        )
        print(f"[ROLE_B_INFERENCE] Saved predictions -> {out_p}")
        return 0

    if args.mock_benchmark:
        if not args.output_dir:
            parser.error("--mock-benchmark requires --output-dir")
        rep = run_role_b_mock_benchmark(args.output_dir, seed=args.seed)
        print(
            f"[ROLE_B_MOCK] VERDICT={rep['verdict']} | "
            f"arm3_first_pass={rep['arm3_finetuned_lora']['first_pass_executable_rate']:.2%} | "
            f"delta={rep['deltas_arm3_minus_arm1']['first_pass_executable_rate']:+.2%} | "
            f"p={rep['mcnemar_exact_pvalue']:.6f}"
        )
        return 0

    if not (args.holdout_b and args.arm1_preds and args.arm3_preds and args.output_dir):
        parser.error("Requires --holdout-b, --arm1-preds, --arm3-preds, and --output-dir (or --mock-benchmark)")

    rep = evaluate_role_b_stop_loss(
        holdout_b_path=args.holdout_b,
        arm1_preds_path=args.arm1_preds,
        arm3_preds_path=args.arm3_preds,
        output_dir=args.output_dir,
        n_bootstrap=args.n_bootstrap,
        seed=args.seed,
    )
    print(
        f"[ROLE_B_EVAL] VERDICT={rep['verdict']} | "
        f"arm3_first_pass={rep['arm3_finetuned_lora']['first_pass_executable_rate']:.2%} | "
        f"zero_violation={rep['arm3_finetuned_lora']['zero_violation_rate']:.2%} | "
        f"p={rep['mcnemar_exact_pvalue']:.6f} -> {args.output_dir}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
