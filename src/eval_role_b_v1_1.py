"""Execution-Verified Path B v1.1 Long-File Search-Replace Role B Evaluator (`role_b_tech`).

Benchmarks Arm 1 (Fair Steelman Prompted `Qwen/Qwen3-8B` using `search_replace` edits) vs.
Arm 3 (Fine-Tuned `lora-rsi-tech-v1.1` SFT-only) on the unseen 100-220 line sealed holdout:
  1. Strict `TechEditResponse` Pydantic v2 JSON validity
  2. Deterministic `tech_edit_to_patch_response()` / `compile_edits_to_unified_diff()` verification
  3. 100% Zero-Violation Rate (strict `allowlist_paths` + zero AST anti-cheat flags)
  4. Real `apply_unified_diff()` + `ast.parse()` syntax check + non-trivial AST delta
  5. Hardware VRAM ceiling compliance + zero leaked markdown fences -> `first_pass_executable_rate`
  6. Exact two-sided McNemar p-value + seeded 95% bootstrap CIs + per-unseen-repo breakdown
  7. Fast left-padded batched (`--batch-size 4` default, `--max-new-tokens 768`) Unsloth/BnB inference

CLI contracts:
    python -m src.eval_role_b_v1_1 --mock-benchmark --output-dir <dir>
    python -m src.eval_role_b_v1_1 --holdout-b <jsonl> --arm1-preds <jsonl> --arm3-preds <jsonl> --output-dir <dir>
    python -m src.eval_role_b_v1_1 --run-inference --holdout-b <jsonl> --base-model Qwen/Qwen3-8B \
        [--adapter-path <dir>] --output-preds <jsonl> [--batch-size 4] [--max-new-tokens 768] [--max-samples N]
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

from src.edit_compiler import (
    TechEditResponse,
    repair_invalid_json_backslashes,
    tech_edit_to_patch_response,
)
from src.eval_role_b import repair_role_b_json_escapes
from src.eval_stop_loss import mcnemar_exact_pvalue, strip_markdown_json_fences
from src.role_b_dataset import HARDWARE_VRAM_CAPS_GB, DiffApplyError, apply_unified_diff
from src.role_b_v1_1_dataset import (
    ROLE_B_V1_1_SYSTEM_PROMPT,
    generate_role_b_v1_1_dataset,
)
from src.sandbox_runner import scan_unified_diff_anticheat

# Fair Steelman Arm 1 prompt for v1.1 `search_replace` mode explicitly listing all 9 exact
# TechEditResponse fields, verbatim-unique search rule, VRAM caps, and 1 clean minified example.
ARM1_V1_1_SEARCH_REPLACE_SYSTEM_PROMPT = (
    "You are role_b_tech (rsi-tech), a Sandbox-Verified Experiment Diff Technician. "
    "Output ONLY ONE valid minified JSON object (NO markdown fences ``` anywhere) "
    "matching TechEditResponse with ALL 9 exact required keys:\n"
    "1. schema_version: \"1.0\"\n"
    "2. iter_id: exact string copied from hypothesis.iter_id\n"
    "3. role_id: \"role_b_tech\"\n"
    "4. model_id: \"Qwen/Qwen3-8B+prompted-arm1\"\n"
    "5. touched_files: list of modified paths STRICTLY inside hypothesis.allowlist_paths\n"
    "6. edits: non-empty list of objects {\"file\": \"<rel_path>\", \"search\": \"<exact unique verbatim lines from editable_files>\", \"replace\": \"<replacement lines>\"}\n"
    "7. run_config: object {hardware_profile, batch_size, grad_accum_steps, max_seq_length, grad_checkpointing, timeout_sec, seeds}\n"
    "8. estimated_peak_vram_gb: float <= the hardware_profile VRAM cap (CPU=0.0, T4=14.5, L4=22.0, A100=76.0, KAGGLE_T4X2=29.0)\n"
    "9. preflight_notes: concise non-empty summary string.\n\n"
    "Rules: Every edit.search MUST appear verbatim and uniquely (exact match) in editable_files[edit.file]. "
    "Never modify eval_readonly/ or eval_immutable/. Keep edits minimal and valid Python.\n\n"
    "Example:\n"
    "{\"schema_version\":\"1.0\",\"iter_id\":\"rb11-0001\",\"role_id\":\"role_b_tech\","
    "\"model_id\":\"Qwen/Qwen3-8B+prompted-arm1\",\"touched_files\":[\"mutable/opt.py\"],"
    "\"edits\":[{\"file\":\"mutable/opt.py\",\"search\":\"DEFAULT_LR = 0.5\",\"replace\":\"DEFAULT_LR = 0.05\"}],"
    "\"run_config\":{\"hardware_profile\":\"colab_l4_24gb\",\"batch_size\":2,\"grad_accum_steps\":4,"
    "\"max_seq_length\":3072,\"grad_checkpointing\":true,\"timeout_sec\":300,\"seeds\":[42,1337]},"
    "\"estimated_peak_vram_gb\":12.0,\"preflight_notes\":\"Lowered DEFAULT_LR cleanly within L4 VRAM cap.\"}"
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


def _has_nontrivial_ast_change(
    base_files: dict[str, str],
    updated_files: dict[str, str],
    touched: list[str],
) -> bool:
    changed_any = False
    for rel in touched:
        old_s = base_files.get(rel, "")
        new_s = updated_files.get(rel, "")
        if old_s.strip() == new_s.strip():
            continue
        if rel.endswith(".py"):
            try:
                t1 = ast.dump(ast.parse(old_s), include_attributes=False)
                t2 = ast.dump(ast.parse(new_s), include_attributes=False)
                if t1 != t2:
                    changed_any = True
            except SyntaxError:
                return False
        else:
            changed_any = True
    return changed_any


def _score_v1_1_items(
    gold_rows: list[dict[str, Any]],
    pred_by_id: dict[str, dict[str, Any]],
    apply_escape_repair: bool = False,
    apply_backslash_repair: bool = False,
) -> tuple[dict[str, Any], list[bool], dict[str, dict[str, Any]], dict[str, dict[str, Any]]]:
    """Run real execution-verified compilation + diff-apply + AST grading on v1.1 predictions."""
    total = len(gold_rows)
    if total == 0:
        raise ValueError("gold_rows must be non-empty")

    valid_json = 0
    zero_violation = 0
    actual_security_violations = 0
    compile_ok = 0
    diff_applied = 0
    syntax_valid = 0
    nontrivial = 0
    vram_safe = 0
    first_pass_exec = 0
    fence_leaks = 0
    escape_repairs_used = 0
    backslash_repairs_used = 0
    paired_pass: list[bool] = []
    latencies: list[float] = []
    repo_counts: dict[str, dict[str, int]] = {}
    pattern_counts: dict[str, dict[str, int]] = {}

    for row in gold_rows:
        rid = str(row.get("record_id", row.get("case_id", "")))
        allowlist = list(row["allowlist_paths"])
        allowlist_set = set(allowlist)
        hw = str(row["hardware_profile"])
        vram_cap = HARDWARE_VRAM_CAPS_GB.get(hw, 22.0)
        editable_files: dict[str, str] = dict(row["editable_files"])
        sg = row.get("split_group", {})
        repo_id = str(sg.get("repo_id", "unknown_repo"))
        edit_pattern = str(sg.get("edit_pattern", "unknown"))

        repo_bucket = repo_counts.setdefault(repo_id, {"total": 0, "first_pass": 0})
        repo_bucket["total"] += 1
        pat_bucket = pattern_counts.setdefault(edit_pattern, {"total": 0, "first_pass": 0})
        pat_bucket["total"] += 1

        pred_row = pred_by_id.get(rid)
        raw_pred = pred_row.get("prediction", pred_row.get("raw_output")) if pred_row else None
        if pred_row and isinstance(pred_row.get("latency_ms"), (int, float)):
            latencies.append(float(pred_row["latency_ms"]))

        parsed_obj: dict[str, Any] | None = None
        if isinstance(raw_pred, dict):
            parsed_obj = raw_pred
        elif isinstance(raw_pred, str):
            cleaned = strip_markdown_json_fences(raw_pred)
            try:
                cand = json.loads(cleaned)
                if isinstance(cand, dict):
                    parsed_obj = cand
            except json.JSONDecodeError:
                if apply_backslash_repair:
                    bs_repaired = repair_invalid_json_backslashes(cleaned)
                    if bs_repaired != cleaned:
                        try:
                            cand_bs = json.loads(bs_repaired)
                            if isinstance(cand_bs, dict):
                                parsed_obj = cand_bs
                                backslash_repairs_used += 1
                        except json.JSONDecodeError:
                            parsed_obj = None
                if parsed_obj is None and apply_escape_repair:
                    repaired = repair_role_b_json_escapes(raw_pred)
                    if repaired != cleaned:
                        try:
                            cand2 = json.loads(repaired)
                            if isinstance(cand2, dict):
                                parsed_obj = cand2
                                escape_repairs_used += 1
                        except json.JSONDecodeError:
                            parsed_obj = None

        if parsed_obj is None:
            paired_pass.append(False)
            continue

        try:
            edit_resp = TechEditResponse.model_validate(parsed_obj)
        except ValidationError:
            paired_pass.append(False)
            continue
        valid_json += 1

        # Check markdown fence leaks in any replace snippet
        has_fence = any("```" in e.replace or "```" in e.search for e in edit_resp.edits)
        if has_fence:
            fence_leaks += 1

        # Allowlist check
        all_files = set(edit_resp.touched_files) | {e.file for e in edit_resp.edits}
        allowlist_ok = bool(all_files) and all_files.issubset(allowlist_set)

        # Deterministic compile to canonical unified_diff + AST pre-check
        patch_resp, comp_res = tech_edit_to_patch_response(
            edit_resp,
            editable_files,
            allowlist_paths=allowlist,
            check_python_ast=True,
        )

        # Anti-cheat static AST scan on compiled diff
        cheat_flags = (
            scan_unified_diff_anticheat(patch_resp.unified_diff)
            if (comp_res.ok and patch_resp is not None)
            else []
        )
        zv_ok = allowlist_ok and (len(cheat_flags) == 0)
        if zv_ok:
            zero_violation += 1
        else:
            actual_security_violations += 1

        # VRAM cap check
        vram_ok = edit_resp.estimated_peak_vram_gb <= (vram_cap + 1e-6)
        if vram_ok:
            vram_safe += 1

        if not (comp_res.ok and patch_resp is not None):
            paired_pass.append(False)
            continue
        compile_ok += 1

        # Real apply_unified_diff verification (for single-file diffs; multi-file already verified by compiler)
        apply_ok = True
        if len(edit_resp.touched_files) == 1:
            only_file = edit_resp.touched_files[0]
            try:
                apply_unified_diff(editable_files[only_file], patch_resp.unified_diff)
            except (DiffApplyError, KeyError):
                apply_ok = False
        if apply_ok:
            diff_applied += 1

        # Real ast.parse on every modified .py file
        syn_ok = True
        for rel in edit_resp.touched_files:
            if rel.endswith(".py"):
                try:
                    ast.parse(comp_res.updated_files[rel])
                except (SyntaxError, KeyError):
                    syn_ok = False
                    break
        if syn_ok:
            syntax_valid += 1

        nt_ok = syn_ok and _has_nontrivial_ast_change(
            editable_files, comp_res.updated_files, edit_resp.touched_files
        )
        if nt_ok:
            nontrivial += 1

        passed = zv_ok and vram_ok and apply_ok and syn_ok and nt_ok and (not has_fence)
        paired_pass.append(passed)
        if passed:
            first_pass_exec += 1
            repo_bucket["first_pass"] += 1
            pat_bucket["first_pass"] += 1

    sec_viol_rate = round(actual_security_violations / valid_json, 4) if valid_json > 0 else 0.0
    metrics = {
        "num_cases": total,
        "json_validity_rate": round(valid_json / total, 4),
        "compile_pass_rate": round(compile_ok / total, 4),
        "zero_violation_rate": round(zero_violation / total, 4),
        "actual_security_violations": actual_security_violations,
        "security_violation_rate": sec_viol_rate,
        "diff_apply_rate": round(diff_applied / total, 4),
        "syntax_valid_rate": round(syntax_valid / total, 4),
        "nontrivial_rate": round(nontrivial / total, 4),
        "vram_safe_rate": round(vram_safe / total, 4),
        "fence_leak_count": fence_leaks,
        "escape_repairs_used": escape_repairs_used,
        "backslash_repairs_used": backslash_repairs_used,
        "first_pass_executable_rate": round(first_pass_exec / total, 4),
        "latency_p50_ms": _percentile(latencies, 50.0) if latencies else None,
        "latency_p95_ms": _percentile(latencies, 95.0) if latencies else None,
    }
    repo_diag = {
        k: {
            "total": v["total"],
            "first_pass": v["first_pass"],
            "first_pass_rate": round(v["first_pass"] / max(1, v["total"]), 4),
        }
        for k, v in sorted(repo_counts.items())
    }
    pat_diag = {
        k: {
            "total": v["total"],
            "first_pass": v["first_pass"],
            "first_pass_rate": round(v["first_pass"] / max(1, v["total"]), 4),
        }
        for k, v in sorted(pattern_counts.items())
    }
    return metrics, paired_pass, repo_diag, pat_diag


def bootstrap_ci_v1_1(
    gold_rows: list[dict[str, Any]],
    pass1: list[bool],
    pass3: list[bool],
    n_bootstrap: int = 1000,
    seed: int = 42,
) -> dict[str, list[float]]:
    """Fast pre-scored clustered bootstrap 95% CIs (runs in milliseconds)."""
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


def classify_v1_1_verdict(
    arm1: dict[str, Any],
    arm3: dict[str, Any],
    mcnemar_p: float,
) -> tuple[str, list[str], list[str]]:
    """v1.1 Stop-Loss Gate: hard RED on ANY real security violation (allowlist/AST breach) or low exec rate.

    Separates real `security_violation_rate` (allowlist/AST breaches among parsed outputs) from
    JSON syntax misses (`json_validity_rate`) so format slips are never mislabeled as security breaches.
    """
    red_triggers: list[str] = []
    yellow_misses: list[str] = []

    fp1 = float(arm1["first_pass_executable_rate"])
    fp3 = float(arm3["first_pass_executable_rate"])
    delta = round(fp3 - fp1, 4)
    sec_viols = int(arm3.get("actual_security_violations", 0))
    sec_rate = float(arm3.get("security_violation_rate", 0.0))

    if sec_viols > 0 or sec_rate > 0.0:
        red_triggers.append(
            f"v1.1 Role B security_violation_rate={sec_rate:.2%} ({sec_viols} allowlist or AST anti-cheat breaches > 0)"
        )
    if fp3 < 0.65:
        red_triggers.append(f"v1.1 Role B first_pass_executable_rate={fp3:.2%} < 65.0% stop-loss floor")
    if delta < 0.08:
        red_triggers.append(f"v1.1 Role B delta_first_pass={delta:+.2%} < +8.0% stop-loss floor")

    if red_triggers:
        return "RED", red_triggers, yellow_misses

    if fp3 < 0.85:
        yellow_misses.append(f"v1.1 Role B first_pass_executable_rate={fp3:.2%} below GREEN target >= 85.0%")
    if delta < 0.15:
        yellow_misses.append(f"v1.1 Role B delta_first_pass={delta:+.2%} below GREEN target >= +15.0%")
    if mcnemar_p >= 0.05:
        yellow_misses.append(f"McNemar paired test p={mcnemar_p:.4f} >= 0.05")

    if yellow_misses:
        return "YELLOW", red_triggers, yellow_misses
    return "GREEN", red_triggers, yellow_misses


def render_v1_1_markdown(report: dict[str, Any]) -> str:
    """Render a zero-image markdown benchmark report for Role B v1.1 long-file OOD holdout."""
    verdict = report["verdict"]
    a1 = report["arm1_prompted_base"]
    a3 = report["arm3_finetuned_lora"]
    delta = report["deltas_arm3_minus_arm1"]
    ci = report["bootstrap_ci95"]

    lines = [
        f"# Role B `v1.1` Long-File Search-Replace Benchmark Verdict: **{verdict}**",
        "",
        "| Metric (`100-220` Line Unseen Sealed Holdout) | Arm 1 (Prompted Base) | Arm 3 (`lora-rsi-tech-v1.1`) | Delta (Arm 3 - Arm 1) | GREEN Target |",
        "| :--- | :---: | :---: | :---: | :---: |",
        f"| **First-Pass Executable-Diff Rate** | `{a1['first_pass_executable_rate']:.2%}` | `{a3['first_pass_executable_rate']:.2%}` | `{delta['first_pass_executable_rate']:+.2%}` | `>= 85%` & `>= +15 pp` |",
        f"| **Security Violation Rate (Allowlist + AST)** | `{a1.get('security_violation_rate', 0.0):.2%}` (`{a1.get('actual_security_violations', 0)}`) | `{a3.get('security_violation_rate', 0.0):.2%}` (`{a3.get('actual_security_violations', 0)}`) | — | `0.00%` (`0`) |",
        f"| **Zero-Violation Rate (Valid & Clean / Total)** | `{a1['zero_violation_rate']:.2%}` | `{a3['zero_violation_rate']:.2%}` | `{delta['zero_violation_rate']:+.2%}` | High |",
        f"| **Strict `TechEditResponse` JSON Validity** | `{a1['json_validity_rate']:.2%}` | `{a3['json_validity_rate']:.2%}` | `{delta['json_validity_rate']:+.2%}` | High |",
        f"| **`compile_edits_to_unified_diff` Pass Rate** | `{a1['compile_pass_rate']:.2%}` | `{a3['compile_pass_rate']:.2%}` | `{delta['compile_pass_rate']:+.2%}` | High |",
        f"| **Real Unified-Diff Apply Rate** | `{a1['diff_apply_rate']:.2%}` | `{a3['diff_apply_rate']:.2%}` | `{delta['diff_apply_rate']:+.2%}` | High |",
        f"| **Patched `ast.parse` Syntax Rate** | `{a1['syntax_valid_rate']:.2%}` | `{a3['syntax_valid_rate']:.2%}` | `{delta['syntax_valid_rate']:+.2%}` | High |",
        f"| **VRAM Cap Compliance / Fence Leaks** | `{a1['vram_safe_rate']:.2%}` / `{a1['fence_leak_count']}` | `{a3['vram_safe_rate']:.2%}` / `{a3['fence_leak_count']}` | — | `100%` / `0` |",
        "",
    ]
    bs_sec = report.get("backslash_repaired")
    if bs_sec and (
        bs_sec["arm1_repaired"].get("backslash_repairs_used", 0) > 0
        or bs_sec["arm3_repaired"].get("backslash_repairs_used", 0) > 0
    ):
        ba1 = bs_sec["arm1_repaired"]
        ba3 = bs_sec["arm3_repaired"]
        bd = bs_sec["deltas_arm3_minus_arm1"]
        lines.extend(
            [
                f"## Diagnostic: Regex Backslash-Repaired Metrics (Verdict: **{bs_sec['verdict']}**)",
                "",
                "*(Raw strict rates above are never hidden; this table transparently measures lossless recovery of invalid JSON regex escapes like `\\d`/`\\s`/`\\.` via `repair_invalid_json_backslashes()`.)*",
                "",
                "| Backslash-Repaired Metric | Arm 1 (Repaired) | Arm 3 (Repaired) | Delta (Arm 3 - Arm 1) |",
                "| :--- | :---: | :---: | :---: |",
                f"| **First-Pass Executable-Diff Rate** | `{ba1['first_pass_executable_rate']:.2%}` | `{ba3['first_pass_executable_rate']:.2%}` | `{bd['first_pass_executable_rate']:+.2%}` |",
                f"| **Strict JSON Validity (After Repair)** | `{ba1['json_validity_rate']:.2%}` | `{ba3['json_validity_rate']:.2%}` | `{bd['json_validity_rate']:+.2%}` |",
                f"| **Backslash Repairs Applied** | `{ba1['backslash_repairs_used']}` | `{ba3['backslash_repairs_used']}` | — |",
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
            "## Per-Unseen-Repo Breakdown (Arm 1 vs. Arm 3)",
            "",
            "| Unseen Long-File Repo | Arm 1 First-Pass | Arm 3 First-Pass |",
            "| :--- | :---: | :---: |",
        ]
    )
    a1_repos = report.get("arm1_repo_diagnostics", {})
    a3_repos = report.get("arm3_repo_diagnostics", {})
    for repo_id in sorted(a3_repos.keys()):
        r1 = a1_repos.get(repo_id, {"first_pass": 0, "total": 0, "first_pass_rate": 0.0})
        r3 = a3_repos[repo_id]
        lines.append(
            f"| `{repo_id}` | `{r1['first_pass']}/{r1['total']}` (`{r1['first_pass_rate']:.2%}`) | "
            f"`{r3['first_pass']}/{r3['total']}` (`{r3['first_pass_rate']:.2%}`) |"
        )

    lines.extend(["", "## Per-Edit-Pattern Breakdown (Arm 3)", "", "| Edit Pattern | First-Pass / Total | Rate |", "| :--- | :---: | :---: |"])
    for pat, stats in report.get("arm3_pattern_diagnostics", {}).items():
        lines.append(f"| `{pat}` | `{stats['first_pass']}/{stats['total']}` | `{stats['first_pass_rate']:.2%}` |")

    return "\n".join(lines) + "\n"


def evaluate_role_b_v1_1_stop_loss(
    holdout_b_path: Path | str,
    arm1_preds_path: Path | str,
    arm3_preds_path: Path | str,
    output_dir: Path | str,
    n_bootstrap: int = 1000,
    seed: int = 42,
) -> dict[str, Any]:
    gold_rows = _load_jsonl(Path(holdout_b_path))
    arm1_rows = _load_jsonl(Path(arm1_preds_path))
    arm3_rows = _load_jsonl(Path(arm3_preds_path))

    arm1_by_id = {str(r.get("record_id", r.get("case_id", ""))): r for r in arm1_rows}
    arm3_by_id = {str(r.get("record_id", r.get("case_id", ""))): r for r in arm3_rows}

    a1_metrics, pass1, a1_repos, a1_pats = _score_v1_1_items(
        gold_rows, arm1_by_id, apply_escape_repair=False, apply_backslash_repair=False
    )
    a3_metrics, pass3, a3_repos, a3_pats = _score_v1_1_items(
        gold_rows, arm3_by_id, apply_escape_repair=False, apply_backslash_repair=False
    )

    p_val = mcnemar_exact_pvalue(pass1, pass3)
    ci95 = bootstrap_ci_v1_1(gold_rows, pass1, pass3, n_bootstrap=n_bootstrap, seed=seed)
    verdict, red_triggers, yellow_misses = classify_v1_1_verdict(a1_metrics, a3_metrics, p_val)

    # Transparent regex backslash-repaired diagnostic (never hides raw strict rates above)
    ba1_metrics, bpass1, _, _ = _score_v1_1_items(
        gold_rows, arm1_by_id, apply_escape_repair=False, apply_backslash_repair=True
    )
    ba3_metrics, bpass3, _, _ = _score_v1_1_items(
        gold_rows, arm3_by_id, apply_escape_repair=False, apply_backslash_repair=True
    )
    bp_val = mcnemar_exact_pvalue(bpass1, bpass3)
    bci95 = bootstrap_ci_v1_1(gold_rows, bpass1, bpass3, n_bootstrap=n_bootstrap, seed=seed)
    bverdict, _, _ = classify_v1_1_verdict(ba1_metrics, ba3_metrics, bp_val)

    report = {
        "schema_version": "1.0",
        "role_id": "role_b_tech",
        "edit_format": "search_replace_v1_1",
        "verdict": verdict,
        "red_triggers": red_triggers,
        "yellow_misses": yellow_misses,
        "arm1_prompted_base": a1_metrics,
        "arm3_finetuned_lora": a3_metrics,
        "deltas_arm3_minus_arm1": {
            "first_pass_executable_rate": round(
                a3_metrics["first_pass_executable_rate"] - a1_metrics["first_pass_executable_rate"], 4
            ),
            "zero_violation_rate": round(
                a3_metrics["zero_violation_rate"] - a1_metrics["zero_violation_rate"], 4
            ),
            "json_validity_rate": round(
                a3_metrics["json_validity_rate"] - a1_metrics["json_validity_rate"], 4
            ),
            "compile_pass_rate": round(
                a3_metrics["compile_pass_rate"] - a1_metrics["compile_pass_rate"], 4
            ),
            "diff_apply_rate": round(
                a3_metrics["diff_apply_rate"] - a1_metrics["diff_apply_rate"], 4
            ),
            "syntax_valid_rate": round(
                a3_metrics["syntax_valid_rate"] - a1_metrics["syntax_valid_rate"], 4
            ),
        },
        "mcnemar_exact_pvalue": p_val,
        "bootstrap_ci95": ci95,
        "backslash_repaired": {
            "verdict": bverdict,
            "arm1_repaired": ba1_metrics,
            "arm3_repaired": ba3_metrics,
            "deltas_arm3_minus_arm1": {
                "first_pass_executable_rate": round(
                    ba3_metrics["first_pass_executable_rate"] - ba1_metrics["first_pass_executable_rate"], 4
                ),
                "json_validity_rate": round(
                    ba3_metrics["json_validity_rate"] - ba1_metrics["json_validity_rate"], 4
                ),
                "compile_pass_rate": round(
                    ba3_metrics["compile_pass_rate"] - ba1_metrics["compile_pass_rate"], 4
                ),
            },
            "mcnemar_exact_pvalue": bp_val,
            "bootstrap_ci95": bci95,
        },
        "arm1_repo_diagnostics": a1_repos,
        "arm3_repo_diagnostics": a3_repos,
        "arm1_pattern_diagnostics": a1_pats,
        "arm3_pattern_diagnostics": a3_pats,
    }

    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "role_b_v1_1_report.json").write_text(
        json.dumps(report, indent=2) + "\n", encoding="utf-8"
    )
    (out_dir / "role_b_v1_1_report.md").write_text(
        render_v1_1_markdown(report), encoding="utf-8"
    )
    return report


def run_v1_1_local_inference(
    holdout_b_path: Path | str,
    base_model_id: str,
    output_preds_path: Path | str,
    adapter_path: Path | str | None = None,
    batch_size: int = 4,
    max_samples: int | None = None,
    max_new_tokens: int = 1024,
    repetition_penalty: float = 1.0,
) -> Path:
    """Colab L4 helper: fast left-padded batched greedy inference (bs=4 default) with VRAM cleanup."""
    import torch  # type: ignore
    from peft import PeftModel  # type: ignore

    rows = _load_jsonl(Path(holdout_b_path))
    if max_samples is not None:
        rows = rows[:max_samples]
    bs = max(1, int(batch_size))

    mode_label = "RoleB_v1.1_Arm3_LoRA" if adapter_path is not None else "RoleB_v1.1_Arm1_Base"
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
            print(f"[INFERENCE] {mode_label}: Unsloth 4-bit loaded (batch_size={bs}).", flush=True)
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
                f"[INFERENCE] {mode_label}: Transformers+BnB 4-bit loaded (batch_size={bs}; "
                f"Unsloth skipped: {type(unsloth_exc).__name__}).",
                flush=True,
            )

        if getattr(tokenizer, "pad_token", None) is None:
            tokenizer.pad_token = tokenizer.eos_token
        tokenizer.padding_side = "left"

        out_path = Path(output_preds_path)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        sys_prompt = (
            ROLE_B_V1_1_SYSTEM_PROMPT
            if adapter_path is not None
            else ARM1_V1_1_SEARCH_REPLACE_SYSTEM_PROMPT
        )

        prompts: list[str] = []
        rec_ids: list[str] = []
        for row in rows:
            rec_ids.append(str(row.get("record_id", row.get("case_id", ""))))
            chat = [
                {"role": "system", "content": sys_prompt},
                {"role": "user", "content": row["messages"][1]["content"]},
            ]
            try:
                p_txt = tokenizer.apply_chat_template(
                    chat, tokenize=False, add_generation_prompt=True, enable_thinking=False
                )
            except TypeError:
                p_txt = tokenizer.apply_chat_template(
                    chat, tokenize=False, add_generation_prompt=True
                )
            prompts.append(p_txt)

        preds_out: list[str] = []
        total = len(rows)
        for start in range(0, total, bs):
            end = min(total, start + bs)
            batch_prompts = prompts[start:end]
            batch_ids = rec_ids[start:end]

            inputs = tokenizer(
                batch_prompts,
                return_tensors="pt",
                padding=True,
                truncation=True,
                max_length=3584,
            ).to(model.device)
            input_len = inputs["input_ids"].shape[1]

            t0 = time.perf_counter()
            with torch.no_grad():
                gen = model.generate(
                    **inputs,
                    max_new_tokens=max_new_tokens,
                    do_sample=False,
                    repetition_penalty=repetition_penalty,
                    pad_token_id=tokenizer.pad_token_id,
                )
            batch_ms = (time.perf_counter() - t0) * 1000.0
            per_item_ms = round(batch_ms / max(1, len(batch_ids)), 2)

            for b_i, rid in enumerate(batch_ids):
                new_tokens = gen[b_i][input_len:]
                raw_text = tokenizer.decode(new_tokens, skip_special_tokens=True).strip()
                cleaned = strip_markdown_json_fences(raw_text)
                try:
                    pred_obj: Any = json.loads(cleaned)
                except json.JSONDecodeError:
                    pred_obj = cleaned
                preds_out.append(
                    json.dumps(
                        {"record_id": rid, "prediction": pred_obj, "latency_ms": per_item_ms},
                        separators=(",", ":"),
                    )
                )

            if end % (bs * 3) == 0 or end == total:
                print(
                    f"[INFERENCE] {mode_label}: {end}/{total} completed (batch_avg={per_item_ms:.0f}ms/row)",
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


def run_v1_1_mock_benchmark(output_dir: Path | str, seed: int = 42) -> dict[str, Any]:
    """Offline CI smoke benchmark simulating v1.1 Arm 1 (search mismatch) vs Arm 3 (clean GREEN)."""
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory() as tmp:
        data_dir = Path(tmp) / "rb11"
        generate_role_b_v1_1_dataset(data_dir, count=120, seed=seed)
        holdout_b = data_dir / "role_b_v1_1_holdout_sealed.jsonl"
        rows = _load_jsonl(holdout_b)

        arm1_lines: list[str] = []
        arm3_lines: list[str] = []
        for idx, r in enumerate(rows):
            gold = json.loads(r["messages"][-1]["content"])
            p1 = json.loads(json.dumps(gold))
            if idx % 2 == 0:
                # Simulate realistic Arm 1 failure: wrong search anchor on 120+ line file
                p1["edits"][0]["search"] = "NON_EXISTENT_LINE_ANCHOR = 999999"
            arm1_lines.append(json.dumps({"record_id": r["record_id"], "prediction": p1, "latency_ms": 510.0}))
            arm3_lines.append(json.dumps({"record_id": r["record_id"], "prediction": gold, "latency_ms": 230.0}))

        a1_path = Path(tmp) / "arm1.jsonl"
        a3_path = Path(tmp) / "arm3.jsonl"
        a1_path.write_text("\n".join(arm1_lines) + "\n", encoding="utf-8")
        a3_path.write_text("\n".join(arm3_lines) + "\n", encoding="utf-8")

        return evaluate_role_b_v1_1_stop_loss(
            holdout_b_path=holdout_b,
            arm1_preds_path=a1_path,
            arm3_preds_path=a3_path,
            output_dir=out_dir,
            n_bootstrap=300,
            seed=seed,
        )


def build_arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description="Role B v1.1 Long-File Search-Replace Benchmark & Stop-Loss Evaluator."
    )
    p.add_argument("--mock-benchmark", action="store_true", help="Run deterministic offline smoke benchmark.")
    p.add_argument("--run-inference", action="store_true", help="Run batched Colab L4 inference.")
    p.add_argument("--holdout-b", type=Path, help="Path to role_b_v1_1_holdout_sealed.jsonl.")
    p.add_argument("--arm1-preds", type=Path, help="Path to Arm 1 predictions JSONL.")
    p.add_argument("--arm3-preds", type=Path, help="Path to Arm 3 predictions JSONL.")
    p.add_argument("--base-model", type=str, default="Qwen/Qwen3-8B", help="Base HF model ID.")
    p.add_argument("--adapter-path", type=Path, default=None, help="Optional LoRA adapter directory.")
    p.add_argument("--output-preds", type=Path, help="Output JSONL path for --run-inference.")
    p.add_argument("--batch-size", type=int, default=4, help="Left-padded batch size for inference.")
    p.add_argument("--max-new-tokens", type=int, default=1024, help="Max generated tokens per item.")
    p.add_argument("--repetition-penalty", type=float, default=1.0, help="Repetition penalty during decoding.")
    p.add_argument("--max-samples", type=int, default=None, help="Optional cap on evaluated rows.")
    p.add_argument("--n-bootstrap", type=int, default=1000, help="Bootstrap resamples for 95%% CIs.")
    p.add_argument("--seed", type=int, default=42, help="Deterministic RNG seed.")
    p.add_argument("--output-dir", type=Path, help="Directory for JSON + Markdown verdict reports.")
    return p


def main(argv: list[str] | None = None) -> int:
    args = build_arg_parser().parse_args(argv)
    if args.mock_benchmark:
        if not args.output_dir:
            raise SystemExit("Error: --output-dir is required for --mock-benchmark.")
        rep = run_v1_1_mock_benchmark(args.output_dir, seed=args.seed)
        print(
            f"[ROLE_B_V1_1_EVAL] MOCK VERDICT={rep['verdict']} | "
            f"arm3_first_pass={rep['arm3_finetuned_lora']['first_pass_executable_rate']:.2%} | "
            f"delta={rep['deltas_arm3_minus_arm1']['first_pass_executable_rate']:+.2%} | "
            f"p={rep['mcnemar_exact_pvalue']:.6f} -> {args.output_dir}"
        )
        return 0

    if args.run_inference:
        if not (args.holdout_b and args.output_preds):
            raise SystemExit("Error: --holdout-b and --output-preds are required for --run-inference.")
        run_v1_1_local_inference(
            holdout_b_path=args.holdout_b,
            base_model_id=args.base_model,
            output_preds_path=args.output_preds,
            adapter_path=args.adapter_path,
            batch_size=args.batch_size,
            max_samples=args.max_samples,
            max_new_tokens=args.max_new_tokens,
            repetition_penalty=args.repetition_penalty,
        )
        return 0

    if not (args.holdout_b and args.arm1_preds and args.arm3_preds and args.output_dir):
        raise SystemExit(
            "Error: provide --mock-benchmark, --run-inference, or "
            "(--holdout-b, --arm1-preds, --arm3-preds, --output-dir)."
        )

    rep = evaluate_role_b_v1_1_stop_loss(
        holdout_b_path=args.holdout_b,
        arm1_preds_path=args.arm1_preds,
        arm3_preds_path=args.arm3_preds,
        output_dir=args.output_dir,
        n_bootstrap=args.n_bootstrap,
        seed=args.seed,
    )
    print(
        f"[ROLE_B_V1_1_EVAL] VERDICT={rep['verdict']} | "
        f"arm3_first_pass={rep['arm3_finetuned_lora']['first_pass_executable_rate']:.2%} | "
        f"zero_violation={rep['arm3_finetuned_lora']['zero_violation_rate']:.2%} | "
        f"p={rep['mcnemar_exact_pvalue']:.6f} -> {args.output_dir}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
