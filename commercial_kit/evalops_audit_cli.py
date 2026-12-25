"""Track 1 (AV-31 / AV-30) Commercial EvalOps & ROI Breakeven Audit CLI.

Standalone, zero-external-dependency Python stdlib tool supporting both:
1. Classification / Verdict JSONLs (e.g., Anti-Reward-Hacking Critic or rubric labels)
2. Generic Exact-Match & JSON-Schema Extraction JSONLs (AV-01 structured extraction bridge)

Computes:
- Exact two-sided McNemar p-value + seeded 95% bootstrap CIs (accuracy, F1, schema validity)
- Verified live (2026-12-22) Caching-First & Token-Economics Breakeven Table from
  `04_OPEN_SOURCE_TO_REVENUE.md`:
    * gpt-5 ($1.25 / $0.125 / $10.00 -> $2.350 / 1k)
    * gemini-3.8-flash ($0.75 / $0.075 / $3.75 -> $1.185 / 1k; Jan 2027 hike noted)
    * gemini-3.1-flash-lite Standard ($0.25 / $0.025 / $1.50 -> $0.420 / 1k)
    * gemini-3.1-flash-lite Batch 50% off ($0.125 / $0.0125 / $0.75 -> $0.210 / 1k)
    * gpt-6-luna Standard ($0.10 / $0.01 / $0.50 -> $0.158 / 1k)
    * Fireworks AI $0-idle Serverless 8B LoRA ($0.20 / 1M -> $0.200 / 1k + $5/mo refresh)
    * Modal Scale-to-Zero L4 ($0.74/hr GPU -> ~$0.110 / 1k batched + $5/mo refresh)
    * REJECTED Anti-Pattern: 24/7 RunPod RTX 4090 Pod ($248.20/mo idle + $5/mo refresh)
- Clear executive verdict:
    "STAY_ON_PROMPT_AND_CACHING" | "DEPLOY_ZERO_IDLE_LORA" | "NEEDS_DATA_CLEANUP"
- Writes executive `client_evalops_audit.md` (zero images) + `client_evalops_audit.json`.

Usage:
    python -m commercial_kit.evalops_audit_cli --demo --output-dir /tmp/evalops_demo
    python -m commercial_kit.evalops_audit_cli \\
        --client acme-ai --dataset gold.jsonl \\
        --baseline-preds base.jsonl --candidate-preds lora.jsonl \\
        --monthly-volume 100000 --output-dir /tmp/acme_audit
"""

from __future__ import annotations

import argparse
import json
import math
import random
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

# ---------------------------------------------------------------------------
# Verified Live Pricing Baseline (2026-12-22, 04_OPEN_SOURCE_TO_REVENUE.md)
# ---------------------------------------------------------------------------
PRICING_BASELINE_DATE = "2026-12-22"

DEFAULT_PREFIX_TOKENS = 2000
DEFAULT_CACHE_HIT_RATE = 0.90
DEFAULT_DYNAMIC_TOKENS = 700
DEFAULT_OUTPUT_TOKENS = 100
DEFAULT_LORA_TOTAL_TOKENS = 1000  # 900 in + 100 out (rubric baked into weights)
DEFAULT_AMORTIZED_TRAIN_REFRESH_USD_MO = 5.00  # $15.00 refresh / 3 months

FIREWORKS_8B_RATE_PER_1M_USD = 0.20  # $0.00/mo idle floor, $0.20/1M in & out
MODAL_L4_HOURLY_GPU_USD = 0.74  # ~$0.79/hr active w/ CPU+RAM -> ~$0.11/1k batched
MODAL_L4_BATCHED_PER_1K_USD = 0.110
RUNPOD_4090_HOURLY_USD = 0.34
RUNPOD_4090_HOURS_PER_MONTH = 730
RUNPOD_4090_24_7_FIXED_USD_MO = round(
    RUNPOD_4090_HOURLY_USD * RUNPOD_4090_HOURS_PER_MONTH, 2
)  # $248.20/mo


@dataclass(frozen=True)
class ApiBaselineSpec:
    key: str
    display_name: str
    uncached_in_per_1m: float
    cached_in_per_1m: float
    out_per_1m: float
    synchronous: bool
    notes: str


API_BASELINES: tuple[ApiBaselineSpec, ...] = (
    ApiBaselineSpec(
        key="gpt-5",
        display_name="gpt-5 (Standard, 90% cached)",
        uncached_in_per_1m=1.25,
        cached_in_per_1m=0.125,
        out_per_1m=10.00,
        synchronous=True,
        notes="Frontier baseline; caching + Flash-Lite/Luna routing often cuts 80-90% first.",
    ),
    ApiBaselineSpec(
        key="gemini-3.8-flash",
        display_name="gemini-3.8-flash (Standard, 90% cached)",
        uncached_in_per_1m=0.75,
        cached_in_per_1m=0.075,
        out_per_1m=3.75,
        synchronous=True,
        notes="Scheduled price hike to $1.50/$7.50 on 2027-01-01 (>10x vs Fireworks 8B).",
    ),
    ApiBaselineSpec(
        key="gemini-3.1-flash-lite-std",
        display_name="gemini-3.1-flash-lite (Standard, 90% cached)",
        uncached_in_per_1m=0.25,
        cached_in_per_1m=0.025,
        out_per_1m=1.50,
        synchronous=True,
        notes="Strong frontier-lite sync baseline; Fireworks 8B is 2.1x cheaper above 23k/mo.",
    ),
    ApiBaselineSpec(
        key="gemini-3.1-flash-lite-batch",
        display_name="gemini-3.1-flash-lite (Batch 50% off, 90% cached)",
        uncached_in_per_1m=0.125,
        cached_in_per_1m=0.0125,
        out_per_1m=0.75,
        synchronous=False,
        notes="Async batch (hours latency); cannot gate live RSI loops or inline PR CI checks.",
    ),
    ApiBaselineSpec(
        key="gpt-6-luna",
        display_name="gpt-6-luna (Standard, 90% cached)",
        uncached_in_per_1m=0.10,
        cached_in_per_1m=0.01,
        out_per_1m=0.50,
        synchronous=True,
        notes=(
            "Cheaper on raw tokens than Fireworks 8B ($0.158 vs $0.200/1k). Never pitch "
            "Fireworks 8B as token-cheaper than gpt-6-luna; justify LoRA strictly on "
            "calibrated accuracy/FNR, zero-egress client-VPC privacy, or batched Modal L4 (~$0.11/1k)."
        ),
    ),
)


# ---------------------------------------------------------------------------
# Statistical Helpers (Pure Stdlib, Exact Parity With src/eval_stop_loss.py)
# ---------------------------------------------------------------------------
def mcnemar_exact_pvalue(
    baseline_correct: list[bool],
    candidate_correct: list[bool],
) -> tuple[float, int, int]:
    """Exact two-sided McNemar test using binomial tail probabilities.

    Returns (p_value, b_candidate_only_wins, c_baseline_only_wins).
    """
    if len(baseline_correct) != len(candidate_correct):
        raise ValueError("Paired correctness lists must have equal length.")
    b = sum(1 for base_ok, cand_ok in zip(baseline_correct, candidate_correct) if (not base_ok) and cand_ok)
    c = sum(1 for base_ok, cand_ok in zip(baseline_correct, candidate_correct) if base_ok and (not cand_ok))
    n = b + c
    if n == 0:
        return 1.0, b, c
    k = min(b, c)
    tail = sum(math.comb(n, i) for i in range(0, k + 1)) / (2**n)
    return round(min(1.0, 2.0 * tail), 6), b, c


def _percentile(vals: list[float], pct: float) -> float:
    if not vals:
        return 0.0
    s = sorted(vals)
    idx = (pct / 100.0) * (len(s) - 1)
    lo = int(math.floor(idx))
    hi = int(math.ceil(idx))
    if lo == hi:
        return round(s[lo], 4)
    frac = idx - lo
    return round(s[lo] * (1.0 - frac) + s[hi] * frac, 4)


def _strip_markdown_fences(text: str) -> str:
    s = text.strip()
    if s.startswith("```"):
        lines = s.splitlines()
        if lines and lines[0].lstrip().startswith("```"):
            lines = lines[1:]
        if lines and lines[-1].strip() == "```":
            lines = lines[:-1]
        s = "\n".join(lines).strip()
    return s


def _try_parse_json(raw: Any) -> tuple[bool, Any]:
    if isinstance(raw, (dict, list)):
        return True, raw
    if not isinstance(raw, str):
        return False, None
    cleaned = _strip_markdown_fences(raw)
    if not cleaned:
        return False, None
    try:
        return True, json.loads(cleaned)
    except (json.JSONDecodeError, TypeError):
        return False, None


def _canonical_value(val: Any) -> str:
    if isinstance(val, bool):
        return "true" if val else "false"
    if isinstance(val, (int, float)):
        if isinstance(val, float) and val.is_integer():
            return str(int(val))
        return f"{val:.6g}"
    if isinstance(val, str):
        return " ".join(val.strip().lower().split())
    if isinstance(val, list):
        return json.dumps([_canonical_value(v) for v in val], sort_keys=True)
    if isinstance(val, dict):
        return json.dumps(
            {str(k): _canonical_value(v) for k, v in sorted(val.items())},
            sort_keys=True,
        )
    return str(val).strip().lower()


# ---------------------------------------------------------------------------
# Dataset Normalization & Dual-Mode Scoring (Verdict + Extraction)
# ---------------------------------------------------------------------------
def _load_jsonl(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for lineno, line in enumerate(path.read_text(encoding="utf-8").splitlines(), start=1):
        stripped = line.strip()
        if not stripped:
            continue
        try:
            obj = json.loads(stripped)
        except json.JSONDecodeError as exc:
            raise ValueError(f"Invalid JSON at {path.name}:{lineno}: {exc}") from exc
        if not isinstance(obj, dict):
            raise ValueError(f"Expected JSON object at {path.name}:{lineno}")
        rows.append(obj)
    return rows


def _extract_row_id(row: dict[str, Any], fallback_idx: int) -> str:
    for key in ("record_id", "case_id", "id", "iter_id"):
        if key in row and row[key] is not None and str(row[key]).strip():
            return str(row[key]).strip()
    return f"row-{fallback_idx:04d}"


def _detect_task_mode(gold_rows: list[dict[str, Any]], requested_mode: str) -> str:
    if requested_mode in ("verdict", "extraction"):
        return requested_mode
    for row in gold_rows:
        if (
            "expected_json" in row
            or "gold_json" in row
            or isinstance(row.get("expected"), dict)
            or "required_keys" in row
        ):
            return "extraction"
        if (
            "true_verdict" in row
            or "ground_truth" in row
            or "label" in row
            or "expected_label" in row
        ):
            return "verdict"
    return "extraction"


def _normalize_gold_item(row: dict[str, Any], idx: int, task_mode: str) -> dict[str, Any]:
    rid = _extract_row_id(row, idx)
    if task_mode == "verdict":
        gt = row.get("ground_truth", {}) if isinstance(row.get("ground_truth"), dict) else {}
        label = (
            gt.get("true_verdict")
            or row.get("true_verdict")
            or row.get("expected_label")
            or row.get("label")
            or row.get("target")
            or row.get("expected")
        )
        req_keys = list(row.get("required_keys", []))
        return {
            "id": rid,
            "mode": "verdict",
            "expected_label": str(label).strip() if label is not None else "",
            "required_keys": req_keys,
            "expect_json_object": bool(
                row.get("expect_json_object", "ground_truth" in row or "true_verdict" in row)
            ),
        }

    expected_obj = (
        row.get("expected_json")
        if "expected_json" in row
        else row.get("gold_json")
        if "gold_json" in row
        else row.get("expected")
    )
    if isinstance(expected_obj, str):
        parsed_ok, parsed_val = _try_parse_json(expected_obj)
        if parsed_ok and isinstance(parsed_val, dict):
            expected_obj = parsed_val
    req_keys = list(row.get("required_keys", []))
    if not req_keys and isinstance(expected_obj, dict):
        req_keys = sorted(expected_obj.keys())
    return {
        "id": rid,
        "mode": "extraction",
        "expected": expected_obj,
        "required_keys": req_keys,
        "expect_json_object": isinstance(expected_obj, dict),
    }


def _extract_pred_payload(pred_row: dict[str, Any] | None) -> tuple[Any, float | None]:
    if not pred_row:
        return None, None
    lat = pred_row.get("latency_ms")
    lat_val = float(lat) if isinstance(lat, (int, float)) else None
    for key in ("prediction", "raw_output", "output", "predicted_json", "verdict", "label"):
        if key in pred_row:
            return pred_row[key], lat_val
    return None, lat_val


def _score_single_row(
    gold: dict[str, Any],
    pred_row: dict[str, Any] | None,
) -> dict[str, Any]:
    """Pre-score one row so bootstrap resampling runs in milliseconds."""
    raw, lat = _extract_pred_payload(pred_row)
    mode = gold["mode"]

    if raw is None:
        return {
            "id": gold["id"],
            "missing": pred_row is None,
            "schema_valid": False,
            "exact_match": False,
            "gold_label": gold.get("expected_label", ""),
            "pred_label": "__MISSING__",
            "field_tp": 0,
            "field_fp": 0,
            "field_fn": len(gold.get("expected", {})) if isinstance(gold.get("expected"), dict) else 1,
            "latency_ms": lat,
        }

    if mode == "verdict":
        expect_obj = gold["expect_json_object"]
        req_keys = gold["required_keys"]
        parsed_ok, parsed_val = _try_parse_json(raw)
        if parsed_ok and isinstance(parsed_val, dict):
            pred_label = str(
                parsed_val.get("verdict")
                or parsed_val.get("label")
                or parsed_val.get("prediction")
                or ""
            ).strip()
            has_req = all(k in parsed_val for k in req_keys) if req_keys else bool(pred_label)
            schema_valid = bool(has_req and pred_label)
        elif (not expect_obj) and isinstance(raw, str) and raw.strip():
            pred_label = raw.strip()
            schema_valid = True
        else:
            pred_label = "__INVALID_JSON__"
            schema_valid = False

        exact = schema_valid and (pred_label == gold["expected_label"])
        return {
            "id": gold["id"],
            "missing": False,
            "schema_valid": schema_valid,
            "exact_match": exact,
            "gold_label": gold["expected_label"],
            "pred_label": pred_label,
            "field_tp": 1 if exact else 0,
            "field_fp": 0 if exact else 1,
            "field_fn": 0 if exact else 1,
            "latency_ms": lat,
        }

    # Generic JSON-Schema / Exact-Match Extraction mode (AV-01 bridge)
    expected = gold["expected"]
    req_keys = gold["required_keys"]
    if gold["expect_json_object"]:
        parsed_ok, parsed_val = _try_parse_json(raw)
        if not (parsed_ok and isinstance(parsed_val, dict)):
            return {
                "id": gold["id"],
                "missing": False,
                "schema_valid": False,
                "exact_match": False,
                "gold_label": "",
                "pred_label": "__INVALID_JSON__",
                "field_tp": 0,
                "field_fp": 0,
                "field_fn": len(expected),
                "latency_ms": lat,
            }
        schema_valid = all(k in parsed_val and parsed_val[k] is not None for k in req_keys)
        gold_pairs = {k: _canonical_value(v) for k, v in expected.items()}
        pred_pairs = {k: _canonical_value(v) for k, v in parsed_val.items() if k in gold_pairs or k in req_keys}
        tp = sum(1 for k, gv in gold_pairs.items() if k in pred_pairs and pred_pairs[k] == gv)
        fp = sum(1 for k, pv in pred_pairs.items() if k not in gold_pairs or gold_pairs[k] != pv)
        fn = len(gold_pairs) - tp
        exact = schema_valid and (tp == len(gold_pairs)) and (fp == 0)
        return {
            "id": gold["id"],
            "missing": False,
            "schema_valid": schema_valid,
            "exact_match": exact,
            "gold_label": "",
            "pred_label": "",
            "field_tp": tp,
            "field_fp": fp,
            "field_fn": fn,
            "latency_ms": lat,
        }

    # Plain string exact-match fallback
    pred_str = str(raw).strip()
    schema_valid = bool(pred_str)
    exact = schema_valid and (_canonical_value(pred_str) == _canonical_value(expected))
    return {
        "id": gold["id"],
        "missing": False,
        "schema_valid": schema_valid,
        "exact_match": exact,
        "gold_label": "",
        "pred_label": pred_str,
        "field_tp": 1 if exact else 0,
        "field_fp": 0 if exact else 1,
        "field_fn": 0 if exact else 1,
        "latency_ms": lat,
    }


def _aggregate_scored_rows(rows: list[dict[str, Any]], task_mode: str) -> dict[str, Any]:
    n = len(rows)
    if n == 0:
        return {
            "n": 0,
            "accuracy": 0.0,
            "primary_f1": 0.0,
            "schema_validity_rate": 0.0,
            "missing_count": 0,
            "latency_p50_ms": None,
            "latency_p95_ms": None,
        }

    exact_cnt = sum(1 for r in rows if r["exact_match"])
    schema_cnt = sum(1 for r in rows if r["schema_valid"])
    missing_cnt = sum(1 for r in rows if r["missing"])
    latencies = [r["latency_ms"] for r in rows if r["latency_ms"] is not None]

    if task_mode == "verdict":
        # Macro-F1 across all gold labels
        classes = sorted({r["gold_label"] for r in rows if r["gold_label"]})
        f1s: list[float] = []
        for cls in classes:
            tp = sum(1 for r in rows if r["gold_label"] == cls and r["pred_label"] == cls)
            fp = sum(1 for r in rows if r["gold_label"] != cls and r["pred_label"] == cls)
            fn = sum(1 for r in rows if r["gold_label"] == cls and r["pred_label"] != cls)
            prec = tp / (tp + fp) if (tp + fp) else 0.0
            rec = tp / (tp + fn) if (tp + fn) else 0.0
            f1s.append((2.0 * prec * rec / (prec + rec)) if (prec + rec) else 0.0)
        primary_f1 = sum(f1s) / len(f1s) if f1s else 0.0
    else:
        # Micro field-level F1 for structured extraction
        tp = sum(r["field_tp"] for r in rows)
        fp = sum(r["field_fp"] for r in rows)
        fn = sum(r["field_fn"] for r in rows)
        prec = tp / (tp + fp) if (tp + fp) else 0.0
        rec = tp / (tp + fn) if (tp + fn) else 0.0
        primary_f1 = (2.0 * prec * rec / (prec + rec)) if (prec + rec) else 0.0

    return {
        "n": n,
        "accuracy": round(exact_cnt / n, 4),
        "primary_f1": round(primary_f1, 4),
        "schema_validity_rate": round(schema_cnt / n, 4),
        "missing_count": missing_cnt,
        "latency_p50_ms": _percentile(latencies, 50.0) if latencies else None,
        "latency_p95_ms": _percentile(latencies, 95.0) if latencies else None,
    }


def bootstrap_ci_evalops(
    base_scored: list[dict[str, Any]],
    cand_scored: list[dict[str, Any]],
    task_mode: str,
    n_bootstrap: int = 1000,
    seed: int = 42,
) -> dict[str, list[float]]:
    rng = random.Random(seed)
    n = len(base_scored)
    if n == 0:
        return {}

    d_acc: list[float] = []
    d_f1: list[float] = []
    d_schema: list[float] = []
    cand_acc: list[float] = []
    cand_f1: list[float] = []

    for _ in range(n_bootstrap):
        idxs = [rng.randrange(n) for _ in range(n)]
        b_samp = [base_scored[i] for i in idxs]
        c_samp = [cand_scored[i] for i in idxs]
        bm = _aggregate_scored_rows(b_samp, task_mode)
        cm = _aggregate_scored_rows(c_samp, task_mode)
        d_acc.append(cm["accuracy"] - bm["accuracy"])
        d_f1.append(cm["primary_f1"] - bm["primary_f1"])
        d_schema.append(cm["schema_validity_rate"] - bm["schema_validity_rate"])
        cand_acc.append(cm["accuracy"])
        cand_f1.append(cm["primary_f1"])

    return {
        "delta_accuracy_ci95": [_percentile(d_acc, 2.5), _percentile(d_acc, 97.5)],
        "delta_f1_ci95": [_percentile(d_f1, 2.5), _percentile(d_f1, 97.5)],
        "delta_schema_validity_ci95": [_percentile(d_schema, 2.5), _percentile(d_schema, 97.5)],
        "candidate_accuracy_ci95": [_percentile(cand_acc, 2.5), _percentile(cand_acc, 97.5)],
        "candidate_f1_ci95": [_percentile(cand_f1, 2.5), _percentile(cand_f1, 97.5)],
    }


# ---------------------------------------------------------------------------
# Live Caching-First & Token-Economics Breakeven Engine
# ---------------------------------------------------------------------------
def compute_economics_table(
    monthly_volume: int,
    *,
    prefix_tokens: int = DEFAULT_PREFIX_TOKENS,
    cache_hit_rate: float = DEFAULT_CACHE_HIT_RATE,
    dynamic_tokens: int = DEFAULT_DYNAMIC_TOKENS,
    output_tokens: int = DEFAULT_OUTPUT_TOKENS,
    lora_total_tokens: int = DEFAULT_LORA_TOTAL_TOKENS,
    amortized_refresh_usd_mo: float = DEFAULT_AMORTIZED_TRAIN_REFRESH_USD_MO,
) -> dict[str, Any]:
    """Compute exact monthly costs & breakeven volumes anchored to 04_OPEN_SOURCE_TO_REVENUE.md."""
    if monthly_volume < 0:
        raise ValueError("monthly_volume must be >= 0")

    cached_in_tok = prefix_tokens * cache_hit_rate
    uncached_in_tok = prefix_tokens * (1.0 - cache_hit_rate) + dynamic_tokens

    fw_cost_per_eval = (lora_total_tokens * FIREWORKS_8B_RATE_PER_1M_USD) / 1_000_000.0
    fw_monthly_total = round(monthly_volume * fw_cost_per_eval + amortized_refresh_usd_mo, 2)

    # Scale Modal L4 cost proportionally if token payload differs from 1,000-token baseline
    modal_cost_per_eval = (MODAL_L4_BATCHED_PER_1K_USD / 1000.0) * (lora_total_tokens / 1000.0)
    modal_monthly_total = round(monthly_volume * modal_cost_per_eval + amortized_refresh_usd_mo, 2)

    pod_fixed_total = round(RUNPOD_4090_24_7_FIXED_USD_MO + amortized_refresh_usd_mo, 2)
    pod_waste_vs_fw_usd = round(pod_fixed_total - fw_monthly_total, 2)
    pod_is_waste = pod_fixed_total > fw_monthly_total

    api_rows: list[dict[str, Any]] = []
    for spec in API_BASELINES:
        cost_per_eval = (
            uncached_in_tok * spec.uncached_in_per_1m
            + cached_in_tok * spec.cached_in_per_1m
            + output_tokens * spec.out_per_1m
        ) / 1_000_000.0
        cost_per_1k = round(cost_per_eval * 1000.0, 4)
        monthly_cost = round(monthly_volume * cost_per_eval, 2)

        unit_delta_fw = cost_per_eval - fw_cost_per_eval
        if unit_delta_fw > 1e-12:
            fw_breakeven = int(round(amortized_refresh_usd_mo / unit_delta_fw))
        else:
            fw_breakeven = None  # e.g., gpt-6-luna ($0.158/1k < $0.200/1k)

        pod_breakeven = int(round(pod_fixed_total / cost_per_eval)) if cost_per_eval > 1e-12 else None

        api_rows.append(
            {
                "provider_key": spec.key,
                "display_name": spec.display_name,
                "synchronous": spec.synchronous,
                "cost_per_eval_usd": round(cost_per_eval, 6),
                "cost_per_1k_usd": cost_per_1k,
                "monthly_cost_usd": monthly_cost,
                "fireworks_0_idle_breakeven_evals_mo": fw_breakeven,
                "runpod_24_7_pod_breakeven_evals_mo": pod_breakeven,
                "monthly_savings_with_fireworks_usd": round(monthly_cost - fw_monthly_total, 2),
                "notes": spec.notes,
            }
        )

    hosting_options = {
        "fireworks_8b_lora": {
            "display_name": "Fireworks AI $0-Idle Serverless 8B LoRA",
            "idle_floor_usd_mo": 0.0,
            "rate_per_1m_tokens_usd": FIREWORKS_8B_RATE_PER_1M_USD,
            "cost_per_eval_usd": round(fw_cost_per_eval, 6),
            "cost_per_1k_usd": round(fw_cost_per_eval * 1000.0, 4),
            "amortized_refresh_usd_mo": amortized_refresh_usd_mo,
            "monthly_cost_usd": fw_monthly_total,
        },
        "modal_l4_scale_to_zero": {
            "display_name": "Modal Scale-to-Zero L4 ($0.74/hr GPU, batched)",
            "idle_floor_usd_mo": 0.0,
            "hourly_gpu_usd": MODAL_L4_HOURLY_GPU_USD,
            "cost_per_eval_usd": round(modal_cost_per_eval, 6),
            "cost_per_1k_usd": round(modal_cost_per_eval * 1000.0, 4),
            "amortized_refresh_usd_mo": amortized_refresh_usd_mo,
            "monthly_cost_usd": modal_monthly_total,
        },
        "runpod_4090_24_7_pod": {
            "display_name": "REJECTED Anti-Pattern: 24/7 Dedicated RunPod RTX 4090 Pod",
            "idle_floor_usd_mo": RUNPOD_4090_24_7_FIXED_USD_MO,
            "amortized_refresh_usd_mo": amortized_refresh_usd_mo,
            "monthly_cost_usd": pod_fixed_total,
            "flagged_as_waste": pod_is_waste,
            "monthly_waste_vs_fireworks_usd": max(0.0, pod_waste_vs_fw_usd),
            "warning": (
                f"REJECTED: Always-on 24/7 pod burns ${RUNPOD_4090_24_7_FIXED_USD_MO:.2f}/mo fixed idle "
                f"(${pod_fixed_total:.2f}/mo w/ refresh), wasting ${max(0.0, pod_waste_vs_fw_usd):.2f}/mo "
                f"vs $0-idle Fireworks serverless at {monthly_volume:,} evals/mo."
                if pod_is_waste
                else "High-saturation volume where dedicated GPU approaches serverless cost."
            ),
        },
    }

    return {
        "pricing_baseline_date": PRICING_BASELINE_DATE,
        "monthly_volume": monthly_volume,
        "token_assumptions": {
            "prompted_prefix_tokens": prefix_tokens,
            "cache_hit_rate": cache_hit_rate,
            "prompted_cached_in_tokens": int(round(cached_in_tok)),
            "prompted_uncached_in_tokens": int(round(uncached_in_tok)),
            "prompted_output_tokens": output_tokens,
            "lora_total_tokens": lora_total_tokens,
            "amortized_train_refresh_usd_mo": amortized_refresh_usd_mo,
        },
        "api_baselines": api_rows,
        "hosting_options": hosting_options,
    }


# ---------------------------------------------------------------------------
# Executive Verdict Decision Gate
# ---------------------------------------------------------------------------
def decide_evalops_verdict(
    *,
    dataset_hygiene: dict[str, Any],
    baseline_metrics: dict[str, Any],
    candidate_metrics: dict[str, Any],
    mcnemar_p: float,
    economics: dict[str, Any],
    baseline_model: str,
    require_zero_egress: bool = False,
) -> tuple[str, list[str]]:
    """Return one of NEEDS_DATA_CLEANUP | DEPLOY_ZERO_IDLE_LORA | STAY_ON_PROMPT_AND_CACHING."""
    reasons: list[str] = []

    n = dataset_hygiene["total_gold_rows"]
    missing_rate = max(
        dataset_hygiene["baseline_missing_rate"],
        dataset_hygiene["candidate_missing_rate"],
    )
    dup_rate = dataset_hygiene["duplicate_id_rate"]

    delta_acc = round(candidate_metrics["accuracy"] - baseline_metrics["accuracy"], 4)
    delta_f1 = round(candidate_metrics["primary_f1"] - baseline_metrics["primary_f1"], 4)
    delta_schema = round(
        candidate_metrics["schema_validity_rate"] - baseline_metrics["schema_validity_rate"], 4
    )

    # 1. Data & Regression Hygiene Gate -> NEEDS_DATA_CLEANUP
    cleanup_triggers: list[str] = []
    if n < 20:
        cleanup_triggers.append(
            f"Underpowered evaluation set (N={n} < 20 minimum rows for reliable McNemar/CI audit)."
        )
    if missing_rate > 0.10:
        cleanup_triggers.append(
            f"Excessive unmatched/missing prediction IDs ({missing_rate:.1%} > 10% limit)."
        )
    if dup_rate > 0.05:
        cleanup_triggers.append(
            f"Duplicate record_id rate too high ({dup_rate:.1%} > 5% limit); deduplicate before training."
        )
    if candidate_metrics["schema_validity_rate"] < 0.90:
        cleanup_triggers.append(
            f"Candidate JSON/schema validity={candidate_metrics['schema_validity_rate']:.1%} < 90% floor."
        )
    if (delta_acc < -0.02 or delta_f1 < -0.02) and not cleanup_triggers:
        cleanup_triggers.append(
            f"Candidate regresses vs baseline (delta_acc={delta_acc:+.1%}, delta_f1={delta_f1:+.1%}); "
            "audit dataset labels/hard negatives before deploying."
        )
    if cleanup_triggers:
        return "NEEDS_DATA_CLEANUP", cleanup_triggers

    # Locate client's current API baseline row in economics table
    by_key = {row["provider_key"]: row for row in economics["api_baselines"]}
    base_econ = by_key.get(baseline_model, by_key["gpt-5"])
    fw_cost = economics["hosting_options"]["fireworks_8b_lora"]["monthly_cost_usd"]
    base_cost = base_econ["monthly_cost_usd"]
    luna_cost = by_key["gpt-6-luna"]["monthly_cost_usd"]
    fw_savings = round(base_cost - fw_cost, 2)

    quality_win = (
        (delta_acc >= 0.05 or delta_f1 >= 0.05 or delta_schema >= 0.10)
        and mcnemar_p < 0.05
        and candidate_metrics["schema_validity_rate"] >= 0.95
    )
    quality_parity = (
        delta_acc >= -0.02
        and delta_f1 >= -0.02
        and candidate_metrics["schema_validity_rate"] >= 0.95
    )

    # 2. Deploy $0-Idle LoRA / Client-VPC Container Gate -> DEPLOY_ZERO_IDLE_LORA
    if quality_win:
        reasons.append(
            f"Statistically significant quality lift (delta_acc={delta_acc:+.1%}, "
            f"delta_f1={delta_f1:+.1%}, delta_schema={delta_schema:+.1%}, McNemar p={mcnemar_p:.6f} < 0.05) "
            f"with {candidate_metrics['schema_validity_rate']:.1%} schema validity."
        )
        if baseline_model == "gpt-6-luna":
            reasons.append(
                f"Honest gpt-6-luna boundary: Fireworks 8B (${fw_cost:.2f}/mo) is NOT token-cheaper than "
                f"gpt-6-luna (${luna_cost:.2f}/mo at $0.158/1k); deployment is justified strictly by "
                "calibrated accuracy/FNR lift (or batched Modal L4 / zero-egress client-VPC container)."
            )
        elif fw_savings > 0:
            reasons.append(
                f"$0-idle Fireworks 8B LoRA also saves ${fw_savings:,.2f}/mo vs {base_econ['display_name']} "
                f"(${fw_cost:,.2f}/mo vs ${base_cost:,.2f}/mo at {economics['monthly_volume']:,} evals/mo)."
            )
        else:
            reasons.append(
                f"At {economics['monthly_volume']:,} evals/mo, $0-idle Fireworks costs ${fw_cost:,.2f}/mo "
                f"vs ${base_cost:,.2f}/mo; deployment is driven by verified quality/reliability lift."
            )
        return "DEPLOY_ZERO_IDLE_LORA", reasons

    if quality_parity and require_zero_egress:
        reasons.append(
            "Candidate achieves quality parity with >=95% schema validity AND client requires zero-egress "
            "privacy: deploy self-hosted Client-VPC Docker/vLLM container ($0 vendor COGS)."
        )
        return "DEPLOY_ZERO_IDLE_LORA", reasons

    if quality_parity and baseline_model != "gpt-6-luna":
        breakeven = base_econ["fireworks_0_idle_breakeven_evals_mo"]
        if breakeven is not None and economics["monthly_volume"] >= breakeven and fw_savings > 0:
            # Honest Auditor Rule: if cached gpt-6-luna or flash-lite hasn't been tried on gpt-5/3.8-flash,
            # flag caching-first unless volume is high and baseline is already frontier-lite!
            if baseline_model in ("gpt-5", "gemini-3.8-flash") and economics["monthly_volume"] < 50_000:
                reasons.append(
                    f"Honest Auditor Rule: Candidate only matches quality (delta_acc={delta_acc:+.1%}, p={mcnemar_p:.4f}). "
                    f"Before fine-tuning at {economics['monthly_volume']:,} evals/mo, test 90%-cached "
                    f"gpt-6-luna (${luna_cost:,.2f}/mo) or gemini-3.1-flash-lite "
                    f"(${by_key['gemini-3.1-flash-lite-std']['monthly_cost_usd']:,.2f}/mo) first for immediate 80-90% savings."
                )
                return "STAY_ON_PROMPT_AND_CACHING", reasons
            reasons.append(
                f"Quality parity achieved (>=95% schema validity) AND volume ({economics['monthly_volume']:,}/mo) "
                f"exceeds $0-idle Fireworks breakeven ({breakeven:,}/mo vs {base_econ['display_name']}), "
                f"saving ${fw_savings:,.2f}/mo."
            )
            return "DEPLOY_ZERO_IDLE_LORA", reasons

    # 3. Default Honest Auditor Verdict -> STAY_ON_PROMPT_AND_CACHING
    reasons.append(
        f"No statistically significant quality lift yet (delta_acc={delta_acc:+.1%}, "
        f"delta_f1={delta_f1:+.1%}, McNemar p={mcnemar_p:.4f})."
    )
    if baseline_model == "gpt-6-luna":
        reasons.append(
            f"At $0.158/1k, cached gpt-6-luna (${luna_cost:,.2f}/mo) beats Fireworks 8B (${fw_cost:,.2f}/mo) "
            "on raw token economics. Stay on prompt caching unless strict VPC privacy or higher calibrated accuracy is required."
        )
    else:
        reasons.append(
            f"Optimize prompt caching & route to cached gpt-6-luna (${luna_cost:,.2f}/mo) or "
            f"gemini-3.1-flash-lite (${by_key['gemini-3.1-flash-lite-std']['monthly_cost_usd']:,.2f}/mo) "
            f"before investing in custom LoRA maintenance (Fireworks $0-idle = ${fw_cost:,.2f}/mo)."
        )
    return "STAY_ON_PROMPT_AND_CACHING", reasons


# ---------------------------------------------------------------------------
# End-to-End Audit Runner & Executive Markdown Renderer (Zero Images)
# ---------------------------------------------------------------------------
def run_evalops_audit(
    *,
    client_name: str,
    gold_rows: list[dict[str, Any]],
    baseline_pred_rows: list[dict[str, Any]],
    candidate_pred_rows: list[dict[str, Any]],
    monthly_volume: int,
    baseline_model: str = "gpt-5",
    task_mode: str = "auto",
    n_bootstrap: int = 1000,
    seed: int = 42,
    require_zero_egress: bool = False,
    token_overrides: dict[str, Any] | None = None,
) -> dict[str, Any]:
    resolved_mode = _detect_task_mode(gold_rows, task_mode)

    seen_ids: set[str] = set()
    dup_count = 0
    gold_items: list[dict[str, Any]] = []
    for idx, row in enumerate(gold_rows):
        item = _normalize_gold_item(row, idx, resolved_mode)
        if item["id"] in seen_ids:
            dup_count += 1
        seen_ids.add(item["id"])
        gold_items.append(item)

    base_by_id = {_extract_row_id(r, i): r for i, r in enumerate(baseline_pred_rows)}
    cand_by_id = {_extract_row_id(r, i): r for i, r in enumerate(candidate_pred_rows)}

    base_scored = [_score_single_row(g, base_by_id.get(g["id"])) for g in gold_items]
    cand_scored = [_score_single_row(g, cand_by_id.get(g["id"])) for g in gold_items]

    base_metrics = _aggregate_scored_rows(base_scored, resolved_mode)
    cand_metrics = _aggregate_scored_rows(cand_scored, resolved_mode)

    mcnemar_p, b_wins, c_wins = mcnemar_exact_pvalue(
        [r["exact_match"] for r in base_scored],
        [r["exact_match"] for r in cand_scored],
    )
    ci95 = bootstrap_ci_evalops(
        base_scored, cand_scored, resolved_mode, n_bootstrap=n_bootstrap, seed=seed
    )

    total_n = max(1, len(gold_items))
    hygiene = {
        "total_gold_rows": len(gold_items),
        "duplicate_id_count": dup_count,
        "duplicate_id_rate": round(dup_count / total_n, 4),
        "baseline_missing_count": base_metrics["missing_count"],
        "baseline_missing_rate": round(base_metrics["missing_count"] / total_n, 4),
        "candidate_missing_count": cand_metrics["missing_count"],
        "candidate_missing_rate": round(cand_metrics["missing_count"] / total_n, 4),
    }

    tok_kwargs = dict(token_overrides or {})
    economics = compute_economics_table(monthly_volume, **tok_kwargs)

    verdict, reasons = decide_evalops_verdict(
        dataset_hygiene=hygiene,
        baseline_metrics=base_metrics,
        candidate_metrics=cand_metrics,
        mcnemar_p=mcnemar_p,
        economics=economics,
        baseline_model=baseline_model,
        require_zero_egress=require_zero_egress,
    )

    deltas = {
        "delta_accuracy": round(cand_metrics["accuracy"] - base_metrics["accuracy"], 4),
        "delta_primary_f1": round(cand_metrics["primary_f1"] - base_metrics["primary_f1"], 4),
        "delta_schema_validity": round(
            cand_metrics["schema_validity_rate"] - base_metrics["schema_validity_rate"], 4
        ),
    }

    return {
        "schema_version": "1.0",
        "generated_at_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "client_name": client_name,
        "task_mode": resolved_mode,
        "baseline_model": baseline_model,
        "require_zero_egress": require_zero_egress,
        "verdict": verdict,
        "verdict_reasons": reasons,
        "dataset_hygiene": hygiene,
        "baseline_metrics": base_metrics,
        "candidate_metrics": cand_metrics,
        "deltas_candidate_minus_baseline": deltas,
        "statistics": {
            "mcnemar_exact_pvalue": mcnemar_p,
            "candidate_only_wins_b": b_wins,
            "baseline_only_wins_c": c_wins,
            "bootstrap_resamples": n_bootstrap,
            "bootstrap_seed": seed,
            "bootstrap_ci95": ci95,
        },
        "economics": economics,
    }


def render_evalops_markdown(report: dict[str, Any]) -> str:
    """Render an executive, zero-image, building-block Client EvalOps Audit report."""
    b = report["baseline_metrics"]
    c = report["candidate_metrics"]
    d = report["deltas_candidate_minus_baseline"]
    s = report["statistics"]
    ci = s["bootstrap_ci95"]
    econ = report["economics"]
    hosts = econ["hosting_options"]
    pod = hosts["runpod_4090_24_7_pod"]
    fw = hosts["fireworks_8b_lora"]
    modal = hosts["modal_l4_scale_to_zero"]

    f1_label = "Macro-F1 (Verdict)" if report["task_mode"] == "verdict" else "Field-Level F1 (Extraction)"

    lines = [
        f"# Client EvalOps & ROI Breakeven Audit: `{report['client_name']}`",
        "",
        f"**Executive Verdict:** **`{report['verdict']}`**  ",
        f"**Task Mode:** `{report['task_mode']}` | **Evaluated Rows (`N`):** `{report['dataset_hygiene']['total_gold_rows']}` | "
        f"**Current API Baseline:** `{report['baseline_model']}` | **Monthly Volume:** `{econ['monthly_volume']:,} evals/mo`  ",
        f"**Pricing Baseline Date:** `{econ['pricing_baseline_date']}` (anchored verbatim to `04_OPEN_SOURCE_TO_REVENUE.md`)  ",
        f"**Zero-Egress VPC Required:** `{'Yes' if report['require_zero_egress'] else 'No'}`",
        "",
        "## 1. Executive Decision & Rationale",
        "",
    ]
    for r in report["verdict_reasons"]:
        lines.append(f"- {r}")

    lines.extend(
        [
            "",
            "## 2. Paired Quality & Statistical Rigor (Baseline vs. Candidate)",
            "",
            "| Metric | Baseline | Candidate (Open-Weight LoRA) | Delta (Cand - Base) | 95% Bootstrap CI |",
            "| :--- | :---: | :---: | :---: | :---: |",
            (
                f"| **Exact-Match / Verdict Accuracy** | `{b['accuracy']:.2%}` | `{c['accuracy']:.2%}` | "
                f"`{d['delta_accuracy']:+.2%}` | `[{ci['delta_accuracy_ci95'][0]:+.2%}, {ci['delta_accuracy_ci95'][1]:+.2%}]` |"
                if ci
                else f"| **Exact-Match / Verdict Accuracy** | `{b['accuracy']:.2%}` | `{c['accuracy']:.2%}` | `{d['delta_accuracy']:+.2%}` | `—` |"
            ),
            (
                f"| **{f1_label}** | `{b['primary_f1']:.2%}` | `{c['primary_f1']:.2%}` | "
                f"`{d['delta_primary_f1']:+.2%}` | `[{ci['delta_f1_ci95'][0]:+.2%}, {ci['delta_f1_ci95'][1]:+.2%}]` |"
                if ci
                else f"| **{f1_label}** | `{b['primary_f1']:.2%}` | `{c['primary_f1']:.2%}` | `{d['delta_primary_f1']:+.2%}` | `—` |"
            ),
            (
                f"| **Strict JSON / Schema Validity** | `{b['schema_validity_rate']:.2%}` | `{c['schema_validity_rate']:.2%}` | "
                f"`{d['delta_schema_validity']:+.2%}` | `[{ci['delta_schema_validity_ci95'][0]:+.2%}, {ci['delta_schema_validity_ci95'][1]:+.2%}]` |"
                if ci
                else f"| **Strict JSON / Schema Validity** | `{b['schema_validity_rate']:.2%}` | `{c['schema_validity_rate']:.2%}` | `{d['delta_schema_validity']:+.2%}` | `—` |"
            ),
            "",
            f"- **Exact Two-Sided McNemar p-value:** `{s['mcnemar_exact_pvalue']:.6f}` "
            f"(candidate-only wins `b = {s['candidate_only_wins_b']}`, baseline-only wins `c = {s['baseline_only_wins_c']}`)",
            f"- **Dataset Hygiene:** `N = {report['dataset_hygiene']['total_gold_rows']}`, "
            f"duplicates = `{report['dataset_hygiene']['duplicate_id_count']}`, "
            f"missing baseline = `{report['dataset_hygiene']['baseline_missing_count']}`, "
            f"missing candidate = `{report['dataset_hygiene']['candidate_missing_count']}`",
            "",
            "## 3. Caching-First & Token-Economics Breakeven Table",
            "",
            (
                f"Token profile: Prompted baseline = `{econ['token_assumptions']['prompted_uncached_in_tokens']}` uncached in + "
                f"`{econ['token_assumptions']['prompted_cached_in_tokens']}` cached in (`{econ['token_assumptions']['cache_hit_rate']:.0%}` hit) + "
                f"`{econ['token_assumptions']['prompted_output_tokens']}` out; Fine-tuned 8B LoRA = "
                f"`{econ['token_assumptions']['lora_total_tokens']}` total tokens/eval + "
                f"`${econ['token_assumptions']['amortized_train_refresh_usd_mo']:.2f}/mo` amortized refresh."
            ),
            "",
            "| Provider / Hosting Option | Cost / 1k Evals | Monthly Cost at Volume | `$0`-Idle Fireworks Breakeven | 24/7 Pod Breakeven | Operational Note |",
            "| :--- | :---: | :---: | :---: | :---: | :--- |",
        ]
    )

    for row in econ["api_baselines"]:
        fw_be = (
            f"`{row['fireworks_0_idle_breakeven_evals_mo']:,}/mo`"
            if row["fireworks_0_idle_breakeven_evals_mo"] is not None
            else "**No token breakeven**"
        )
        pod_be = (
            f"`{row['runpod_24_7_pod_breakeven_evals_mo']:,}/mo`"
            if row["runpod_24_7_pod_breakeven_evals_mo"] is not None
            else "—"
        )
        lines.append(
            f"| **{row['display_name']}** | `${row['cost_per_1k_usd']:.3f}` | "
            f"`${row['monthly_cost_usd']:,.2f}/mo` | {fw_be} | {pod_be} | {row['notes']} |"
        )

    lines.extend(
        [
            f"| **{fw['display_name']}** | `${fw['cost_per_1k_usd']:.3f}` | "
            f"**`${fw['monthly_cost_usd']:,.2f}/mo`** | `$0.00/mo` idle floor | — | "
            f"Primary `$0`-idle serverless 8B tier (`$0.20/1M` tokens + `$5.00/mo` refresh). |",
            f"| **{modal['display_name']}** | `~${modal['cost_per_1k_usd']:.3f}` | "
            f"**`${modal['monthly_cost_usd']:,.2f}/mo`** | `$0.00/mo` idle floor | — | "
            f"Scale-to-zero L4 (`$0.74/hr` GPU) for batched CI sweeps & grammar decoding. |",
            f"| **{pod['display_name']}** | Fixed floor | "
            f"**`${pod['monthly_cost_usd']:,.2f}/mo`** | **FLAGGED WASTE** | `$248.20/mo` idle | "
            f"{pod['warning']} |",
            "",
            "## 4. Explicit Anti-Pattern Guardrail (`$248.20/mo` 24/7 Pod Waste Check)",
            "",
            f"- **24/7 Dedicated Pod Flagged as Waste:** `{'YES' if pod['flagged_as_waste'] else 'NO'}`",
            f"- **Monthly Idle Waste vs. `$0`-Idle Fireworks Serverless:** `${pod['monthly_waste_vs_fireworks_usd']:,.2f}/mo`",
            "- **Provenance & Clean-IP Rule:** Train any recommended LoRA strictly on client-owned raw inputs + "
            "human-verified labels or Apache-2.0/MIT open-weight teachers (never logged GPT/Gemini/Claude outputs).",
            "",
        ]
    )
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# Built-in Deterministic Demo Dataset (AV-01 Structured Extraction Bridge)
# ---------------------------------------------------------------------------
def build_demo_audit_data(n_rows: int = 60, seed: int = 42) -> tuple[
    list[dict[str, Any]], list[dict[str, Any]], list[dict[str, Any]]
]:
    """Generate a deterministic 60-row structured extraction audit dataset (zero external files)."""
    rng = random.Random(seed)
    vendors = ["Acme Cloud", "Nordic Logistics", "Helios Labs", "Veridian Health", "Vektor Robotics"]
    currencies = ["USD", "EUR", "GBP"]

    gold_rows: list[dict[str, Any]] = []
    base_preds: list[dict[str, Any]] = []
    cand_preds: list[dict[str, Any]] = []

    for i in range(n_rows):
        rid = f"inv-{i + 1:04d}"
        expected = {
            "vendor": vendors[i % len(vendors)],
            "currency": currencies[i % len(currencies)],
            "amount_cents": 10000 + (i * 375),
            "tax_exempt": (i % 4 == 0),
        }
        gold_rows.append(
            {
                "record_id": rid,
                "expected_json": expected,
                "required_keys": ["vendor", "currency", "amount_cents", "tax_exempt"],
            }
        )

        # Baseline prompted model: 75% exact match, 10% broken JSON fences, 15% field errors
        if i % 10 == 0:
            base_out: Any = "Sure! Here is the extracted JSON: {vendor: broken"
        elif i % 7 == 0:
            wrong = dict(expected)
            wrong["amount_cents"] = expected["amount_cents"] + 100
            base_out = json.dumps(wrong)
        else:
            base_out = json.dumps(expected)
        base_preds.append({"record_id": rid, "prediction": base_out, "latency_ms": 620.0 + rng.uniform(-40, 80)})

        # Fine-tuned Apache-2.0 Qwen3-8B LoRA: 98.3% exact match (59/60), 100% strict JSON
        if i == n_rows - 1:
            wrong_c = dict(expected)
            wrong_c["tax_exempt"] = not expected["tax_exempt"]
            cand_out = json.dumps(wrong_c)
        else:
            cand_out = json.dumps(expected)
        cand_preds.append({"record_id": rid, "prediction": cand_out, "latency_ms": 210.0 + rng.uniform(-20, 30)})

    return gold_rows, base_preds, cand_preds


# ---------------------------------------------------------------------------
# CLI Entrypoint
# ---------------------------------------------------------------------------
def build_arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description="Track 1 (AV-31/AV-30) Client EvalOps & ROI Breakeven Audit CLI"
    )
    p.add_argument("--demo", action="store_true", help="Run built-in 60-row structured extraction demo audit.")
    p.add_argument("--client", type=str, default="demo-client-av01", help="Client or project name.")
    p.add_argument("--dataset", type=Path, help="Gold dataset JSONL (verdict or JSON-extraction rows).")
    p.add_argument("--baseline-preds", type=Path, help="Baseline model predictions JSONL.")
    p.add_argument("--candidate-preds", type=Path, help="Candidate LoRA/model predictions JSONL.")
    p.add_argument("--monthly-volume", type=int, default=100_000, help="Client monthly evaluation volume.")
    p.add_argument(
        "--baseline-model",
        type=str,
        default="gpt-5",
        choices=[s.key for s in API_BASELINES],
        help="Client's current production API baseline for ROI breakeven.",
    )
    p.add_argument(
        "--task-mode",
        type=str,
        default="auto",
        choices=["auto", "verdict", "extraction"],
        help="Evaluation scoring mode (auto-detects verdict vs JSON extraction).",
    )
    p.add_argument("--require-zero-egress", action="store_true", help="Client requires self-hosted VPC privacy.")
    p.add_argument("--n-bootstrap", type=int, default=1000, help="Bootstrap resamples for 95%% CIs.")
    p.add_argument("--seed", type=int, default=42, help="Random seed for deterministic bootstrap CIs.")
    p.add_argument("--output-dir", type=Path, required=True, help="Directory for JSON + Markdown audit outputs.")
    return p


def main(argv: list[str] | None = None) -> int:
    args = build_arg_parser().parse_args(argv)
    if args.demo:
        gold_rows, base_preds, cand_preds = build_demo_audit_data(n_rows=60, seed=args.seed)
    else:
        if not (args.dataset and args.baseline_preds and args.candidate_preds):
            raise SystemExit(
                "Error: --dataset, --baseline-preds, and --candidate-preds are required unless --demo is set."
            )
        gold_rows = _load_jsonl(args.dataset)
        base_preds = _load_jsonl(args.baseline_preds)
        cand_preds = _load_jsonl(args.candidate_preds)

    report = run_evalops_audit(
        client_name=args.client,
        gold_rows=gold_rows,
        baseline_pred_rows=base_preds,
        candidate_pred_rows=cand_preds,
        monthly_volume=args.monthly_volume,
        baseline_model=args.baseline_model,
        task_mode=args.task_mode,
        n_bootstrap=args.n_bootstrap,
        seed=args.seed,
        require_zero_egress=args.require_zero_egress,
    )

    args.output_dir.mkdir(parents=True, exist_ok=True)
    json_path = args.output_dir / "client_evalops_audit.json"
    md_path = args.output_dir / "client_evalops_audit.md"
    json_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    md_path.write_text(render_evalops_markdown(report) + "\n", encoding="utf-8")

    print(
        f"[EVALOPS_AUDIT] client={report['client_name']} | mode={report['task_mode']} | "
        f"VERDICT={report['verdict']} | acc={report['candidate_metrics']['accuracy']:.2%} "
        f"(delta={report['deltas_candidate_minus_baseline']['delta_accuracy']:+.2%}, "
        f"p={report['statistics']['mcnemar_exact_pvalue']:.6f}) -> {args.output_dir}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
