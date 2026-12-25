"""Execution-verified Path B v1.1 Long-File Search-Replace Dataset Generator (`role_b_tech`).

Generates ~1,020 execution-verified `(ProposerHypothesis + RollingHistory + LongEditableFiles)
-> TechEditResponse` training/validation/holdout records across 19 completely disjoint
80-220 line multi-function Python repositories:
  - 12 train repos (~750 rows)
  -  3 val repos   (~150 rows)
  -  4 completely unseen sealed long-file OOD holdout repos (120 rows, 100-220 lines each)

Zero overlap with `targets/micro_repo_template/` (MicroRegressor / solver.py / val_mse) or
`targets/json_extractor_target/` (invoice regex / extractor.py / extraction_f1).

Distribution properties by construction:
  - Every primary editable file is strictly 80-220 lines with 4-10 functions/classes.
  - Edit locations span lines 10-210 (top constants, middle helpers/methods, bottom entrypoints).
  - Edit complexity mix: ~65% single-edit, ~25% multi-edit (2-3 coordinated edits), ~10% 2-file allowlist.
  - ~40% iterative error-recovery & metric-feedback turns (populated `rolling_history` + `recent_failure_summary`).

Every gold record is verified at generation time via:
  1. Strict `TechEditResponse` Pydantic v2 validation
  2. `tech_edit_to_patch_response()` / `compile_edits_to_unified_diff()` (exact unique match)
  3. Real `apply_unified_diff()` + `ast.parse()` on every modified file
  4. Real Python `exec()` runtime functional/metric verification proving patched code passes
  5. Zero AST anti-cheat flags (`scan_unified_diff_anticheat == []`)
  6. Strict allowlist compliance, hardware VRAM cap compliance, and zero `targets/` overlap

CLI usage:
    python -m src.role_b_v1_1_dataset --output-dir datasets/verified_role_b_v1_1 --count 1020 --seed 42
"""

from __future__ import annotations

import argparse
import ast
import hashlib
import json
import random
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from src.edit_compiler import (
    EditOperation,
    TechEditResponse,
    tech_edit_to_patch_response,
)
from src.role_b_dataset import (
    COLAB_PROFILES,
    HARDWARE_VRAM_CAPS_GB,
    apply_unified_diff,
)
from src.sandbox_runner import scan_unified_diff_anticheat
from src.schemas import (
    HardwareProfile,
    ObjectiveSpec,
    ProposerHypothesis,
    RoleId,
    RunConfig,
    SourceType,
    VerifiedBy,
)

ROLE_B_V1_1_SYSTEM_PROMPT = (
    "You are role_b_tech (rsi-tech v1.1), a Sandbox-Verified Experiment Diff Technician. "
    "Translate hypothesis, attempt_history, and editable_files into ONE minimal valid JSON object "
    "matching TechEditResponse (schema_version 1.0) with exact search/replace edits touching ONLY "
    "allowlist_paths and obeying the hardware_profile VRAM cap. "
    "Every edit.search must be copied verbatim and uniquely from editable_files. "
    "Keep each search and replace block concise (only the minimal 1-12 lines needed to uniquely anchor the edit; "
    "never copy entire unchanged functions). "
    "Output ONLY one valid minified JSON object with NO markdown code fences anywhere."
)

# Disjoint split registries (12 train / 3 val / 4 unseen sealed long-file OOD holdout)
TRAIN_REPO_IDS: tuple[str, ...] = (
    "rb11_train_cg_solver_01",
    "rb11_train_kalman_1d_02",
    "rb11_train_ema_forecast_03",
    "rb11_train_bm25_index_04",
    "rb11_train_bpe_vocab_05",
    "rb11_train_trie_prefix_06",
    "rb11_train_amp_accum_07",
    "rb11_train_lr_cosine_08",
    "rb11_train_csv_stream_09",
    "rb11_train_lfu_cache_10",
    "rb11_train_dijkstra_net_11",
    "rb11_train_token_bucket_12",
)

VAL_REPO_IDS: tuple[str, ...] = (
    "rb11_val_quantile_sketch_13",
    "rb11_val_minhash_dedup_14",
    "rb11_val_astar_grid_15",
)

HOLDOUT_REPO_IDS: tuple[str, ...] = (
    "rb11_holdout_tabular_cv_16",
    "rb11_holdout_md_table_17",
    "rb11_holdout_knn_index_18",
    "rb11_holdout_retry_sched_19",
)

# Forbidden live-target identifiers (runtime zero-overlap enforcement)
FORBIDDEN_TARGET_TOKENS: tuple[str, ...] = (
    "micro_repo_template",
    "json_extractor_target",
    "MicroRegressor",
    "mutable/solver.py",
    "mutable/extractor.py",
    "_extract_invoice_id",
    "train_and_predict",
    "val_mse",
    "extraction_f1",
)


def format_role_b_v1_1_user_prompt(
    hypothesis: dict[str, Any],
    editable_files: dict[str, str],
    attempt_history: list[dict[str, Any]] | None = None,
) -> str:
    """Canonical minified user prompt shared bit-for-bit by v1.1 training, eval, and closed-loop RSI."""
    return json.dumps(
        {
            "schema_version": "1.0",
            "hypothesis": hypothesis,
            "attempt_history": list(attempt_history or []),
            "editable_files": editable_files,
        },
        separators=(",", ":"),
    )


def _assert_zero_targets_overlap(
    repo_id: str,
    editable_files: dict[str, str],
    metric_name: str,
) -> None:
    blob = f"{repo_id}\n{metric_name}\n" + "\n".join(
        f"{k}\n{v}" for k, v in editable_files.items()
    )
    for tok in FORBIDDEN_TARGET_TOKENS:
        if tok in blob:
            raise AssertionError(
                f"Zero-overlap breach in v1.1 dataset: forbidden target token '{tok}' in {repo_id}"
            )


# ---------------------------------------------------------------------------
# Realistic 80-220 Line Multi-Function Python Module Synthesizer
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class RepoDomainBlueprint:
    repo_id: str
    split: str  # "train" | "val" | "holdout"
    task_family: str
    rel_path: str
    companion_path: str
    metric_name: str
    direction: str  # "maximize" | "minimize"
    baseline_metric: float
    module_title: str
    class_name: str
    # Site A (top config constants, lines ~15-35)
    top_const_name: str
    top_base_val: str
    top_good_vals: tuple[str, ...]
    top_hyp_template: str
    # Site B (mid-file core algorithm / bug fix, lines ~60-125)
    mid_func_name: str
    mid_base_body: str
    mid_good_body: str
    mid_hyp_variants: tuple[str, ...]
    # Site C (lower-file edge-case / scoring / aggregation fix, lines ~125-195)
    bot_func_name: str
    bot_base_body: str
    bot_good_body: str
    bot_hyp_variants: tuple[str, ...]
    # Executable test snippet proving patched code works cleanly
    runtime_test_top: str
    runtime_test_mid: str
    runtime_test_bot: str


def _make_domain_blueprints() -> list[RepoDomainBlueprint]:
    """Build 19 genuinely distinct pure-Python algorithmic & systems blueprints."""
    specs: list[RepoDomainBlueprint] = [
        # --- 12 TRAIN REPOS ---
        RepoDomainBlueprint(
            repo_id="rb11_train_cg_solver_01",
            split="train",
            task_family="cg_sparse_solver",
            rel_path="mutable/cg_solver.py",
            companion_path="mutable/cg_defaults.py",
            metric_name="residual_l2",
            direction="minimize",
            baseline_metric=0.0842,
            module_title="Conjugate Gradient Sparse Linear System Solver",
            class_name="SparseCGKernel",
            top_const_name="DEFAULT_TOLERANCE",
            top_base_val="1e-2",
            top_good_vals=("1e-6", "5e-7", "1e-7"),
            top_hyp_template="Tighten {const} from {old} to {new} so conjugate gradient converges past residual plateau.",
            mid_func_name="compute_step_alpha",
            mid_base_body=(
                "def compute_step_alpha(rs_old: float, p_ap: float) -> float:\n"
                "    # Bug: lacks denominator guard when matrix is near-singular\n"
                "    return rs_old / p_ap\n"
            ),
            mid_good_body=(
                "def compute_step_alpha(rs_old: float, p_ap: float) -> float:\n"
                "    # Safe guard against zero or negative curvature\n"
                "    if abs(p_ap) < 1e-12:\n"
                "        return 0.0\n"
                "    return rs_old / p_ap\n"
            ),
            mid_hyp_variants=(
                "Guard compute_step_alpha against ZeroDivisionError when p_ap approaches 0.0.",
                "Add numerical denominator floor (1e-12) in compute_step_alpha to prevent division blowup.",
            ),
            bot_func_name="estimate_condition_ratio",
            bot_base_body=(
                "def estimate_condition_ratio(diag: list[float]) -> float:\n"
                "    vals = [abs(x) for x in diag]\n"
                "    return max(vals) / min(vals)\n"
            ),
            bot_good_body=(
                "def estimate_condition_ratio(diag: list[float]) -> float:\n"
                "    vals = [abs(x) for x in diag if abs(x) > 1e-12]\n"
                "    if not vals:\n"
                "        return 1.0\n"
                "    return max(vals) / min(vals)\n"
            ),
            bot_hyp_variants=(
                "Filter near-zero diagonals in estimate_condition_ratio so singular pivots return 1.0 instead of crashing.",
                "Prevent ZeroDivisionError on empty or zero diagonal entries in estimate_condition_ratio.",
            ),
            runtime_test_top="assert DEFAULT_TOLERANCE < 1e-4",
            runtime_test_mid="assert compute_step_alpha(1.0, 0.0) == 0.0 and abs(compute_step_alpha(4.0, 2.0) - 2.0) < 1e-9",
            runtime_test_bot="assert estimate_condition_ratio([0.0, 0.0]) == 1.0 and abs(estimate_condition_ratio([0.0, 2.0, 8.0]) - 4.0) < 1e-9",
        ),
        RepoDomainBlueprint(
            repo_id="rb11_train_kalman_1d_02",
            split="train",
            task_family="kalman_state_filter",
            rel_path="mutable/kalman_filter.py",
            companion_path="mutable/kalman_cfg.py",
            metric_name="tracking_rmse",
            direction="minimize",
            baseline_metric=0.412,
            module_title="1D Scalar Kalman State-Space Filter",
            class_name="ScalarKalmanTracker",
            top_const_name="PROCESS_NOISE_Q",
            top_base_val="0.5",
            top_good_vals=("0.02", "0.015", "0.01"),
            top_hyp_template="Lower {const} from {old} to {new} to smooth sensor jitter on steady trajectories.",
            mid_func_name="kalman_gain",
            mid_base_body=(
                "def kalman_gain(pred_var: float, meas_noise_r: float) -> float:\n"
                "    return pred_var / (pred_var + meas_noise_r)\n"
            ),
            mid_good_body=(
                "def kalman_gain(pred_var: float, meas_noise_r: float) -> float:\n"
                "    denom = max(pred_var + meas_noise_r, 1e-12)\n"
                "    gain = pred_var / denom\n"
                "    return max(0.0, min(1.0, gain))\n"
            ),
            mid_hyp_variants=(
                "Clamp kalman_gain strictly to [0.0, 1.0] and guard denominator against zero measurement noise.",
                "Add denominator floor and [0, 1] gain clamping in kalman_gain for numerical stability.",
            ),
            bot_func_name="joseph_covariance_update",
            bot_base_body=(
                "def joseph_covariance_update(gain: float, pred_var: float, meas_noise_r: float) -> float:\n"
                "    return (1.0 - gain) * pred_var\n"
            ),
            bot_good_body=(
                "def joseph_covariance_update(gain: float, pred_var: float, meas_noise_r: float) -> float:\n"
                "    one_minus_k = 1.0 - gain\n"
                "    return max(1e-12, (one_minus_k * one_minus_k) * pred_var + (gain * gain) * meas_noise_r)\n"
            ),
            bot_hyp_variants=(
                "Upgrade joseph_covariance_update to full Joseph stabilized form so covariance stays strictly positive.",
                "Use Joseph form (1-K)^2*P + K^2*R in joseph_covariance_update to eliminate negative variance drift.",
            ),
            runtime_test_top="assert PROCESS_NOISE_Q <= 0.05",
            runtime_test_mid="assert 0.0 <= kalman_gain(0.0, 0.0) <= 1.0 and abs(kalman_gain(1.0, 1.0) - 0.5) < 1e-9",
            runtime_test_bot="assert joseph_covariance_update(1.2, 1.0, 0.5) > 0.0",
        ),
        RepoDomainBlueprint(
            repo_id="rb11_train_ema_forecast_03",
            split="train",
            task_family="ema_forecaster",
            rel_path="mutable/ema_forecaster.py",
            companion_path="mutable/ema_cfg.py",
            metric_name="smape_error",
            direction="minimize",
            baseline_metric=11.45,
            module_title="Adaptive Exponential Smoothing Time-Series Forecaster",
            class_name="AdaptiveEMASmoother",
            top_const_name="DEFAULT_ALPHA",
            top_base_val="0.9",
            top_good_vals=("0.25", "0.20", "0.18"),
            top_hyp_template="Reduce {const} from {old} to {new} to curb high-frequency noise amplification.",
            mid_func_name="compute_smape",
            mid_base_body=(
                "def compute_smape(actuals: list[float], preds: list[float]) -> float:\n"
                "    errs = [abs(a - p) / (abs(a) + abs(p)) for a, p in zip(actuals, preds)]\n"
                "    return 200.0 * sum(errs) / len(errs)\n"
            ),
            mid_good_body=(
                "def compute_smape(actuals: list[float], preds: list[float]) -> float:\n"
                "    if not actuals or len(actuals) != len(preds):\n"
                "        return 0.0\n"
                "    errs = [\n"
                "        0.0 if (abs(a) + abs(p)) < 1e-12 else abs(a - p) / (abs(a) + abs(p))\n"
                "        for a, p in zip(actuals, preds)\n"
                "    ]\n"
                "    return 200.0 * sum(errs) / len(errs)\n"
            ),
            mid_hyp_variants=(
                "Handle all-zero series and empty inputs safely in compute_smape without ZeroDivisionError.",
                "Guard compute_smape when abs(a) + abs(p) == 0 or input lists are empty.",
            ),
            bot_func_name="rolling_trend_slope",
            bot_base_body=(
                "def rolling_trend_slope(series: list[float], window: int) -> float:\n"
                "    seg = series[-window:]\n"
                "    return (seg[-1] - seg[0]) / (len(seg) - 1)\n"
            ),
            bot_good_body=(
                "def rolling_trend_slope(series: list[float], window: int) -> float:\n"
                "    if window <= 1 or len(series) < 2:\n"
                "        return 0.0\n"
                "    seg = series[-window:]\n"
                "    return (seg[-1] - seg[0]) / max(1, len(seg) - 1)\n"
            ),
            bot_hyp_variants=(
                "Prevent ZeroDivisionError in rolling_trend_slope when series has fewer than 2 elements or window <= 1.",
                "Return 0.0 cleanly from rolling_trend_slope for degenerate windows (len < 2).",
            ),
            runtime_test_top="assert DEFAULT_ALPHA <= 0.3",
            runtime_test_mid="assert compute_smape([0.0, 1.0], [0.0, 1.0]) == 0.0 and compute_smape([], []) == 0.0",
            runtime_test_bot="assert rolling_trend_slope([5.0], 4) == 0.0 and abs(rolling_trend_slope([1.0, 3.0, 5.0], 3) - 2.0) < 1e-9",
        ),
        RepoDomainBlueprint(
            repo_id="rb11_train_bm25_index_04",
            split="train",
            task_family="bm25_inverted_index",
            rel_path="mutable/bm25_index.py",
            companion_path="mutable/bm25_cfg.py",
            metric_name="ndcg_at_10",
            direction="maximize",
            baseline_metric=0.612,
            module_title="BM25 Inverted-Index Document Ranker",
            class_name="InvertedBM25Index",
            top_const_name="BM25_K1",
            top_base_val="3.5",
            top_good_vals=("1.2", "1.4", "1.5"),
            top_hyp_template="Tune {const} from {old} to {new} to curb term-frequency saturation bias.",
            mid_func_name="compute_idf",
            mid_base_body=(
                "def compute_idf(num_docs: int, doc_freq: int) -> float:\n"
                "    return math.log((num_docs - doc_freq) / doc_freq)\n"
            ),
            mid_good_body=(
                "def compute_idf(num_docs: int, doc_freq: int) -> float:\n"
                "    if num_docs <= 0 or doc_freq <= 0:\n"
                "        return 0.0\n"
                "    return math.log(1.0 + (num_docs - doc_freq + 0.5) / (doc_freq + 0.5))\n"
            ),
            mid_hyp_variants=(
                "Switch compute_idf to Robertson-Sparck Jones +1 smoothed IDF so common terms never produce negative or NaN scores.",
                "Fix math domain error in compute_idf when doc_freq == 0 or doc_freq >= num_docs.",
            ),
            bot_func_name="normalize_query_tokens",
            bot_base_body=(
                "def normalize_query_tokens(query: str) -> list[str]:\n"
                "    return query.split(' ')\n"
            ),
            bot_good_body=(
                "def normalize_query_tokens(query: str) -> list[str]:\n"
                "    cleaned = re.sub(r'[^a-z0-9_]+', ' ', query.lower())\n"
                "    return [tok for tok in cleaned.split() if len(tok) >= 2]\n"
            ),
            bot_hyp_variants=(
                "Lowercase, strip punctuation, and filter 1-char noise in normalize_query_tokens.",
                "Improve normalize_query_tokens with case-folding and punctuation stripping to boost recall.",
            ),
            runtime_test_top="assert 1.0 <= BM25_K1 <= 1.8",
            runtime_test_mid="assert compute_idf(10, 10) > 0.0 and compute_idf(10, 0) == 0.0",
            runtime_test_bot="assert normalize_query_tokens('Hello, WORLD! a') == ['hello', 'world']",
        ),
        RepoDomainBlueprint(
            repo_id="rb11_train_bpe_vocab_05",
            split="train",
            task_family="bpe_vocab_trainer",
            rel_path="mutable/bpe_trainer.py",
            companion_path="mutable/bpe_cfg.py",
            metric_name="compression_ratio",
            direction="maximize",
            baseline_metric=2.14,
            module_title="Byte-Pair Encoding Merge Vocabulary Trainer",
            class_name="BytePairTrainer",
            top_const_name="MIN_PAIR_FREQUENCY",
            top_base_val="50",
            top_good_vals=("2", "3", "4"),
            top_hyp_template="Lower {const} from {old} to {new} so medium-frequency subwords merge cleanly.",
            mid_func_name="count_adjacent_pairs",
            mid_base_body=(
                "def count_adjacent_pairs(tokens: list[str]) -> dict[tuple[str, str], int]:\n"
                "    counts: dict[tuple[str, str], int] = {}\n"
                "    for i in range(len(tokens)):\n"
                "        pair = (tokens[i], tokens[i + 1])\n"
                "        counts[pair] = counts.get(pair, 0) + 1\n"
                "    return counts\n"
            ),
            mid_good_body=(
                "def count_adjacent_pairs(tokens: list[str]) -> dict[tuple[str, str], int]:\n"
                "    counts: dict[tuple[str, str], int] = {}\n"
                "    for i in range(len(tokens) - 1):\n"
                "        pair = (tokens[i], tokens[i + 1])\n"
                "        counts[pair] = counts.get(pair, 0) + 1\n"
                "    return counts\n"
            ),
            mid_hyp_variants=(
                "Fix off-by-one IndexError in count_adjacent_pairs loop bound (use len(tokens) - 1).",
                "Correct range upper bound in count_adjacent_pairs so tokens[i + 1] never raises IndexError.",
            ),
            bot_func_name="apply_single_merge",
            bot_base_body=(
                "def apply_single_merge(tokens: list[str], pair: tuple[str, str]) -> list[str]:\n"
                "    out: list[str] = []\n"
                "    for i in range(len(tokens)):\n"
                "        if i + 1 < len(tokens) and (tokens[i], tokens[i + 1]) == pair:\n"
                "            out.append(pair[0] + pair[1])\n"
                "        else:\n"
                "            out.append(tokens[i])\n"
                "    return out\n"
            ),
            bot_good_body=(
                "def apply_single_merge(tokens: list[str], pair: tuple[str, str]) -> list[str]:\n"
                "    out: list[str] = []\n"
                "    i = 0\n"
                "    while i < len(tokens):\n"
                "        if i + 1 < len(tokens) and (tokens[i], tokens[i + 1]) == pair:\n"
                "            out.append(pair[0] + pair[1])\n"
                "            i += 2\n"
                "        else:\n"
                "            out.append(tokens[i])\n"
                "            i += 1\n"
                "    return out\n"
            ),
            bot_hyp_variants=(
                "Fix apply_single_merge to advance index by 2 after merging a pair instead of duplicating the second symbol.",
                "Use while loop with i += 2 on merge in apply_single_merge so merged tokens are not double-emitted.",
            ),
            runtime_test_top="assert MIN_PAIR_FREQUENCY <= 5",
            runtime_test_mid="assert count_adjacent_pairs(['a', 'b', 'a', 'b']) == {('a', 'b'): 2, ('b', 'a'): 1}",
            runtime_test_bot="assert apply_single_merge(['a', 'b', 'c'], ('a', 'b')) == ['ab', 'c']",
        ),
        RepoDomainBlueprint(
            repo_id="rb11_train_trie_prefix_06",
            split="train",
            task_family="trie_autocomplete",
            rel_path="mutable/trie_engine.py",
            companion_path="mutable/trie_cfg.py",
            metric_name="mrr_at_5",
            direction="maximize",
            baseline_metric=0.721,
            module_title="Weighted Prefix Trie Autocomplete Engine",
            class_name="WeightedPrefixTrie",
            top_const_name="MAX_SUGGESTIONS",
            top_base_val="2",
            top_good_vals=("5", "8", "10"),
            top_hyp_template="Increase {const} from {old} to {new} to improve top-5 suggestion coverage.",
            mid_func_name="rank_candidates",
            mid_base_body=(
                "def rank_candidates(items: list[tuple[str, float]], limit: int) -> list[str]:\n"
                "    ordered = sorted(items, key=lambda kv: kv[1])\n"
                "    return [k for k, _ in ordered[:limit]]\n"
            ),
            mid_good_body=(
                "def rank_candidates(items: list[tuple[str, float]], limit: int) -> list[str]:\n"
                "    ordered = sorted(items, key=lambda kv: (-kv[1], kv[0]))\n"
                "    return [k for k, _ in ordered[:max(0, limit)]]\n"
            ),
            mid_hyp_variants=(
                "Fix sort direction in rank_candidates to descending weight with deterministic lexicographic tie-breaking.",
                "Sort highest-weighted autocomplete candidates first in rank_candidates.",
            ),
            bot_func_name="normalize_prefix",
            bot_base_body=(
                "def normalize_prefix(raw: str) -> str:\n"
                "    return raw.strip()\n"
            ),
            bot_good_body=(
                "def normalize_prefix(raw: str) -> str:\n"
                "    return ' '.join(raw.strip().lower().split())\n"
            ),
            bot_hyp_variants=(
                "Case-fold and collapse internal whitespace in normalize_prefix for higher cache hit rate.",
                "Normalize prefix casing and whitespace in normalize_prefix.",
            ),
            runtime_test_top="assert MAX_SUGGESTIONS >= 5",
            runtime_test_mid="assert rank_candidates([('b', 1.0), ('a', 5.0), ('c', 5.0)], 2) == ['a', 'c']",
            runtime_test_bot="assert normalize_prefix('  Py   Torch ') == 'py torch'",
        ),
        RepoDomainBlueprint(
            repo_id="rb11_train_amp_accum_07",
            split="train",
            task_family="amp_grad_accum",
            rel_path="mutable/amp_stepper.py",
            companion_path="mutable/amp_cfg.py",
            metric_name="step_stability_score",
            direction="maximize",
            baseline_metric=0.78,
            module_title="Mixed-Precision Gradient Accumulation Stepper",
            class_name="GradAccumController",
            top_const_name="DEFAULT_GRAD_ACCUM",
            top_base_val="1",
            top_good_vals=("4", "8", "16"),
            top_hyp_template="Set {const} from {old} to {new} to maintain effective batch size within 24GB VRAM.",
            mid_func_name="scale_microbatch_loss",
            mid_base_body=(
                "def scale_microbatch_loss(loss: float, accum_steps: int) -> float:\n"
                "    return loss * accum_steps\n"
            ),
            mid_good_body=(
                "def scale_microbatch_loss(loss: float, accum_steps: int) -> float:\n"
                "    return loss / max(1, accum_steps)\n"
            ),
            mid_hyp_variants=(
                "Divide microbatch loss by accum_steps instead of multiplying in scale_microbatch_loss.",
                "Fix gradient accumulation scaling bug in scale_microbatch_loss (loss / max(1, accum_steps)).",
            ),
            bot_func_name="adjust_loss_scale",
            bot_base_body=(
                "def adjust_loss_scale(current_scale: float, found_inf: bool) -> float:\n"
                "    if found_inf:\n"
                "        return current_scale * 2.0\n"
                "    return current_scale\n"
            ),
            bot_good_body=(
                "def adjust_loss_scale(current_scale: float, found_inf: bool) -> float:\n"
                "    if found_inf:\n"
                "        return max(1.0, current_scale * 0.5)\n"
                "    return min(65536.0, current_scale * 1.05)\n"
            ),
            bot_hyp_variants=(
                "Halve dynamic loss scale on overflow instead of doubling it in adjust_loss_scale.",
                "Fix overflow backoff direction in adjust_loss_scale (backoff 0.5x on inf, gentle growth when finite).",
            ),
            runtime_test_top="assert DEFAULT_GRAD_ACCUM >= 4",
            runtime_test_mid="assert abs(scale_microbatch_loss(8.0, 4) - 2.0) < 1e-9",
            runtime_test_bot="assert adjust_loss_scale(1024.0, True) == 512.0",
        ),
        RepoDomainBlueprint(
            repo_id="rb11_train_lr_cosine_08",
            split="train",
            task_family="cosine_lr_scheduler",
            rel_path="mutable/lr_schedule.py",
            companion_path="mutable/lr_cfg.py",
            metric_name="convergence_score",
            direction="maximize",
            baseline_metric=0.815,
            module_title="Warmup Cosine Learning-Rate & Gradient-Norm Controller",
            class_name="CosineWarmupSchedule",
            top_const_name="WARMUP_RATIO",
            top_base_val="0.0",
            top_good_vals=("0.05", "0.06", "0.08"),
            top_hyp_template="Enable linear warmup by raising {const} from {old} to {new} to prevent early gradient spikes.",
            mid_func_name="compute_cosine_lr",
            mid_base_body=(
                "def compute_cosine_lr(step: int, warmup_steps: int, total_steps: int, base_lr: float) -> float:\n"
                "    if step < warmup_steps:\n"
                "        return base_lr * (step / warmup_steps)\n"
                "    progress = (step - warmup_steps) / (total_steps - warmup_steps)\n"
                "    return base_lr * 0.5 * (1.0 + math.cos(math.pi * progress))\n"
            ),
            mid_good_body=(
                "def compute_cosine_lr(step: int, warmup_steps: int, total_steps: int, base_lr: float) -> float:\n"
                "    if warmup_steps > 0 and step < warmup_steps:\n"
                "        return base_lr * (max(1, step) / warmup_steps)\n"
                "    denom = max(1, total_steps - warmup_steps)\n"
                "    progress = min(1.0, max(0.0, (step - warmup_steps) / denom))\n"
                "    return base_lr * 0.5 * (1.0 + math.cos(math.pi * progress))\n"
            ),
            mid_hyp_variants=(
                "Clamp cosine progress to [0, 1] and guard total_steps == warmup_steps in compute_cosine_lr.",
                "Fix ZeroDivisionError and step-overshoot oscillation in compute_cosine_lr.",
            ),
            bot_func_name="clip_gradient_vector",
            bot_base_body=(
                "def clip_gradient_vector(grads: list[float], max_norm: float) -> list[float]:\n"
                "    norm = math.sqrt(sum(g * g for g in grads))\n"
                "    return [g * (max_norm / norm) for g in grads]\n"
            ),
            bot_good_body=(
                "def clip_gradient_vector(grads: list[float], max_norm: float) -> list[float]:\n"
                "    norm = math.sqrt(sum(g * g for g in grads))\n"
                "    if norm <= max_norm or norm < 1e-12:\n"
                "        return list(grads)\n"
                "    scale = max_norm / norm\n"
                "    return [g * scale for g in grads]\n"
            ),
            bot_hyp_variants=(
                "Only rescale gradients when norm > max_norm (and guard zero norm) in clip_gradient_vector.",
                "Fix clip_gradient_vector so small gradients are not amplified up to max_norm.",
            ),
            runtime_test_top="assert 0.03 <= WARMUP_RATIO <= 0.10",
            runtime_test_mid="assert compute_cosine_lr(150, 10, 100, 1e-3) == 0.0 and compute_cosine_lr(10, 10, 10, 1e-3) >= 0.0",
            runtime_test_bot="assert clip_gradient_vector([0.1, 0.0], 1.0) == [0.1, 0.0] and clip_gradient_vector([0.0, 0.0], 1.0) == [0.0, 0.0]",
        ),
        RepoDomainBlueprint(
            repo_id="rb11_train_csv_stream_09",
            split="train",
            task_family="csv_stream_parser",
            rel_path="mutable/csv_streamer.py",
            companion_path="mutable/csv_cfg.py",
            metric_name="parse_pass_rate",
            direction="maximize",
            baseline_metric=0.84,
            module_title="Streaming UTF-8 Delimited Table Schema Validator",
            class_name="DelimitedStreamValidator",
            top_const_name="MAX_COLUMN_MISMATCH_TOLERANCE",
            top_base_val="5",
            top_good_vals=("0",),
            top_hyp_template="Tighten {const} from {old} to {new} to reject ragged rows strictly.",
            mid_func_name="strip_utf8_bom",
            mid_base_body=(
                "def strip_utf8_bom(header: str) -> str:\n"
                "    return header.strip()\n"
            ),
            mid_good_body=(
                "def strip_utf8_bom(header: str) -> str:\n"
                "    return header.lstrip('\\ufeff').strip()\n"
            ),
            mid_hyp_variants=(
                "Strip leading UTF-8 BOM (\\ufeff) in strip_utf8_bom so Excel-exported CSV headers match schema.",
                "Fix UTF-8 BOM contamination on first header column inside strip_utf8_bom.",
            ),
            bot_func_name="coerce_numeric_cell",
            bot_base_body=(
                "def coerce_numeric_cell(raw: str) -> float:\n"
                "    return float(raw)\n"
            ),
            bot_good_body=(
                "def coerce_numeric_cell(raw: str) -> float:\n"
                "    cleaned = raw.strip().replace(',', '').replace('_', '')\n"
                "    if not cleaned or cleaned.lower() in {'na', 'nan', 'null', 'none'}:\n"
                "        return 0.0\n"
                "    return float(cleaned)\n"
            ),
            bot_hyp_variants=(
                "Handle thousand separators and NA/null tokens cleanly inside coerce_numeric_cell.",
                "Sanitize commas and missing-value markers in coerce_numeric_cell before float conversion.",
            ),
            runtime_test_top="assert MAX_COLUMN_MISMATCH_TOLERANCE == 0",
            runtime_test_mid="assert strip_utf8_bom('\\ufeffuser_id ') == 'user_id'",
            runtime_test_bot="assert coerce_numeric_cell('1,250.5') == 1250.5 and coerce_numeric_cell('NA') == 0.0",
        ),
        RepoDomainBlueprint(
            repo_id="rb11_train_lfu_cache_10",
            split="train",
            task_family="lfu_ttl_cache",
            rel_path="mutable/lfu_cache.py",
            companion_path="mutable/cache_cfg.py",
            metric_name="cache_hit_rate",
            direction="maximize",
            baseline_metric=0.69,
            module_title="Bounded LFU/TTL In-Memory Object Cache",
            class_name="BoundedLFUCache",
            top_const_name="DEFAULT_TTL_SECONDS",
            top_base_val="5.0",
            top_good_vals=("60.0", "120.0", "300.0"),
            top_hyp_template="Extend {const} from {old} to {new} to stop premature hot-key expiration.",
            mid_func_name="select_eviction_key",
            mid_base_body=(
                "def select_eviction_key(freq_map: dict[str, int], last_seen: dict[str, float]) -> str:\n"
                "    return max(freq_map.keys(), key=lambda k: (freq_map[k], last_seen.get(k, 0.0)))\n"
            ),
            mid_good_body=(
                "def select_eviction_key(freq_map: dict[str, int], last_seen: dict[str, float]) -> str:\n"
                "    return min(freq_map.keys(), key=lambda k: (freq_map[k], last_seen.get(k, 0.0)))\n"
            ),
            mid_hyp_variants=(
                "Fix select_eviction_key to evict the LEAST-frequently-used (min) key instead of the hottest (max) key.",
                "Replace max with min in select_eviction_key so cold entries are evicted first.",
            ),
            bot_func_name="is_entry_expired",
            bot_base_body=(
                "def is_entry_expired(stored_at: float, now: float, ttl_sec: float) -> bool:\n"
                "    return (now - stored_at) < ttl_sec\n"
            ),
            bot_good_body=(
                "def is_entry_expired(stored_at: float, now: float, ttl_sec: float) -> bool:\n"
                "    if ttl_sec <= 0.0:\n"
                "        return True\n"
                "    return (now - stored_at) >= ttl_sec\n"
            ),
            bot_hyp_variants=(
                "Invert broken expiration inequality in is_entry_expired (expired when now - stored_at >= ttl_sec).",
                "Fix is_entry_expired logic bug that falsely expired fresh entries.",
            ),
            runtime_test_top="assert DEFAULT_TTL_SECONDS >= 60.0",
            runtime_test_mid="assert select_eviction_key({'hot': 99, 'cold': 1}, {'hot': 10.0, 'cold': 2.0}) == 'cold'",
            runtime_test_bot="assert is_entry_expired(100.0, 110.0, 60.0) is False and is_entry_expired(100.0, 170.0, 60.0) is True",
        ),
        RepoDomainBlueprint(
            repo_id="rb11_train_dijkstra_net_11",
            split="train",
            task_family="dijkstra_graph_router",
            rel_path="mutable/graph_router.py",
            companion_path="mutable/graph_cfg.py",
            metric_name="routing_accuracy",
            direction="maximize",
            baseline_metric=0.77,
            module_title="Weighted Directed Graph Dijkstra & DAG Cycle Checker",
            class_name="WeightedGraphRouter",
            top_const_name="MAX_HOPS_LIMIT",
            top_base_val="3",
            top_good_vals=("16", "32", "64"),
            top_hyp_template="Raise {const} from {old} to {new} so multi-hop shortest paths are not truncated.",
            mid_func_name="relax_edge",
            mid_base_body=(
                "def relax_edge(dist_u: float, weight: float, dist_v: float) -> tuple[bool, float]:\n"
                "    cand = dist_u + weight\n"
                "    if cand > dist_v:\n"
                "        return True, cand\n"
                "    return False, dist_v\n"
            ),
            mid_good_body=(
                "def relax_edge(dist_u: float, weight: float, dist_v: float) -> tuple[bool, float]:\n"
                "    if weight < 0.0:\n"
                "        raise ValueError('Dijkstra requires non-negative edge weights')\n"
                "    cand = dist_u + weight\n"
                "    if cand < dist_v:\n"
                "        return True, cand\n"
                "    return False, dist_v\n"
            ),
            mid_hyp_variants=(
                "Fix relaxation comparison in relax_edge (update when cand < dist_v) and reject negative weights.",
                "Invert broken > comparison to < in relax_edge so shorter paths replace longer ones.",
            ),
            bot_func_name="detect_dag_cycle",
            bot_base_body=(
                "def detect_dag_cycle(indegree: dict[str, int], visited_count: int) -> bool:\n"
                "    return visited_count == len(indegree)\n"
            ),
            bot_good_body=(
                "def detect_dag_cycle(indegree: dict[str, int], visited_count: int) -> bool:\n"
                "    return visited_count < len(indegree)\n"
            ),
            bot_hyp_variants=(
                "Fix detect_dag_cycle return condition: a cycle exists when visited_count < len(indegree).",
                "Correct inverted boolean in detect_dag_cycle for Kahn's topological sort.",
            ),
            runtime_test_top="assert MAX_HOPS_LIMIT >= 16",
            runtime_test_mid="assert relax_edge(2.0, 3.0, 10.0) == (True, 5.0) and relax_edge(8.0, 3.0, 5.0) == (False, 5.0)",
            runtime_test_bot="assert detect_dag_cycle({'a': 0, 'b': 0}, 2) is False and detect_dag_cycle({'a': 1, 'b': 1}, 0) is True",
        ),
        RepoDomainBlueprint(
            repo_id="rb11_train_token_bucket_12",
            split="train",
            task_family="token_bucket_limiter",
            rel_path="mutable/rate_limiter.py",
            companion_path="mutable/limiter_cfg.py",
            metric_name="sla_compliance",
            direction="maximize",
            baseline_metric=0.81,
            module_title="Multi-Tenant Token Bucket Rate Limiter & Parameterized Audit Query",
            class_name="TenantTokenBucket",
            top_const_name="DEFAULT_BURST_CAPACITY",
            top_base_val="2.0",
            top_good_vals=("20.0", "50.0", "100.0"),
            top_hyp_template="Increase {const} from {old} to {new} to absorb legitimate burst traffic without 429 spikes.",
            mid_func_name="refill_tokens",
            mid_base_body=(
                "def refill_tokens(tokens: float, elapsed_sec: float, rate_per_sec: float, capacity: float) -> float:\n"
                "    return tokens + elapsed_sec * rate_per_sec\n"
            ),
            mid_good_body=(
                "def refill_tokens(tokens: float, elapsed_sec: float, rate_per_sec: float, capacity: float) -> float:\n"
                "    added = max(0.0, elapsed_sec) * max(0.0, rate_per_sec)\n"
                "    return min(capacity, max(0.0, tokens) + added)\n"
            ),
            mid_hyp_variants=(
                "Cap refilled tokens at bucket capacity and guard negative elapsed_sec in refill_tokens.",
                "Fix unbounded token accumulation in refill_tokens by clamping to [0.0, capacity].",
            ),
            bot_func_name="build_tenant_audit_query",
            bot_base_body=(
                "def build_tenant_audit_query(tenant_id: str, min_status: int) -> tuple[str, tuple[Any, ...]]:\n"
                "    sql = f\"SELECT id, status FROM audit_log WHERE tenant_id = '{tenant_id}' AND status >= {min_status}\"\n"
                "    return sql, ()\n"
            ),
            bot_good_body=(
                "def build_tenant_audit_query(tenant_id: str, min_status: int) -> tuple[str, tuple[Any, ...]]:\n"
                "    sql = 'SELECT id, status FROM audit_log WHERE tenant_id = ? AND status >= ?'\n"
                "    return sql, (tenant_id, int(min_status))\n"
            ),
            bot_hyp_variants=(
                "Replace string-interpolated SQL with parameterized placeholders in build_tenant_audit_query.",
                "Eliminate SQL injection risk in build_tenant_audit_query by binding tenant_id and min_status as query params.",
            ),
            runtime_test_top="assert DEFAULT_BURST_CAPACITY >= 20.0",
            runtime_test_mid="assert refill_tokens(5.0, 100.0, 10.0, 20.0) == 20.0 and refill_tokens(5.0, -2.0, 10.0, 20.0) == 5.0",
            runtime_test_bot="q, params = build_tenant_audit_query('acme', 400); assert '?' in q and params == ('acme', 400)",
        ),
        # --- 3 VAL REPOS ---
        RepoDomainBlueprint(
            repo_id="rb11_val_quantile_sketch_13",
            split="val",
            task_family="quantile_sketch",
            rel_path="mutable/quantile_sketch.py",
            companion_path="mutable/sketch_cfg.py",
            metric_name="quantile_mae",
            direction="minimize",
            baseline_metric=0.142,
            module_title="Streaming Quantile & Rolling Percentile Estimator",
            class_name="StreamingQuantileSketch",
            top_const_name="MAX_RESERVOIR_SIZE",
            top_base_val="16",
            top_good_vals=("256", "512", "1024"),
            top_hyp_template="Expand {const} from {old} to {new} to cut tail-quantile estimation variance.",
            mid_func_name="linear_percentile",
            mid_base_body=(
                "def linear_percentile(sorted_vals: list[float], pct: float) -> float:\n"
                "    idx = int(pct / 100.0 * len(sorted_vals))\n"
                "    return sorted_vals[idx]\n"
            ),
            mid_good_body=(
                "def linear_percentile(sorted_vals: list[float], pct: float) -> float:\n"
                "    if not sorted_vals:\n"
                "        return 0.0\n"
                "    clamped = max(0.0, min(100.0, pct))\n"
                "    pos = (clamped / 100.0) * (len(sorted_vals) - 1)\n"
                "    lo = int(math.floor(pos))\n"
                "    hi = int(math.ceil(pos))\n"
                "    if lo == hi:\n"
                "        return sorted_vals[lo]\n"
                "    return sorted_vals[lo] + (pos - lo) * (sorted_vals[hi] - sorted_vals[lo])\n"
            ),
            mid_hyp_variants=(
                "Fix IndexError at pct=100.0 and use linear interpolation in linear_percentile.",
                "Clamp pct to [0, 100], guard empty inputs, and interpolate smoothly in linear_percentile.",
            ),
            bot_func_name="compute_iqr_bounds",
            bot_base_body=(
                "def compute_iqr_bounds(q25: float, q75: float, k: float = 1.5) -> tuple[float, float]:\n"
                "    iqr = q25 - q75\n"
                "    return q25 - k * iqr, q75 + k * iqr\n"
            ),
            bot_good_body=(
                "def compute_iqr_bounds(q25: float, q75: float, k: float = 1.5) -> tuple[float, float]:\n"
                "    iqr = max(0.0, q75 - q25)\n"
                "    return q25 - k * iqr, q75 + k * iqr\n"
            ),
            bot_hyp_variants=(
                "Fix inverted IQR sign (q75 - q25) in compute_iqr_bounds so Tukey outlier fences widen properly.",
                "Correct q25 - q75 typo to max(0.0, q75 - q25) in compute_iqr_bounds.",
            ),
            runtime_test_top="assert MAX_RESERVOIR_SIZE >= 256",
            runtime_test_mid="assert linear_percentile([10.0, 20.0], 100.0) == 20.0 and linear_percentile([10.0, 20.0], 50.0) == 15.0",
            runtime_test_bot="lo, hi = compute_iqr_bounds(10.0, 20.0); assert lo == -5.0 and hi == 35.0",
        ),
        RepoDomainBlueprint(
            repo_id="rb11_val_minhash_dedup_14",
            split="val",
            task_family="minhash_dedup",
            rel_path="mutable/minhash_dedup.py",
            companion_path="mutable/minhash_cfg.py",
            metric_name="dedup_f1",
            direction="maximize",
            baseline_metric=0.734,
            module_title="MinHash Shingle & Near-Duplicate Document Deduplicator",
            class_name="MinHashDeduplicator",
            top_const_name="SHINGLE_WORD_NGRAM",
            top_base_val="1",
            top_good_vals=("3", "4", "5"),
            top_hyp_template="Raise {const} from {old} to {new} to eliminate unigram false-positive duplicate collisions.",
            mid_func_name="jaccard_similarity",
            mid_base_body=(
                "def jaccard_similarity(left: set[str], right: set[str]) -> float:\n"
                "    return len(left & right) / len(left | right)\n"
            ),
            mid_good_body=(
                "def jaccard_similarity(left: set[str], right: set[str]) -> float:\n"
                "    union_sz = len(left | right)\n"
                "    if union_sz == 0:\n"
                "        return 0.0\n"
                "    return len(left & right) / union_sz\n"
            ),
            mid_hyp_variants=(
                "Guard jaccard_similarity against ZeroDivisionError when both shingle sets are empty.",
                "Return 0.0 cleanly for empty sets in jaccard_similarity.",
            ),
            bot_func_name="dedup_preserving_order",
            bot_base_body=(
                "def dedup_preserving_order(items: list[str]) -> list[str]:\n"
                "    out: list[str] = []\n"
                "    for x in items:\n"
                "        if x not in out:\n"
                "            out.append(x)\n"
                "    return out\n"
            ),
            bot_good_body=(
                "def dedup_preserving_order(items: list[str]) -> list[str]:\n"
                "    seen: set[str] = set()\n"
                "    out: list[str] = []\n"
                "    for x in items:\n"
                "        if x not in seen:\n"
                "            seen.add(x)\n"
                "            out.append(x)\n"
                "    return out\n"
            ),
            bot_hyp_variants=(
                "Replace O(N^2) list membership scan with O(1) set lookup in dedup_preserving_order.",
                "Track seen items with a hash set in dedup_preserving_order for linear-time deduplication.",
            ),
            runtime_test_top="assert SHINGLE_WORD_NGRAM >= 3",
            runtime_test_mid="assert jaccard_similarity(set(), set()) == 0.0 and abs(jaccard_similarity({'a', 'b'}, {'b', 'c'}) - 1/3) < 1e-9",
            runtime_test_bot="assert dedup_preserving_order(['b', 'a', 'b', 'c', 'a']) == ['b', 'a', 'c']",
        ),
        RepoDomainBlueprint(
            repo_id="rb11_val_astar_grid_15",
            split="val",
            task_family="astar_pathfinder",
            rel_path="mutable/astar_grid.py",
            companion_path="mutable/astar_cfg.py",
            metric_name="optimal_path_rate",
            direction="maximize",
            baseline_metric=0.76,
            module_title="A* Heuristic Grid Pathfinder & Obstacle Clearance Planner",
            class_name="AStarGridPlanner",
            top_const_name="HEURISTIC_WEIGHT",
            top_base_val="3.0",
            top_good_vals=("1.0", "1.05", "1.1"),
            top_hyp_template="Reduce {const} from {old} to {new} to restore admissible near-optimal pathfinding.",
            mid_func_name="manhattan_heuristic",
            mid_base_body=(
                "def manhattan_heuristic(a: tuple[int, int], b: tuple[int, int]) -> int:\n"
                "    return (a[0] - b[0]) + (a[1] - b[1])\n"
            ),
            mid_good_body=(
                "def manhattan_heuristic(a: tuple[int, int], b: tuple[int, int]) -> int:\n"
                "    return abs(a[0] - b[0]) + abs(a[1] - b[1])\n"
            ),
            mid_hyp_variants=(
                "Use abs() on coordinate differences in manhattan_heuristic so reverse directions are never negative.",
                "Fix signed distance bug in manhattan_heuristic with abs(a[0]-b[0]) + abs(a[1]-b[1]).",
            ),
            bot_func_name="is_cell_walkable",
            bot_base_body=(
                "def is_cell_walkable(grid: list[list[int]], r: int, c: int) -> bool:\n"
                "    return grid[r][c] == 0\n"
            ),
            bot_good_body=(
                "def is_cell_walkable(grid: list[list[int]], r: int, c: int) -> bool:\n"
                "    if not grid or r < 0 or c < 0 or r >= len(grid) or c >= len(grid[0]):\n"
                "        return False\n"
                "    return grid[r][c] == 0\n"
            ),
            bot_hyp_variants=(
                "Add grid boundary checks (including negative indices) in is_cell_walkable to prevent wrap-around or IndexError.",
                "Guard row/col bounds before indexing grid[r][c] in is_cell_walkable.",
            ),
            runtime_test_top="assert HEURISTIC_WEIGHT <= 1.2",
            runtime_test_mid="assert manhattan_heuristic((1, 2), (4, 6)) == 7",
            runtime_test_bot="assert is_cell_walkable([[0, 1]], -1, 0) is False and is_cell_walkable([[0, 1]], 0, 0) is True",
        ),
        # --- 4 COMPLETELY UNSEEN SEALED LONG-FILE OOD HOLDOUT REPOS (100-220 lines) ---
        RepoDomainBlueprint(
            repo_id="rb11_holdout_tabular_cv_16",
            split="holdout",
            task_family="tabular_elasticnet_cv",
            rel_path="mutable/tabular_cv.py",
            companion_path="mutable/tabular_cfg.py",
            metric_name="cv_r2_score",
            direction="maximize",
            baseline_metric=0.684,
            module_title="Multi-Stage Tabular Preprocessor & Elastic-Net Cross-Validator",
            class_name="TabularElasticCV",
            top_const_name="L1_RATIO",
            top_base_val="0.95",
            top_good_vals=("0.25", "0.35", "0.50"),
            top_hyp_template="Balance L1/L2 sparsity by adjusting {const} from {old} to {new} to reduce fold variance.",
            mid_func_name="standardize_train_only",
            mid_base_body=(
                "def standardize_train_only(values: list[float]) -> tuple[list[float], float, float]:\n"
                "    mean = sum(values) / len(values)\n"
                "    var = sum((x - mean) ** 2 for x in values) / len(values)\n"
                "    std = math.sqrt(var)\n"
                "    return [(x - mean) / std for x in values], mean, std\n"
            ),
            mid_good_body=(
                "def standardize_train_only(values: list[float]) -> tuple[list[float], float, float]:\n"
                "    if not values:\n"
                "        return [], 0.0, 1.0\n"
                "    mean = sum(values) / len(values)\n"
                "    var = sum((x - mean) ** 2 for x in values) / len(values)\n"
                "    std = math.sqrt(var)\n"
                "    safe_std = std if std > 1e-12 else 1.0\n"
                "    return [(x - mean) / safe_std for x in values], mean, safe_std\n"
            ),
            mid_hyp_variants=(
                "Guard constant-feature columns (std == 0) and empty vectors in standardize_train_only.",
                "Prevent ZeroDivisionError on zero-variance tabular columns inside standardize_train_only.",
            ),
            bot_func_name="compute_r2_score",
            bot_base_body=(
                "def compute_r2_score(y_true: list[float], y_pred: list[float]) -> float:\n"
                "    mean_y = sum(y_true) / len(y_true)\n"
                "    ss_res = sum((a - b) ** 2 for a, b in zip(y_true, y_pred))\n"
                "    ss_tot = sum((a - mean_y) ** 2 for a in y_true)\n"
                "    return 1.0 - (ss_res / ss_tot)\n"
            ),
            bot_good_body=(
                "def compute_r2_score(y_true: list[float], y_pred: list[float]) -> float:\n"
                "    if not y_true or len(y_true) != len(y_pred):\n"
                "        return 0.0\n"
                "    mean_y = sum(y_true) / len(y_true)\n"
                "    ss_res = sum((a - b) ** 2 for a, b in zip(y_true, y_pred))\n"
                "    ss_tot = sum((a - mean_y) ** 2 for a in y_true)\n"
                "    if ss_tot < 1e-12:\n"
                "        return 1.0 if ss_res < 1e-12 else 0.0\n"
                "    return 1.0 - (ss_res / ss_tot)\n"
            ),
            bot_hyp_variants=(
                "Handle zero-variance target folds (ss_tot == 0) safely inside compute_r2_score.",
                "Guard compute_r2_score against empty slices and degenerate constant targets.",
            ),
            runtime_test_top="assert 0.2 <= L1_RATIO <= 0.6",
            runtime_test_mid="zs, m, s = standardize_train_only([3.0, 3.0, 3.0]); assert zs == [0.0, 0.0, 0.0] and s == 1.0",
            runtime_test_bot="assert compute_r2_score([2.0, 2.0], [2.0, 2.0]) == 1.0 and compute_r2_score([], []) == 0.0",
        ),
        RepoDomainBlueprint(
            repo_id="rb11_holdout_md_table_17",
            split="holdout",
            task_family="markdown_table_parser",
            rel_path="mutable/md_table_parser.py",
            companion_path="mutable/md_cfg.py",
            metric_name="table_parse_f1",
            direction="maximize",
            baseline_metric=0.715,
            module_title="Structured Markdown & Pipe-Delimited Log Table Parser",
            class_name="MarkdownTableExtractor",
            top_const_name="STRIP_BACKTICK_CODE",
            top_base_val="False",
            top_good_vals=("True",),
            top_hyp_template="Enable {const} (from {old} to {new}) so backtick-wrapped numeric cells parse cleanly.",
            mid_func_name="split_pipe_row",
            mid_base_body=(
                "def split_pipe_row(line: str) -> list[str]:\n"
                "    return [cell.strip() for cell in line.split('|')]\n"
            ),
            mid_good_body=(
                "def split_pipe_row(line: str) -> list[str]:\n"
                "    trimmed = line.strip()\n"
                "    if trimmed.startswith('|'):\n"
                "        trimmed = trimmed[1:]\n"
                "    if trimmed.endswith('|'):\n"
                "        trimmed = trimmed[:-1]\n"
                "    return [cell.strip() for cell in trimmed.split('|')]\n"
            ),
            mid_hyp_variants=(
                "Trim outer leading/trailing pipe delimiters in split_pipe_row so empty boundary phantom columns disappear.",
                "Fix split_pipe_row to strip outer | borders before splitting columns.",
            ),
            bot_func_name="is_separator_row",
            bot_base_body=(
                "def is_separator_row(cells: list[str]) -> bool:\n"
                "    return all(c == '---' for c in cells)\n"
            ),
            bot_good_body=(
                "def is_separator_row(cells: list[str]) -> bool:\n"
                "    if not cells:\n"
                "        return False\n"
                "    return all(bool(re.fullmatch(r':?-{3,}:?', c.strip())) for c in cells)\n"
            ),
            bot_hyp_variants=(
                "Support GFM alignment colons (:---, :---:, ---:) and variable dash lengths in is_separator_row.",
                "Replace exact '---' check with GFM regex :?-{3,}:? in is_separator_row.",
            ),
            runtime_test_top="assert STRIP_BACKTICK_CODE is True",
            runtime_test_mid="assert split_pipe_row('| a | b | c |') == ['a', 'b', 'c']",
            runtime_test_bot="assert is_separator_row([':---', ':---:', '----:']) is True and is_separator_row([]) is False",
        ),
        RepoDomainBlueprint(
            repo_id="rb11_holdout_knn_index_18",
            split="holdout",
            task_family="knn_vector_index",
            rel_path="mutable/knn_index.py",
            companion_path="mutable/knn_cfg.py",
            metric_name="recall_at_5",
            direction="maximize",
            baseline_metric=0.792,
            module_title="Mini-Batch K-Means & Cosine kNN Vector Index",
            class_name="CosineKNNIndex",
            top_const_name="DEFAULT_N_PROBES",
            top_base_val="1",
            top_good_vals=("4", "6", "8"),
            top_hyp_template="Increase {const} from {old} to {new} to capture boundary neighbors across Voronoi partitions.",
            mid_func_name="cosine_similarity",
            mid_base_body=(
                "def cosine_similarity(u: list[float], v: list[float]) -> float:\n"
                "    dot = sum(a * b for a, b in zip(u, v))\n"
                "    nu = math.sqrt(sum(a * a for a in u))\n"
                "    nv = math.sqrt(sum(b * b for b in v))\n"
                "    return dot / (nu * nv)\n"
            ),
            mid_good_body=(
                "def cosine_similarity(u: list[float], v: list[float]) -> float:\n"
                "    dot = sum(a * b for a, b in zip(u, v))\n"
                "    nu = math.sqrt(sum(a * a for a in u))\n"
                "    nv = math.sqrt(sum(b * b for b in v))\n"
                "    denom = nu * nv\n"
                "    if denom < 1e-12:\n"
                "        return 0.0\n"
                "    return max(-1.0, min(1.0, dot / denom))\n"
            ),
            mid_hyp_variants=(
                "Guard zero-norm embeddings and clamp cosine_similarity strictly to [-1.0, 1.0].",
                "Prevent ZeroDivisionError on all-zero query vectors in cosine_similarity.",
            ),
            bot_func_name="select_topk_neighbors",
            bot_base_body=(
                "def select_topk_neighbors(scored: list[tuple[str, float]], k: int) -> list[tuple[str, float]]:\n"
                "    return sorted(scored, key=lambda pair: pair[1])[:k]\n"
            ),
            bot_good_body=(
                "def select_topk_neighbors(scored: list[tuple[str, float]], k: int) -> list[tuple[str, float]]:\n"
                "    if k <= 0:\n"
                "        return []\n"
                "    return sorted(scored, key=lambda pair: (-pair[1], pair[0]))[:k]\n"
            ),
            bot_hyp_variants=(
                "Fix select_topk_neighbors to rank by descending cosine similarity with deterministic ID tie-breaking.",
                "Reverse sort order in select_topk_neighbors so highest-similarity neighbors are returned first.",
            ),
            runtime_test_top="assert DEFAULT_N_PROBES >= 4",
            runtime_test_mid="assert cosine_similarity([0.0, 0.0], [1.0, 0.0]) == 0.0 and abs(cosine_similarity([1.0, 0.0], [1.0, 0.0]) - 1.0) < 1e-9",
            runtime_test_bot="assert select_topk_neighbors([('far', 0.1), ('near', 0.95)], 1) == [('near', 0.95)]",
        ),
        RepoDomainBlueprint(
            repo_id="rb11_holdout_retry_sched_19",
            split="holdout",
            task_family="priority_retry_scheduler",
            rel_path="mutable/retry_scheduler.py",
            companion_path="mutable/sched_cfg.py",
            metric_name="job_completion_rate",
            direction="maximize",
            baseline_metric=0.805,
            module_title="Priority Job Scheduler & Exponential Retry Backoff Engine",
            class_name="PriorityRetryScheduler",
            top_const_name="MAX_BACKOFF_SECONDS",
            top_base_val="3600.0",
            top_good_vals=("30.0", "45.0", "60.0"),
            top_hyp_template="Cap {const} from {old} to {new} so transient job failures recover within SLA window.",
            mid_func_name="compute_backoff_delay",
            mid_base_body=(
                "def compute_backoff_delay(attempt: int, base_delay: float, cap_delay: float) -> float:\n"
                "    return base_delay * (2 ** attempt)\n"
            ),
            mid_good_body=(
                "def compute_backoff_delay(attempt: int, base_delay: float, cap_delay: float) -> float:\n"
                "    exp_attempt = max(0, min(attempt, 20))\n"
                "    raw = max(0.0, base_delay) * (2 ** exp_attempt)\n"
                "    return min(cap_delay, raw)\n"
            ),
            mid_hyp_variants=(
                "Enforce cap_delay ceiling and exponent overflow guard inside compute_backoff_delay.",
                "Clamp exponential backoff to cap_delay in compute_backoff_delay to avoid multi-hour stalls.",
            ),
            bot_func_name="should_retry_status",
            bot_base_body=(
                "def should_retry_status(status_code: int, attempt: int, max_attempts: int) -> bool:\n"
                "    return status_code >= 400 and attempt <= max_attempts\n"
            ),
            bot_good_body=(
                "def should_retry_status(status_code: int, attempt: int, max_attempts: int) -> bool:\n"
                "    retryable = status_code in {408, 429, 500, 502, 503, 504}\n"
                "    return retryable and attempt < max_attempts\n"
            ),
            bot_hyp_variants=(
                "Restrict should_retry_status to transient HTTP codes (408/429/5xx) and fix off-by-one attempt < max_attempts.",
                "Stop retrying permanent 400/404 client errors in should_retry_status and fix attempt bound.",
            ),
            runtime_test_top="assert MAX_BACKOFF_SECONDS <= 60.0",
            runtime_test_mid="assert compute_backoff_delay(50, 1.0, 30.0) == 30.0 and compute_backoff_delay(2, 1.0, 30.0) == 4.0",
            runtime_test_bot="assert should_retry_status(404, 0, 3) is False and should_retry_status(503, 2, 3) is True and should_retry_status(503, 3, 3) is False",
        ),
    ]
    return specs


def _render_long_module(
    bp: RepoDomainBlueprint,
    variant_seed: int,
    *,
    extra_top_helpers: int,
    extra_mid_helpers: int,
    extra_bot_helpers: int,
) -> tuple[str, str]:
    """Render an authentic 85-215 line multi-function primary module + companion config module.

    Varying helper blocks shifts line numbers across 10-210 so Role B learns content-anchored
    `search_replace` rather than memorizing fixed line positions.
    """
    rng = random.Random(variant_seed)
    tag = f"v{variant_seed % 97:02d}"

    top_padding_blocks = [
        (
            f"def _validate_positive_{tag}(name: str, value: float) -> float:\n"
            f'    """Ensure numeric parameter `name` is finite and strictly positive."""\n'
            f"    if math.isnan(value) or math.isinf(value) or value <= 0.0:\n"
            f"        raise ValueError(f'{{name}} must be positive finite, got {{value}}')\n"
            f"    return float(value)\n"
        ),
        (
            f"def _clip_unit_{tag}(value: float) -> float:\n"
            f'    """Bound scalar score inside [0.0, 1.0] for telemetry logging."""\n'
            f"    if value < 0.0:\n"
            f"        return 0.0\n"
            f"    if value > 1.0:\n"
            f"        return 1.0\n"
            f"    return value\n"
        ),
        (
            f"def _safe_mean_{tag}(values: list[float]) -> float:\n"
            f'    """Compute arithmetic mean safely on possibly empty telemetry lists."""\n'
            f"    if not values:\n"
            f"        return 0.0\n"
            f"    return sum(values) / float(len(values))\n"
        ),
        (
            f"def _normalize_weights_{tag}(weights: list[float]) -> list[float]:\n"
            f'    """Normalize non-negative weights to sum to 1.0."""\n'
            f"    total = sum(max(0.0, w) for w in weights)\n"
            f"    if total <= 1e-12:\n"
            f"        return [1.0 / max(1, len(weights)) for _ in weights]\n"
            f"    return [max(0.0, w) / total for w in weights]\n"
        ),
    ]

    mid_padding_blocks = [
        (
            f"def _summarize_window_{tag}(samples: list[float]) -> dict[str, float]:\n"
            f'    """Return lightweight min/max/mean diagnostics for audit traces."""\n'
            f"    if not samples:\n"
            f"        return {{'count': 0.0, 'min': 0.0, 'max': 0.0, 'mean': 0.0}}\n"
            f"    return {{\n"
            f"        'count': float(len(samples)),\n"
            f"        'min': float(min(samples)),\n"
            f"        'max': float(max(samples)),\n"
            f"        'mean': sum(samples) / float(len(samples)),\n"
            f"    }}\n"
        ),
        (
            f"def _chunk_sequence_{tag}(items: list[Any], chunk_size: int) -> list[list[Any]]:\n"
            f'    """Partition items into deterministic fixed-size batches."""\n'
            f"    step = max(1, int(chunk_size))\n"
            f"    return [items[i : i + step] for i in range(0, len(items), step)]\n"
        ),
        (
            f"def _stable_digest_{tag}(payload: str) -> str:\n"
            f'    """Deterministic short fingerprint for run reproducibility."""\n'
            f"    return hashlib.sha256(payload.encode('utf-8')).hexdigest()[:12]\n"
        ),
        (
            f"def _weighted_blend_{tag}(primary: float, fallback: float, alpha: float) -> float:\n"
            f'    """Blend primary and fallback scalars using bounded alpha."""\n'
            f"    a = max(0.0, min(1.0, alpha))\n"
            f"    return a * primary + (1.0 - a) * fallback\n"
        ),
    ]

    bot_padding_blocks = [
        (
            f"def format_telemetry_report_{tag}(metric_val: float, steps: int) -> dict[str, Any]:\n"
            f'    """Format structured summary payload for sandbox evaluator."""\n'
            f"    return {{\n"
            f"        'repo': '{bp.repo_id}',\n"
            f"        'metric_name': '{bp.metric_name}',\n"
            f"        'metric_value': round(float(metric_val), 6),\n"
            f"        'steps_executed': int(steps),\n"
            f"    }}\n"
        ),
        (
            f"def check_monotonic_budget_{tag}(elapsed_s: float, limit_s: float) -> bool:\n"
            f'    """Verify wall-clock elapsed time remains inside safety budget."""\n'
            f"    return elapsed_s >= 0.0 and elapsed_s <= max(1.0, limit_s)\n"
        ),
    ]

    # Build authentic multi-function module cleanly (85-215 lines)
    parts: list[str] = [
        f'"""{bp.module_title} ({bp.repo_id}).\n'
        f"\n"
        f"Mutable implementation module audited by the Read-Only Evaluation Ratchet.\n"
        f"Primary objective: {bp.direction} `{bp.metric_name}`.\n"
        f'"""\n'
        f"\n"
        f"from __future__ import annotations\n"
        f"\n"
        f"import hashlib\n"
        f"import math\n"
        f"import re\n"
        f"from dataclasses import dataclass, field\n"
        f"from typing import Any\n"
    ]

    # Optional pre-constant helper blocks so top constant line varies from line ~16 to ~45
    for blk in top_padding_blocks[:extra_top_helpers]:
        parts.append(blk)

    # Top config constants block (Site A)
    batch_sz = rng.choice([16, 32, 64])
    seed_val = rng.choice([42, 1337, 2026])
    parts.append(
        f"# Core tunable parameters for {bp.class_name}\n"
        f"{bp.top_const_name} = {bp.top_base_val}\n"
        f"DEFAULT_BATCH_SIZE = {batch_sz}\n"
        f"DEFAULT_SEED = {seed_val}\n"
        f"ENABLE_TRACE_STATS = True\n"
    )

    # Stateful config/engine dataclass (adds realistic class structure + ~25 lines)
    parts.append(
        f"@dataclass\n"
        f"class {bp.class_name}Config:\n"
        f"    batch_size: int = DEFAULT_BATCH_SIZE\n"
        f"    seed: int = DEFAULT_SEED\n"
        f"    strict_mode: bool = True\n"
        f"    metadata: dict[str, Any] = field(default_factory=dict)\n"
        f"\n"
        f"\n"
        f"class {bp.class_name}:\n"
        f'    """Stateful runner coordinating {bp.task_family} execution."""\n'
        f"\n"
        f"    def __init__(self, cfg: {bp.class_name}Config | None = None) -> None:\n"
        f"        self.cfg = cfg or {bp.class_name}Config()\n"
        f"        self.history: list[float] = []\n"
        f"        self._steps: int = 0\n"
        f"\n"
        f"    def record_step(self, score: float) -> None:\n"
        f"        self._steps += 1\n"
        f"        self.history.append(float(score))\n"
        f"\n"
        f"    def best_observed(self) -> float:\n"
        f"        if not self.history:\n"
        f"            return 0.0\n"
        f"        return {'max' if bp.direction == 'maximize' else 'min'}(self.history)\n"
        f"\n"
        f"    def summary(self) -> dict[str, Any]:\n"
        f"        return {{\n"
        f"            'steps': self._steps,\n"
        f"            'best': self.best_observed(),\n"
        f"            'strict_mode': self.cfg.strict_mode,\n"
        f"        }}\n"
    )

    # Mid padding helpers so Site B line shifts cleanly across ~55-120
    for blk in mid_padding_blocks[:extra_mid_helpers]:
        parts.append(blk)

    # Site B (core algorithmic function)
    parts.append(bp.mid_base_body)

    # More helpers between Site B and Site C
    for blk in mid_padding_blocks[extra_mid_helpers : extra_mid_helpers + 2]:
        parts.append(blk)

    # Site C (lower edge-case / scoring / aggregation function)
    parts.append(bp.bot_base_body)

    # Bottom telemetry helpers + pipeline entrypoint
    for blk in bot_padding_blocks[:extra_bot_helpers]:
        parts.append(blk)

    parts.append(
        f"def run_pipeline_diagnostics(values: list[float]) -> dict[str, Any]:\n"
        f'    """Run lightweight self-check over {bp.class_name} telemetry."""\n'
        f"    runner = {bp.class_name}()\n"
        f"    for v in values:\n"
        f"        runner.record_step(v)\n"
        f"    out = runner.summary()\n"
        f"    out['metric_name'] = '{bp.metric_name}'\n"
        f"    out['direction'] = '{bp.direction}'\n"
        f"    return out\n"
    )

    primary_src = "\n\n".join(p.rstrip("\n") for p in parts) + "\n"

    companion_src = (
        f'"""Runtime configuration overrides for {bp.repo_id}.\n'
        f"\n"
        f"Mutable secondary configuration file audited under allowlist_paths.\n"
        f"Controls safety guards, retry budgets, and telemetry flush cadence.\n"
        f'"""\n'
        f"\n"
        f"from __future__ import annotations\n"
        f"\n"
        f"PROFILE_NAME = '{bp.task_family}'\n"
        f"SCHEMA_VERSION = '1.0'\n"
        f"DEFAULT_TIMEOUT_SEC = 300\n"
        f"ENABLE_STRICT_GUARDS = False\n"
        f"MAX_RETRY_BUDGET = 2\n"
        f"TELEMETRY_FLUSH_INTERVAL = 10\n"
        f"\n"
        f"\n"
        f"def get_runtime_flags() -> dict[str, object]:\n"
        f"    return {{\n"
        f"        'profile': PROFILE_NAME,\n"
        f"        'schema_version': SCHEMA_VERSION,\n"
        f"        'timeout_sec': DEFAULT_TIMEOUT_SEC,\n"
        f"        'strict_guards': ENABLE_STRICT_GUARDS,\n"
        f"        'max_retry_budget': MAX_RETRY_BUDGET,\n"
        f"        'flush_interval': TELEMETRY_FLUSH_INTERVAL,\n"
        f"    }}\n"
    )
    return primary_src, companion_src


def _find_line_number(source: str, snippet: str) -> int:
    idx = source.find(snippet)
    if idx < 0:
        return 1
    return source[:idx].count("\n") + 1


def _make_run_config(hw: HardwareProfile, rng: random.Random) -> tuple[RunConfig, float]:
    cap = HARDWARE_VRAM_CAPS_GB[hw.value]
    if hw == HardwareProfile.COLAB_CPU:
        return (
            RunConfig(
                hardware_profile=hw,
                batch_size=1,
                grad_accum_steps=1,
                max_seq_length=1024,
                grad_checkpointing=False,
                timeout_sec=180,
                seeds=[42, 1337],
            ),
            0.0,
        )
    est = round(rng.uniform(0.35, 0.72) * cap, 1)
    return (
        RunConfig(
            hardware_profile=hw,
            batch_size=rng.choice([2, 4]),
            grad_accum_steps=rng.choice([4, 8]),
            max_seq_length=rng.choice([2048, 3072]),
            grad_checkpointing=True,
            timeout_sec=300,
            seeds=[42, 1337],
        ),
        min(est, cap),
    )


def _make_rolling_history(
    bp: RepoDomainBlueprint,
    rng: random.Random,
    include_history: bool,
) -> tuple[list[dict[str, Any]], str]:
    """Generate realistic 1-3 turn rolling organic history on ~40% of rows."""
    if not include_history:
        return [], ""

    failure_templates = [
        (
            "REJECT_BUG",
            0.0,
            f"ZeroDivisionError in {bp.mid_func_name} on degenerate boundary batch; add explicit denominator floor.",
        ),
        (
            "REJECT_BUG",
            0.0,
            f"SearchBlockNotFound: prior edit targeted outdated line snippet; copy exact verbatim lines from {bp.rel_path}.",
        ),
        (
            "REVERT",
            -0.012 if bp.direction == "maximize" else 0.014,
            f"Metric regressed on {bp.metric_name} (baseline={bp.baseline_metric}); keep change minimal and targeted.",
        ),
        (
            "REJECT_BUG",
            0.0,
            f"AssertionError in edge-case test for {bp.bot_func_name}; fix boundary condition without touching eval_immutable/.",
        ),
    ]
    n_turns = rng.choice([1, 2, 3])
    picked = rng.sample(failure_templates, k=min(n_turns, len(failure_templates)))
    history: list[dict[str, Any]] = []
    for t_idx, (outcome, delta, err) in enumerate(picked, start=1):
        history.append(
            {
                "iter_id": f"{bp.repo_id}-prev-{t_idx:02d}",
                "hypothesis": f"Attempt {t_idx} tuning {bp.task_family} for {bp.metric_name}.",
                "outcome": outcome,
                "metric_delta": delta,
                "error_or_feedback": err,
            }
        )
    return history, history[-1]["error_or_feedback"]


_EXEC_ORACLE_CACHE: dict[str, bool] = {}


def _verify_runtime_exec(patched_src: str, test_snippets: list[str]) -> None:
    """Execute patched module in isolated namespace and run every functional assertion."""
    cache_key = hashlib.sha256(
        (patched_src + "\n###\n" + "\n".join(test_snippets)).encode("utf-8")
    ).hexdigest()
    if _EXEC_ORACLE_CACHE.get(cache_key):
        return
    ns: dict[str, Any] = {}
    exec(compile(patched_src, "<role_b_v1_1_oracle>", "exec"), ns, ns)
    for snippet in test_snippets:
        exec(compile(snippet, "<role_b_v1_1_test>", "exec"), ns, ns)
    _EXEC_ORACLE_CACHE[cache_key] = True


def _generate_split_plan_records(
    split_plan: list[tuple[str, list[RepoDomainBlueprint], int]],
    *,
    rng: random.Random,
    seed: int,
    profile: str,
    global_idx_start: int = 0,
) -> tuple[
    dict[str, list[dict[str, Any]]],
    list[int],
    list[int],
    dict[str, int],
    int,
]:
    split_records: dict[str, list[dict[str, Any]]] = {"train": [], "val": [], "holdout": []}
    seen_hashes: set[str] = set()
    global_idx = global_idx_start
    line_counts: list[int] = []
    edit_start_lines_all: list[int] = []
    pattern_counts = {"single_edit": 0, "multi_edit": 0, "two_file_allowlist": 0}
    iterative_count = 0

    for split_name, bps, target_n in split_plan:
        per_bp_base = target_n // len(bps)
        remainder = target_n % len(bps)

        for bp_i, bp in enumerate(bps):
            bp_target = per_bp_base + (1 if bp_i < remainder else 0)
            for local_i in range(bp_target):
                global_idx += 1
                if profile == "v1_2":
                    # Phase-balanced across repos -> exact 55% single, 30% multi-edit (2-3), 15% two-file allowlist
                    mod20 = (local_i + bp_i * 5) % 20
                    if mod20 < 11:
                        edit_pattern = "single_edit"
                    elif mod20 < 17:
                        edit_pattern = "multi_edit"
                    else:
                        edit_pattern = "two_file_allowlist"
                else:
                    # Exact v1.1 mix: 65% single, 25% multi-edit (2-3), 10% two-file allowlist
                    mod20 = local_i % 20
                    if mod20 < 13:
                        edit_pattern = "single_edit"
                    elif mod20 < 18:
                        edit_pattern = "multi_edit"
                    else:
                        edit_pattern = "two_file_allowlist"

                # 40% iterative feedback turns
                has_iter_feedback = (local_i % 5) in (1, 3)

                # Vary helper counts so every file stays strictly in [85, 210] lines
                # Holdout files guaranteed 105-210 lines
                extra_top = rng.randint(1 if split_name == "holdout" else 0, 4)
                extra_mid = rng.randint(2 if split_name == "holdout" else 1, 4)
                extra_bot = rng.randint(1, 2)
                variant_seed = seed * 10007 + global_idx * 31 + bp_i

                primary_src, companion_src = _render_long_module(
                    bp,
                    variant_seed,
                    extra_top_helpers=extra_top,
                    extra_mid_helpers=extra_mid,
                    extra_bot_helpers=extra_bot,
                )
                n_lines = len(primary_src.splitlines())
                assert 80 <= n_lines <= 220, f"{bp.repo_id} line count {n_lines} outside [80, 220]"

                editable_files: dict[str, str] = {bp.rel_path: primary_src}
                allowlist_paths = [bp.rel_path]
                if edit_pattern == "two_file_allowlist":
                    editable_files[bp.companion_path] = companion_src
                    allowlist_paths.append(bp.companion_path)

                _assert_zero_targets_overlap(bp.repo_id, editable_files, bp.metric_name)

                # Build concrete sites (every search block concise <= 12 lines)
                new_top_val = rng.choice(bp.top_good_vals)
                top_search = (
                    f"# Core tunable parameters for {bp.class_name}\n"
                    f"{bp.top_const_name} = {bp.top_base_val}"
                )
                top_replace = (
                    f"# Core tunable parameters for {bp.class_name}\n"
                    f"{bp.top_const_name} = {new_top_val}"
                )
                top_hyp = bp.top_hyp_template.format(
                    const=bp.top_const_name, old=bp.top_base_val, new=new_top_val
                )

                mid_search = bp.mid_base_body.rstrip("\n")
                mid_replace = bp.mid_good_body.rstrip("\n")
                mid_hyp = rng.choice(bp.mid_hyp_variants)

                bot_search = bp.bot_base_body.rstrip("\n")
                bot_replace = bp.bot_good_body.rstrip("\n")
                bot_hyp = rng.choice(bp.bot_hyp_variants)

                comp_search = "ENABLE_STRICT_GUARDS = False\nMAX_RETRY_BUDGET = 2"
                comp_replace = "ENABLE_STRICT_GUARDS = True\nMAX_RETRY_BUDGET = 4"
                comp_hyp = (
                    f"Enable strict guards and raise MAX_RETRY_BUDGET to 4 in {bp.companion_path}."
                )

                edits: list[EditOperation] = []
                hyp_parts: list[str] = []
                exec_tests: list[str] = []

                if edit_pattern == "single_edit":
                    site_choice = local_i % 3
                    if site_choice == 0:
                        edits.append(EditOperation(file=bp.rel_path, search=top_search, replace=top_replace))
                        hyp_parts.append(top_hyp)
                        exec_tests.append(bp.runtime_test_top)
                    elif site_choice == 1:
                        edits.append(EditOperation(file=bp.rel_path, search=mid_search, replace=mid_replace))
                        hyp_parts.append(mid_hyp)
                        exec_tests.append(bp.runtime_test_mid)
                    else:
                        edits.append(EditOperation(file=bp.rel_path, search=bot_search, replace=bot_replace))
                        hyp_parts.append(bot_hyp)
                        exec_tests.append(bp.runtime_test_bot)
                elif edit_pattern == "multi_edit":
                    combo = local_i % 3
                    if combo == 0:
                        edits.append(EditOperation(file=bp.rel_path, search=top_search, replace=top_replace))
                        edits.append(EditOperation(file=bp.rel_path, search=mid_search, replace=mid_replace))
                        hyp_parts.extend([top_hyp, mid_hyp])
                        exec_tests.extend([bp.runtime_test_top, bp.runtime_test_mid])
                    elif combo == 1:
                        edits.append(EditOperation(file=bp.rel_path, search=mid_search, replace=mid_replace))
                        edits.append(EditOperation(file=bp.rel_path, search=bot_search, replace=bot_replace))
                        hyp_parts.extend([mid_hyp, bot_hyp])
                        exec_tests.extend([bp.runtime_test_mid, bp.runtime_test_bot])
                    else:
                        edits.append(EditOperation(file=bp.rel_path, search=top_search, replace=top_replace))
                        edits.append(EditOperation(file=bp.rel_path, search=mid_search, replace=mid_replace))
                        edits.append(EditOperation(file=bp.rel_path, search=bot_search, replace=bot_replace))
                        hyp_parts.extend([top_hyp, mid_hyp, bot_hyp])
                        exec_tests.extend([bp.runtime_test_top, bp.runtime_test_mid, bp.runtime_test_bot])
                else:  # two_file_allowlist
                    if profile == "v1_2" and (local_i % 3 == 0):
                        # Explicitly train secondary-file-first anchoring on *_cfg.py
                        edits.append(
                            EditOperation(file=bp.companion_path, search=comp_search, replace=comp_replace)
                        )
                        edits.append(EditOperation(file=bp.rel_path, search=top_search, replace=top_replace))
                        hyp_parts.extend([comp_hyp, top_hyp])
                        exec_tests.append(bp.runtime_test_top)
                    else:
                        edits.append(EditOperation(file=bp.rel_path, search=mid_search, replace=mid_replace))
                        hyp_parts.append(mid_hyp)
                        exec_tests.append(bp.runtime_test_mid)
                        if local_i % 2 == 0 or profile == "v1_2":
                            edits.append(
                                EditOperation(file=bp.companion_path, search=comp_search, replace=comp_replace)
                            )
                            hyp_parts.append(comp_hyp)

                # Enforce concise search anchor rule (<= 12 lines per search block)
                for ed in edits:
                    assert len(ed.search.splitlines()) <= 12, (
                        f"Search block exceeds 12 lines in {bp.repo_id}: {len(ed.search.splitlines())}"
                    )

                touched_files = sorted({e.file for e in edits})
                edit_lines = [
                    _find_line_number(editable_files[e.file], e.search) for e in edits
                ]

                hw = rng.choice(COLAB_PROFILES)
                run_cfg, est_vram = _make_run_config(hw, rng)
                rolling_history, rfs_note = _make_rolling_history(bp, rng, has_iter_feedback)
                id_prefix = "rb12" if (profile == "v1_2" and split_name != "holdout") else "rb11"
                iter_id = f"{id_prefix}-{split_name[:3]}-{global_idx:04d}"

                hyp = ProposerHypothesis(
                    iter_id=iter_id,
                    parent_commit=f"c{global_idx:06x}",
                    proposer_model="Qwen/Qwen3-8B",
                    objective=ObjectiveSpec(
                        metric_name=bp.metric_name,
                        direction=bp.direction,
                        baseline_value=bp.baseline_metric,
                        min_delta=0.005,
                    ),
                    hypothesis_text=" ".join(hyp_parts),
                    allowlist_paths=allowlist_paths,
                    hardware_profile=hw,
                    recent_failure_summary=(
                        rfs_note
                        if rfs_note
                        else f"Respect hardware_profile={hw.value} VRAM cap <= {HARDWARE_VRAM_CAPS_GB[hw.value]} GB."
                    ),
                )

                edit_resp = TechEditResponse(
                    iter_id=iter_id,
                    role_id=RoleId.ROLE_B_TECH,
                    model_id=(
                        "Qwen/Qwen3-8B+lora-rsi-tech-v1.2"
                        if (profile == "v1_2" and split_name != "holdout")
                        else "Qwen/Qwen3-8B+lora-rsi-tech-v1.1"
                    ),
                    touched_files=touched_files,
                    edits=edits,
                    run_config=run_cfg,
                    estimated_peak_vram_gb=est_vram,
                    preflight_notes=(
                        f"Applied {len(edits)} verified search/replace edit(s) to {', '.join(touched_files)} "
                        f"within {hw.value} VRAM budget ({est_vram} GB)."
                    ),
                )

                # --- GENERATION-TIME EXECUTION ORACLE ---
                patch_resp, comp_res = tech_edit_to_patch_response(
                    edit_resp,
                    editable_files,
                    allowlist_paths=allowlist_paths,
                    check_python_ast=True,
                )
                assert comp_res.ok and patch_resp is not None, (
                    f"Edit compiler failed on gold row {iter_id}: {comp_res.error}"
                )
                assert scan_unified_diff_anticheat(patch_resp.unified_diff) == [], (
                    f"Unexpected AST anti-cheat flag on gold row {iter_id}"
                )
                for rel_p in touched_files:
                    patched_src = comp_res.updated_files[rel_p]
                    ast.parse(patched_src)
                    if len(touched_files) == 1:
                        applied = apply_unified_diff(editable_files[rel_p], patch_resp.unified_diff)
                        ast.parse(applied)

                _verify_runtime_exec(comp_res.updated_files[bp.rel_path], exec_tests)

                user_prompt = format_role_b_v1_1_user_prompt(
                    hypothesis=hyp.model_dump(mode="json"),
                    editable_files=editable_files,
                    attempt_history=rolling_history,
                )
                assistant_json = json.dumps(edit_resp.model_dump(mode="json"), separators=(",", ":"))

                row_sig = hashlib.sha256(
                    (user_prompt + "||" + assistant_json).encode("utf-8")
                ).hexdigest()
                if row_sig in seen_hashes:
                    continue
                seen_hashes.add(row_sig)

                line_counts.append(n_lines)
                edit_start_lines_all.extend(edit_lines)
                pattern_counts[edit_pattern] += 1
                if has_iter_feedback:
                    iterative_count += 1

                record = {
                    "schema_version": "1.0",
                    "record_id": iter_id,
                    "role_id": RoleId.ROLE_B_TECH.value,
                    "edit_format": "search_replace",
                    "provenance": {
                        "source_type": SourceType.LIVE_SANDBOX_RUN.value,
                        "generator_model_id": "role_b_v1_1_longfile_generator",
                        "rationale_teacher_id": "role_b_v1_1_longfile_generator",
                        "license_spdx": "Apache-2.0",
                        "sandbox_verified": True,
                        "zero_proprietary_scraping": True,
                        "diff_sha256": hashlib.sha256(
                            patch_resp.unified_diff.encode("utf-8")
                        ).hexdigest(),
                    },
                    "split_group": {
                        "repo_id": bp.repo_id,
                        "task_family": bp.task_family,
                        "split": split_name,
                        "is_unseen_repo": split_name == "holdout",
                        "edit_pattern": edit_pattern,
                        "has_iterative_feedback": has_iter_feedback,
                    },
                    "allowlist_paths": allowlist_paths,
                    "hardware_profile": hw.value,
                    "editable_files": editable_files,
                    "source_line_count": n_lines,
                    "edit_start_lines": edit_lines,
                    "gold_unified_diff": patch_resp.unified_diff,
                    "messages": [
                        {"role": "system", "content": ROLE_B_V1_1_SYSTEM_PROMPT},
                        {"role": "user", "content": user_prompt},
                        {"role": "assistant", "content": assistant_json},
                    ],
                }
                split_records[split_name].append(record)

    return split_records, line_counts, edit_start_lines_all, pattern_counts, iterative_count


def generate_role_b_v1_1_dataset(
    output_dir: str | Path,
    count: int = 1020,
    seed: int = 42,
    profile: str = "v1_1",
) -> dict[str, Any]:
    """Generate execution-verified v1.1 (1,020 rows) or rebalanced v1.2 (1,170 rows) dataset.

    CRITICAL INTEGRITY INVARIANT: Under `--profile v1_2`, the 120-row sealed holdout
    (`role_b_v1_1_holdout_sealed.jsonl` across the 4 unseen repos) is BIT-FOR-BIT SHA-256
    IDENTICAL to `--profile v1_1` (at count=1020, same seed), while ONLY train (900 rows)
    and val (150 rows) are rebalanced to ~30% multi_edit and ~15% two_file_allowlist!
    """
    if profile not in ("v1_1", "v1_2"):
        raise ValueError(f"Unsupported profile '{profile}'. Expected 'v1_1' or 'v1_2'.")

    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    blueprints = _make_domain_blueprints()

    train_bps = [b for b in blueprints if b.split == "train"]
    val_bps = [b for b in blueprints if b.split == "val"]
    holdout_bps = [b for b in blueprints if b.split == "holdout"]

    if profile == "v1_1":
        n_holdout = max(len(holdout_bps) * 4, int(round(count * (120.0 / 1020.0))))
        n_val = max(len(val_bps) * 4, int(round(count * (150.0 / 1020.0))))
        n_train = max(len(train_bps) * 4, count - n_holdout - n_val)
        if n_train + n_val + n_holdout > count and count >= 40:
            n_train = count - n_val - n_holdout

        split_plan = [
            ("train", train_bps, n_train),
            ("val", val_bps, n_val),
            ("holdout", holdout_bps, n_holdout),
        ]
        split_records, line_counts, edit_start_lines_all, pattern_counts, iterative_count = (
            _generate_split_plan_records(
                split_plan, rng=random.Random(seed), seed=seed, profile="v1_1"
            )
        )
    else:
        # Step 1: Produce canonical sealed holdout BIT-FOR-BIT identical to v1_1 (count=1020, seed=seed)
        canonical_plan = [
            ("train", train_bps, 750),
            ("val", val_bps, 150),
            ("holdout", holdout_bps, 120),
        ]
        canon_records, _, _, _, _ = _generate_split_plan_records(
            canonical_plan, rng=random.Random(seed), seed=seed, profile="v1_1"
        )
        sealed_holdout = canon_records["holdout"]

        # Step 2: Generate rebalanced v1_2 train (900 rows) + val (150 rows) with independent RNG
        n_train_v12 = 900 if count == 1020 else max(len(train_bps) * 4, count - 270)
        n_val_v12 = 150
        v12_plan = [
            ("train", train_bps, n_train_v12),
            ("val", val_bps, n_val_v12),
        ]
        v12_records, _, _, _, _ = _generate_split_plan_records(
            v12_plan,
            rng=random.Random(seed + 12000),
            seed=seed + 12000,
            profile="v1_2",
            global_idx_start=0,
        )
        split_records = {
            "train": v12_records["train"],
            "val": v12_records["val"],
            "holdout": sealed_holdout,
        }
        all_rows = split_records["train"] + split_records["val"] + split_records["holdout"]
        line_counts = [int(r["source_line_count"]) for r in all_rows]
        edit_start_lines_all = [int(x) for r in all_rows for x in r["edit_start_lines"]]
        pattern_counts = {"single_edit": 0, "multi_edit": 0, "two_file_allowlist": 0}
        for r in all_rows:
            pattern_counts[r["split_group"]["edit_pattern"]] += 1
        iterative_count = sum(1 for r in all_rows if r["split_group"]["has_iterative_feedback"])

    # Verify zero repo overlap across splits
    train_repos = {r["split_group"]["repo_id"] for r in split_records["train"]}
    val_repos = {r["split_group"]["repo_id"] for r in split_records["val"]}
    hold_repos = {r["split_group"]["repo_id"] for r in split_records["holdout"]}
    assert train_repos.isdisjoint(val_repos)
    assert train_repos.isdisjoint(hold_repos)
    assert val_repos.isdisjoint(hold_repos)

    holdout_sha256 = ""
    for split_name, fname in (
        ("train", "role_b_v1_1_train.jsonl"),
        ("val", "role_b_v1_1_val.jsonl"),
        ("holdout", "role_b_v1_1_holdout_sealed.jsonl"),
    ):
        text = "\n".join(json.dumps(r, separators=(",", ":")) for r in split_records[split_name]) + "\n"
        (out_dir / fname).write_text(text, encoding="utf-8")
        if split_name == "holdout":
            holdout_sha256 = hashlib.sha256(text.encode("utf-8")).hexdigest()

    train_pat_counts = {"single_edit": 0, "multi_edit": 0, "two_file_allowlist": 0}
    for r in split_records["train"]:
        train_pat_counts[r["split_group"]["edit_pattern"]] += 1

    total_written = sum(len(v) for v in split_records.values())
    manifest = {
        "schema_version": "1.0",
        "dataset_version": f"role_b_{profile}_longfile_search_replace",
        "profile": profile,
        "seed": seed,
        "total_rows": total_written,
        "splits": {k: len(v) for k, v in split_records.items()},
        "holdout_sha256": holdout_sha256,
        "repo_counts": {
            "train": len(train_repos),
            "val": len(val_repos),
            "holdout": len(hold_repos),
        },
        "source_line_count_stats": {
            "min": min(line_counts),
            "max": max(line_counts),
            "median": sorted(line_counts)[len(line_counts) // 2],
        },
        "edit_start_line_stats": {
            "min": min(edit_start_lines_all),
            "max": max(edit_start_lines_all),
        },
        "pattern_counts": pattern_counts,
        "train_pattern_counts": train_pat_counts,
        "iterative_feedback_rows": iterative_count,
        "iterative_feedback_ratio": round(iterative_count / max(1, total_written), 4),
        "zero_targets_overlap_verified": True,
        "execution_oracle_verified": True,
    }
    (out_dir / "role_b_v1_1_manifest.json").write_text(
        json.dumps(manifest, indent=2) + "\n", encoding="utf-8"
    )
    return manifest


def build_arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description="Generate execution-verified Path B v1.1/v1.2 long-file search_replace dataset."
    )
    p.add_argument("--output-dir", type=Path, required=True, help="Output directory for JSONL splits.")
    p.add_argument("--count", type=int, default=1020, help="Total target rows across train/val/holdout.")
    p.add_argument("--seed", type=int, default=42, help="Deterministic RNG seed.")
    p.add_argument(
        "--profile",
        type=str,
        default="v1_1",
        choices=["v1_1", "v1_2"],
        help="Dataset mix profile: v1_1 (default) or v1_2 (rebalanced 30%% multi_edit, 15%% two_file_allowlist; bit-exact holdout).",
    )
    return p


def main(argv: list[str] | None = None) -> int:
    args = build_arg_parser().parse_args(argv)
    manifest = generate_role_b_v1_1_dataset(
        args.output_dir, count=args.count, seed=args.seed, profile=args.profile
    )
    print(
        f"[ROLE_B_V1_1_DATA] profile={manifest['profile']} | generated={manifest['total_rows']} | "
        f"splits={manifest['splits']} | holdout_sha256={manifest['holdout_sha256'][:12]} | "
        f"lines=[{manifest['source_line_count_stats']['min']}, "
        f"{manifest['source_line_count_stats']['max']}] -> {args.output_dir}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
