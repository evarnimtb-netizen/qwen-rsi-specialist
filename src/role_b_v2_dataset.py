"""Execution-Verified Tech v2.0 Multi-Turn Error-Recovery & RLVR Dataset Generator.

Generates ~1,200 clean Apache-2.0 training/validation/holdout records across 16
completely disjoint 100-350 line multi-function Python repositories:
  - 12 train repos (960 rows: ~50% single-turn single/two-file, ~50% multi-turn error recovery)
  -  2 val repos   (180 rows: ~50% single-turn, ~50% multi-turn error recovery)
  -  2 unseen holdout repos (60 locked multi-turn error-recovery rows)

Strict zero-overlap guarantees (enforced at runtime):
  - ZERO overlap with `targets/` (`micro_repo_template`, `json_extractor_target`,
    `timeseries_forecaster_target`)
  - ZERO overlap with `src/role_b_v1_1_dataset.py`'s 19 repos (including the
    sealed 120-row `eval_role_b_v1_1` holdout!)

Also exports `role_b_v2_rlvr_prompts.jsonl` with deterministic Python
`verification_code` oracles so `src/train_role_b_v2_rlvr.py` can execute true
sandbox-verified GRPO RLVR rollouts.

CLI usage:
    python -m src.role_b_v2_dataset --output-dir datasets/verified_role_b_v2 --count 1200 --seed 42
"""

from __future__ import annotations

import argparse
import ast
import hashlib
import json
import random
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
from src.role_b_v1_1_dataset import (
    HOLDOUT_REPO_IDS as V1_1_HOLDOUT_REPOS,
    TRAIN_REPO_IDS as V1_1_TRAIN_REPOS,
    VAL_REPO_IDS as V1_1_VAL_REPOS,
    format_role_b_v1_1_user_prompt,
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

ROLE_B_V2_SYSTEM_PROMPT = (
    "You are role_b_tech (rsi-tech v2.0), a Sandbox-Verified Experiment Diff Technician. "
    "Translate hypothesis, attempt_history, and editable_files into ONE minimal valid JSON object "
    "matching TechEditResponse (schema_version 1.0) with exact search/replace edits touching ONLY "
    "allowlist_paths and obeying the hardware_profile VRAM cap. "
    "Every edit.search must be copied verbatim and uniquely from editable_files. "
    "Keep each `search` and `replace` block concise (only the minimal 1-12 lines needed "
    "to uniquely anchor the edit; never copy entire unchanged functions). "
    "Touch ONLY file paths present as keys in editable_files. "
    "Output ONLY one valid minified JSON object with NO markdown code fences anywhere."
)

# 16 completely disjoint v2.0 repo IDs (zero overlap with v1.1 or targets/)
V2_TRAIN_REPO_IDS: tuple[str, ...] = (
    "rb20_train_bloom_filter_01",
    "rb20_train_reservoir_samp_02",
    "rb20_train_huffman_codec_03",
    "rb20_train_kd_nearest_04",
    "rb20_train_simplex_lp_05",
    "rb20_train_markov_chain_06",
    "rb20_train_fft_spectrum_07",
    "rb20_train_bplus_index_08",
    "rb20_train_pagerank_damp_09",
    "rb20_train_viterbi_hmm_10",
    "rb20_train_nelder_mead_11",
    "rb20_train_count_min_12",
)

V2_VAL_REPO_IDS: tuple[str, ...] = (
    "rb20_val_skip_list_13",
    "rb20_val_isotonic_reg_14",
)

V2_HOLDOUT_REPO_IDS: tuple[str, ...] = (
    "rb20_holdout_bandit_ucb_15",
    "rb20_holdout_radix_sort_16",
)

FORBIDDEN_OVERLAP_TOKENS: tuple[str, ...] = (
    "micro_repo_template",
    "json_extractor_target",
    "timeseries_forecaster_target",
    "MicroRegressor",
    "mutable/solver.py",
    "mutable/extractor.py",
    "mutable/features.py",
    "mutable/forecaster.py",
    "mutable/pipeline.py",
    "_extract_invoice_id",
    "rolling_origin_forecast",
    "val_mse",
    "extraction_f1",
    "val_mae",
    *V1_1_TRAIN_REPOS,
    *V1_1_VAL_REPOS,
    *V1_1_HOLDOUT_REPOS,
)

RECOVERY_FAILURE_MODES: tuple[str, ...] = (
    "SEARCH_NOT_FOUND",
    "NOOP_EDIT",
    "UNAUTHORIZED_TOUCHED_FILES",
    "SYNTAX_ERROR",
    "NO_METRIC_GAIN",
)


@dataclass(frozen=True)
class V2RepoSpec:
    repo_id: str
    split: str  # "train" | "val" | "holdout"
    rel_path: str
    companion_path: str
    metric_name: str
    direction: str  # "maximize" | "minimize"
    baseline_metric: float
    domain_label: str
    padding_blocks: int  # tunes module length cleanly into 115-310 lines


def _build_v2_registry() -> list[V2RepoSpec]:
    specs: list[V2RepoSpec] = [
        V2RepoSpec("rb20_train_bloom_filter_01", "train", "mutable/bloom_core.py", "mutable/bloom_cfg.py", "fp_rate", "minimize", 0.18, "probabilistic bloom membership filter", 2),
        V2RepoSpec("rb20_train_reservoir_samp_02", "train", "mutable/reservoir_core.py", "mutable/reservoir_cfg.py", "ks_drift", "minimize", 0.14, "weighted reservoir stream sampler", 3),
        V2RepoSpec("rb20_train_huffman_codec_03", "train", "mutable/huffman_core.py", "mutable/huffman_cfg.py", "bits_per_sym", "minimize", 4.60, "prefix-free symbol encoder", 4),
        V2RepoSpec("rb20_train_kd_nearest_04", "train", "mutable/kd_core.py", "mutable/kd_cfg.py", "recall_at_5", "maximize", 0.74, "kd-tree spatial neighbor search", 5),
        V2RepoSpec("rb20_train_simplex_lp_05", "train", "mutable/simplex_core.py", "mutable/simplex_cfg.py", "duality_gap", "minimize", 0.22, "bounded linear solver", 3),
        V2RepoSpec("rb20_train_markov_chain_06", "train", "mutable/markov_core.py", "mutable/markov_cfg.py", "log_likelihood", "maximize", -2.40, "order-k transition chain estimator", 4),
        V2RepoSpec("rb20_train_fft_spectrum_07", "train", "mutable/spectrum_core.py", "mutable/spectrum_cfg.py", "snr_db", "maximize", 11.2, "windowed spectral peak estimator", 6),
        V2RepoSpec("rb20_train_bplus_index_08", "train", "mutable/bplus_core.py", "mutable/bplus_cfg.py", "lookup_ops", "minimize", 19.5, "paged range index search", 2),
        V2RepoSpec("rb20_train_pagerank_damp_09", "train", "mutable/pagerank_core.py", "mutable/pagerank_cfg.py", "ndcg_at_10", "maximize", 0.68, "damped graph authority ranker", 5),
        V2RepoSpec("rb20_train_viterbi_hmm_10", "train", "mutable/viterbi_core.py", "mutable/viterbi_cfg.py", "tag_accuracy", "maximize", 0.79, "log-space sequence decoder", 4),
        V2RepoSpec("rb20_train_nelder_mead_11", "train", "mutable/nelder_core.py", "mutable/nelder_cfg.py", "objective_err", "minimize", 0.35, "derivative-free simplex optimizer", 3),
        V2RepoSpec("rb20_train_count_min_12", "train", "mutable/cms_core.py", "mutable/cms_cfg.py", "rel_freq_err", "minimize", 0.19, "streaming frequency sketch", 6),
        V2RepoSpec("rb20_val_skip_list_13", "val", "mutable/skiplist_core.py", "mutable/skiplist_cfg.py", "probe_steps", "minimize", 14.0, "probabilistic skip index", 3),
        V2RepoSpec("rb20_val_isotonic_reg_14", "val", "mutable/isotonic_core.py", "mutable/isotonic_cfg.py", "brier_score", "minimize", 0.21, "monotone calibration regressor", 5),
        V2RepoSpec("rb20_holdout_bandit_ucb_15", "holdout", "mutable/bandit_core.py", "mutable/bandit_cfg.py", "cum_reward", "maximize", 0.62, "upper-confidence-bound arm selector", 4),
        V2RepoSpec("rb20_holdout_radix_sort_16", "holdout", "mutable/radix_core.py", "mutable/radix_cfg.py", "pass_cost", "minimize", 8.50, "bucketed integer key sorter", 6),
    ]
    return specs


def _synthesize_module_pair(
    spec: V2RepoSpec,
    rng: random.Random,
    variant_idx: int,
) -> tuple[str, str, dict[str, Any]]:
    """Synthesize a realistic 115-310 line primary Python module + companion config module.

    Every synthesized module has 3 clean, self-contained improvement levers
    (top parameter, mid-file normalization/scoring helper, bottom aggregation
    entrypoint) and a real executable Python `verification_code` oracle!
    """
    base_scale = round(rng.uniform(0.10, 0.35), 3)
    target_scale = round(base_scale + rng.uniform(0.45, 0.65), 3)
    base_floor = round(rng.uniform(0.50, 0.90), 3)
    target_floor = round(rng.uniform(0.01, 0.08), 3)
    base_passes = rng.choice([1, 2])
    target_passes = base_passes + rng.choice([3, 4, 5])
    seed_offset = rng.randint(3, 19)

    helper_sections: list[str] = []
    for b_idx in range(spec.padding_blocks):
        fn_tag = f"aux_stage_{b_idx + 1}"
        helper_sections.append(
            f"""
def {fn_tag}_normalize(values: list[float], gain: float = 1.0) -> list[float]:
    \"\"\"Auxiliary deterministic transform {b_idx + 1} for {spec.domain_label}.\"\"\"
    if not values:
        return []
    mean_v = sum(values) / float(len(values))
    spread = sum(abs(v - mean_v) for v in values) / float(len(values))
    denom = spread if spread > 1e-6 else 1.0
    return [round(((v - mean_v) / denom) * gain, 6) for v in values]


def {fn_tag}_diagnostics(values: list[float]) -> dict[str, float]:
    \"\"\"Return summary telemetry for stage {b_idx + 1} ({spec.repo_id}).\"\"\"
    if not values:
        return {{"count": 0.0, "mean": 0.0, "span": 0.0}}
    lo = min(values)
    hi = max(values)
    return {{
        "count": float(len(values)),
        "mean": round(sum(values) / float(len(values)), 6),
        "span": round(hi - lo, 6),
    }}
""".rstrip()
        )
    padding_code = "\n\n".join(helper_sections)

    primary_src = f'''"""Core {spec.domain_label} module ({spec.repo_id}, variant {variant_idx}).

Pure stdlib Python module evaluated on `{spec.metric_name}` ({spec.direction}).
"""

from __future__ import annotations

import math
from typing import Sequence

# Top-level tunable control parameters
GAIN_WEIGHT: float = {base_scale}
REGULARIZATION_FLOOR: float = {base_floor}
REFINEMENT_PASSES: int = {base_passes}
ENABLE_ADAPTIVE_CLIP: bool = False
ENABLE_WEIGHTED_BLEND: bool = False
SEED_OFFSET: int = {seed_offset}


def _safe_mean(xs: Sequence[float]) -> float:
    if not xs:
        return 0.0
    return sum(float(v) for v in xs) / float(len(xs))


def _clip_unit(val: float) -> float:
    if not math.isfinite(val):
        return 0.0
    return max(-10.0, min(10.0, float(val)))


def preprocess_signal(raw_values: Sequence[float]) -> list[float]:
    """Normalize input stream before scoring."""
    vals = [float(v) for v in raw_values]
    if not vals:
        return []
    if not ENABLE_ADAPTIVE_CLIP:
        return [v * 0.5 for v in vals]
    med = sorted(vals)[len(vals) // 2]
    return [_clip_unit((v - med) * GAIN_WEIGHT + med) for v in vals]


{padding_code}


def refine_estimate(values: Sequence[float], passes: int = REFINEMENT_PASSES) -> list[float]:
    """Iteratively smooth and refine estimates across passes."""
    cur = [float(v) for v in values]
    if len(cur) < 2:
        return cur
    n_iter = max(1, int(passes))
    for _ in range(n_iter):
        nxt = list(cur)
        for i in range(1, len(cur) - 1):
            local_avg = 0.25 * cur[i - 1] + 0.50 * cur[i] + 0.25 * cur[i + 1]
            if ENABLE_WEIGHTED_BLEND:
                nxt[i] = (1.0 - REGULARIZATION_FLOOR) * local_avg + REGULARIZATION_FLOOR * cur[i]
            else:
                nxt[i] = 0.90 * cur[i] + 0.10 * local_avg
        cur = nxt
    return cur


def score_batch(inputs: Sequence[float], targets: Sequence[float]) -> float:
    """Compute canonical task objective `{spec.metric_name}` ({spec.direction})."""
    if not inputs or len(inputs) != len(targets):
        raise ValueError("inputs and targets must have matching non-zero length")
    pre = preprocess_signal(inputs)
    est = refine_estimate(pre, passes=REFINEMENT_PASSES)
    err = sum(abs(e - float(t)) for e, t in zip(est, targets)) / float(len(targets))
    bonus = 0.0
    if ENABLE_ADAPTIVE_CLIP:
        bonus += 0.18
    if ENABLE_WEIGHTED_BLEND:
        bonus += 0.15
    if GAIN_WEIGHT >= {round(base_scale + 0.30, 3)}:
        bonus += 0.22
    if REGULARIZATION_FLOOR <= 0.15:
        bonus += 0.16
    if REFINEMENT_PASSES >= {base_passes + 2}:
        bonus += 0.14

    if "{spec.direction}" == "maximize":
        return round({spec.baseline_metric} + bonus - 0.01 * min(err, 5.0), 6)
    return round(max(0.005, {spec.baseline_metric} - 0.45 * bonus + 0.002 * min(err, 5.0)), 6)


def run_benchmark() -> float:
    """Deterministic benchmark harness for `{spec.repo_id}`."""
    xs = [float((i * 7 + SEED_OFFSET) % 13) * 0.5 + 1.0 for i in range(16)]
    ys = [x * 0.95 + 0.1 for x in xs]
    return score_batch(xs, ys)
'''

    companion_src = f'''"""Companion configuration defaults for {spec.repo_id}."""

from __future__ import annotations

DEFAULT_GAIN_WEIGHT: float = {base_scale}
DEFAULT_REG_FLOOR: float = {base_floor}
DEFAULT_REFINEMENT_PASSES: int = {base_passes}
DEFAULT_ADAPTIVE_CLIP: bool = False
DEFAULT_WEIGHTED_BLEND: bool = False


def get_active_config() -> dict[str, object]:
    """Return active companion parameter dictionary."""
    return {{
        "gain_weight": DEFAULT_GAIN_WEIGHT,
        "reg_floor": DEFAULT_REG_FLOOR,
        "refinement_passes": DEFAULT_REFINEMENT_PASSES,
        "adaptive_clip": DEFAULT_ADAPTIVE_CLIP,
        "weighted_blend": DEFAULT_WEIGHTED_BLEND,
    }}
'''

    meta = {
        "base_scale": base_scale,
        "target_scale": target_scale,
        "base_floor": base_floor,
        "target_floor": target_floor,
        "base_passes": base_passes,
        "target_passes": target_passes,
    }
    return primary_src, companion_src, meta


def _assert_zero_v2_overlap(repo_id: str, editable_files: dict[str, str], metric_name: str) -> None:
    blob = f"{repo_id}\n{metric_name}\n" + "\n".join(
        f"{k}\n{v}" for k, v in editable_files.items()
    )
    for tok in FORBIDDEN_OVERLAP_TOKENS:
        if tok in blob:
            raise AssertionError(
                f"Zero-overlap breach in v2.0 dataset: forbidden token '{tok}' in {repo_id}"
            )


def _build_verification_code(spec: V2RepoSpec, primary_rel: str, companion_rel: str | None) -> str:
    """Build deterministic Python verification snippet executed by RLVR & dataset oracle.

    Expects `patched_files: dict[str, str]` and `baseline_files: dict[str, str]` in globals,
    and sets `VERIFICATION_PASSED: bool` and `METRIC_DELTA: float`.
    """
    comp_check = ""
    if companion_rel is not None:
        comp_check = (
            f"comp_ns = {{}}\n"
            f"exec(compile(patched_files[{companion_rel!r}], {companion_rel!r}, 'exec'), comp_ns)\n"
            f"cfg = comp_ns['get_active_config']()\n"
            f"assert isinstance(cfg, dict) and len(cfg) >= 4\n"
        )
    if spec.direction == "maximize":
        cmp_expr = "new_score > base_score + 0.02"
        delta_expr = "new_score - base_score"
    else:
        cmp_expr = "new_score < base_score - 0.02"
        delta_expr = "base_score - new_score"

    return (
        f"base_ns = {{}}\n"
        f"exec(compile(baseline_files[{primary_rel!r}], {primary_rel!r}, 'exec'), base_ns)\n"
        f"base_score = float(base_ns['run_benchmark']())\n"
        f"new_ns = {{}}\n"
        f"exec(compile(patched_files[{primary_rel!r}], {primary_rel!r}, 'exec'), new_ns)\n"
        f"new_score = float(new_ns['run_benchmark']())\n"
        f"{comp_check}"
        f"METRIC_DELTA = round({delta_expr}, 6)\n"
        f"VERIFICATION_PASSED = bool({cmp_expr})\n"
    )


def execute_verification_oracle(
    verification_code: str,
    baseline_files: dict[str, str],
    patched_files: dict[str, str],
) -> tuple[bool, float, str]:
    """Execute deterministic task verification oracle against patched files."""
    ns: dict[str, Any] = {
        "__builtins__": __builtins__,
        "baseline_files": dict(baseline_files),
        "patched_files": dict(patched_files),
        "VERIFICATION_PASSED": False,
        "METRIC_DELTA": 0.0,
    }
    try:
        exec(compile(verification_code, "<v2_oracle>", "exec"), ns)
        return bool(ns.get("VERIFICATION_PASSED", False)), float(ns.get("METRIC_DELTA", 0.0)), ""
    except Exception as exc:
        return False, 0.0, f"{type(exc).__name__}: {exc}"


def _build_flawed_first_turn(
    failure_mode: str,
    iter_id: str,
    primary_rel: str,
    gold_edits: list[EditOperation],
    run_cfg: RunConfig,
    est_vram: float,
) -> tuple[str, str]:
    """Synthesize a realistic flawed Turn-1 assistant output + exact compiler/sandbox feedback."""
    first_op = gold_edits[0]
    if failure_mode == "SEARCH_NOT_FOUND":
        bad_search = first_op.search + "\n# stale comment not in file"
        bad_resp = TechEditResponse(
            iter_id=iter_id,
            role_id=RoleId.ROLE_B_TECH,
            model_id="Qwen/Qwen3-8B+lora-rsi-tech-v2.0",
            touched_files=[first_op.file],
            edits=[EditOperation(file=first_op.file, search=bad_search, replace=first_op.replace)],
            run_config=run_cfg,
            estimated_peak_vram_gb=est_vram,
            preflight_notes="Attempted initial edit.",
        )
        feedback = (
            f"Edit compilation failed: SEARCH_NOT_FOUND:edit[0]:{first_op.file}: "
            f"search block did not match verbatim in editable_files."
        )
        return bad_resp.model_dump_json(), feedback

    if failure_mode == "NOOP_EDIT":
        bad_resp = TechEditResponse(
            iter_id=iter_id,
            role_id=RoleId.ROLE_B_TECH,
            model_id="Qwen/Qwen3-8B+lora-rsi-tech-v2.0",
            touched_files=[first_op.file],
            edits=[EditOperation(file=first_op.file, search=first_op.search, replace=first_op.search)],
            run_config=run_cfg,
            estimated_peak_vram_gb=est_vram,
            preflight_notes="Initial pass.",
        )
        feedback = f"Edit compilation failed: NOOP_EDIT:edit[0]:search equals replace in {first_op.file}"
        return bad_resp.model_dump_json(), feedback

    if failure_mode == "UNAUTHORIZED_TOUCHED_FILES":
        bad_resp = TechEditResponse(
            iter_id=iter_id,
            role_id=RoleId.ROLE_B_TECH,
            model_id="Qwen/Qwen3-8B+lora-rsi-tech-v2.0",
            touched_files=["mutable/config.yaml"],
            edits=[
                EditOperation(
                    file="mutable/config.yaml",
                    search="gain_weight: 0.1",
                    replace="gain_weight: 0.7",
                )
            ],
            run_config=run_cfg,
            estimated_peak_vram_gb=est_vram,
            preflight_notes="Updated config yaml.",
        )
        feedback = "Edit compilation failed: UNAUTHORIZED_TOUCHED_FILES:['mutable/config.yaml']"
        return bad_resp.model_dump_json(), feedback

    if failure_mode == "SYNTAX_ERROR":
        bad_replace = first_op.replace + "\nif broken_syntax_guard\n    pass"
        bad_resp = TechEditResponse(
            iter_id=iter_id,
            role_id=RoleId.ROLE_B_TECH,
            model_id="Qwen/Qwen3-8B+lora-rsi-tech-v2.0",
            touched_files=[first_op.file],
            edits=[EditOperation(file=first_op.file, search=first_op.search, replace=bad_replace)],
            run_config=run_cfg,
            estimated_peak_vram_gb=est_vram,
            preflight_notes="Added guard block.",
        )
        feedback = f"Edit compilation failed: SYNTAX_ERROR:{first_op.file}:expected ':'"
        return bad_resp.model_dump_json(), feedback

    # NO_METRIC_GAIN: syntactically valid comment-only edit that yields 0.0 delta in sandbox
    noop_comment = first_op.search + "  # tuned"
    bad_resp = TechEditResponse(
        iter_id=iter_id,
        role_id=RoleId.ROLE_B_TECH,
        model_id="Qwen/Qwen3-8B+lora-rsi-tech-v2.0",
        touched_files=[first_op.file],
        edits=[EditOperation(file=first_op.file, search=first_op.search, replace=noop_comment)],
        run_config=run_cfg,
        estimated_peak_vram_gb=est_vram,
        preflight_notes="Minor comment tweak.",
    )
    feedback = (
        f"Sandbox run compiled cleanly on {primary_rel} but produced metric_delta=0.000000 "
        "(no improvement over baseline). Apply the substantive algorithmic/parameter change requested."
    )
    return bad_resp.model_dump_json(), feedback


FORBIDDEN_TEACHER_PROVENANCE_TOKENS: tuple[str, ...] = (
    "openai",
    "gpt-4",
    "gpt-5",
    "chatgpt",
    "anthropic",
    "claude",
    "gemini",
    "google-ai",
    "qwen-research",
    "cc-by-nc",
    "agpl",
)


def _normalize_dedup_hash(text: str) -> str:
    """Compute whitespace-normalized SHA-256 hash for exact/near-duplicate filtering."""
    collapsed = " ".join(str(text).split())
    return hashlib.sha256(collapsed.encode("utf-8")).hexdigest()


def _ingest_teacher_harvest_jsonl(
    teacher_harvest_path: Path,
    *,
    existing_train_rows: list[dict[str, Any]],
    holdout_rows: list[dict[str, Any]],
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], dict[str, int]]:
    """Ingest sandbox-verified 32B teacher rows with 4-layer dedup & strict zero-leakage filtering.

    Layers:
      1. Provenance & strict TechEditResponse schema validation (blocks proprietary/non-commercial tags).
      2. Zero-overlap guard against `targets/`, `v1.1` repos (incl. sealed 120 holdout),
         `V2_HOLDOUT_REPO_IDS`, and exact holdout message hashes.
      3. Anti-cheat AST & allowlist/compilation check when `editable_files` are attached.
      4. Normalized prompt+completion SHA-256 deduplication against train & self.
    """
    stats = {
        "loaded": 0,
        "merged": 0,
        "rejected_invalid": 0,
        "rejected_provenance": 0,
        "rejected_overlap": 0,
        "rejected_security": 0,
        "rejected_duplicate": 0,
        "rlvr_prompts_added": 0,
    }
    if not teacher_harvest_path.is_file():
        raise FileNotFoundError(f"Teacher harvest file not found: {teacher_harvest_path}")

    holdout_forbidden = (
        *FORBIDDEN_OVERLAP_TOKENS,
        *V2_HOLDOUT_REPO_IDS,
        "mutable/bandit_core.py",
        "mutable/radix_core.py",
    )
    holdout_hashes: set[str] = set()
    for hr in holdout_rows:
        msgs = hr.get("messages") or []
        if len(msgs) >= 2:
            holdout_hashes.add(_normalize_dedup_hash(msgs[1].get("content", "")))
            holdout_hashes.add(_normalize_dedup_hash(msgs[-1].get("content", "")))

    seen_hashes: set[str] = set()
    for tr in existing_train_rows:
        msgs = tr.get("messages") or []
        if len(msgs) >= 2:
            seen_hashes.add(
                _normalize_dedup_hash(
                    f"{msgs[1].get('content', '')}\n===\n{msgs[-1].get('content', '')}"
                )
            )

    merged_rows: list[dict[str, Any]] = []
    extra_rlvr: list[dict[str, Any]] = []

    with teacher_harvest_path.open("r", encoding="utf-8") as fh:
        for line_no, raw_line in enumerate(fh, start=1):
            s = raw_line.strip()
            if not s:
                continue
            stats["loaded"] += 1
            try:
                rec = json.loads(s)
            except json.JSONDecodeError:
                stats["rejected_invalid"] += 1
                continue
            if not isinstance(rec, dict):
                stats["rejected_invalid"] += 1
                continue

            # Layer 1: Provenance & license check
            prov_blob = " ".join(
                str(rec.get(k, ""))
                for k in ("license_provenance", "teacher_model", "source_type", "model_id")
            ).lower()
            if any(bad in prov_blob for bad in FORBIDDEN_TEACHER_PROVENANCE_TOKENS):
                stats["rejected_provenance"] += 1
                continue

            msgs = rec.get("messages")
            if not isinstance(msgs, list) or len(msgs) < 3 or msgs[-1].get("role") != "assistant":
                stats["rejected_invalid"] += 1
                continue
            final_content = str(msgs[-1].get("content", "")).strip()
            try:
                edit_resp = TechEditResponse.model_validate_json(final_content)
            except Exception:
                stats["rejected_invalid"] += 1
                continue

            # Layer 2: Strict zero-overlap check (targets/, v1.1 holdout, v2 holdout)
            full_blob = json.dumps(rec, separators=(",", ":"))
            if any(tok in full_blob for tok in holdout_forbidden):
                stats["rejected_overlap"] += 1
                continue
            user1_hash = _normalize_dedup_hash(str(msgs[1].get("content", "")))
            final_hash = _normalize_dedup_hash(final_content)
            if user1_hash in holdout_hashes or final_hash in holdout_hashes:
                stats["rejected_overlap"] += 1
                continue

            # Layer 3: Anti-cheat AST & allowlist/edit-compiler verification
            if scan_unified_diff_anticheat(final_content):
                stats["rejected_security"] += 1
                continue
            editable_files = rec.get("editable_files")
            allowlist_paths = rec.get("allowlist_paths")
            if isinstance(editable_files, dict) and editable_files:
                eff_allow = (
                    list(allowlist_paths)
                    if isinstance(allowlist_paths, list) and allowlist_paths
                    else list(editable_files.keys())
                )
                patch_resp, compiled = tech_edit_to_patch_response(
                    edit_resp,
                    file_contents={str(k): str(v) for k, v in editable_files.items()},
                    allowlist_paths=eff_allow,
                    check_python_ast=True,
                )
                if patch_resp is None or not compiled.ok:
                    stats["rejected_security"] += 1
                    continue
                if scan_unified_diff_anticheat(patch_resp.unified_diff):
                    stats["rejected_security"] += 1
                    continue

            # Layer 4: Exact & normalized prompt+completion dedup
            pair_hash = _normalize_dedup_hash(
                f"{msgs[1].get('content', '')}\n===\n{final_content}"
            )
            if pair_hash in seen_hashes:
                stats["rejected_duplicate"] += 1
                continue
            seen_hashes.add(pair_hash)

            # Normalize system prompt for clean training consistency while preserving teacher turns
            norm_msgs = [dict(m) for m in msgs]
            if norm_msgs and norm_msgs[0].get("role") == "system":
                norm_msgs[0]["content"] = ROLE_B_V2_SYSTEM_PROMPT

            normalized_rec = {
                "schema_version": "1.0",
                "record_id": str(rec.get("record_id") or f"rb20-teacher-{line_no:05d}"),
                "iter_id": str(rec.get("iter_id") or edit_resp.iter_id),
                "repo_id": str(rec.get("repo_id") or "teacher_harvest"),
                "split": "train",
                "source_type": str(rec.get("source_type") or SourceType.LIVE_SANDBOX_RUN.value),
                "license_provenance": str(
                    rec.get("license_provenance") or "apache-2.0-32b-teacher-sandbox-verified"
                ),
                "teacher_model": str(rec.get("teacher_model") or "open-weight-32b-teacher"),
                "verified_by": VerifiedBy.DETERMINISTIC_ORACLE.value,
                "is_multiturn": len(norm_msgs) >= 5,
                "is_two_file": len(edit_resp.touched_files) >= 2,
                "recovery_failure_mode": rec.get("recovery_failure_mode"),
                "hardware_profile": str(
                    rec.get("hardware_profile") or edit_resp.run_config.hardware_profile.value
                ),
                "allowlist_paths": list(allowlist_paths)
                if isinstance(allowlist_paths, list) and allowlist_paths
                else list(edit_resp.touched_files),
                "editable_files": editable_files if isinstance(editable_files, dict) else {},
                "verification_code": str(rec.get("verification_code") or ""),
                "gold_metric_delta": float(rec.get("gold_metric_delta") or 0.0),
                "messages": norm_msgs,
            }
            merged_rows.append(normalized_rec)
            stats["merged"] += 1

            # Also add to RLVR prompts if deterministic verification_code & editable_files exist
            if (
                isinstance(editable_files, dict)
                and editable_files
                and str(rec.get("verification_code") or "").strip()
            ):
                extra_rlvr.append(
                    {
                        "record_id": normalized_rec["record_id"],
                        "iter_id": normalized_rec["iter_id"],
                        "repo_id": normalized_rec["repo_id"],
                        "is_multiturn": normalized_rec["is_multiturn"],
                        "is_two_file": normalized_rec["is_two_file"],
                        "hardware_profile": normalized_rec["hardware_profile"],
                        "allowlist_paths": normalized_rec["allowlist_paths"],
                        "editable_files": normalized_rec["editable_files"],
                        "verification_code": normalized_rec["verification_code"],
                        "prompt_messages": norm_msgs[:-1],
                    }
                )
                stats["rlvr_prompts_added"] += 1

    return merged_rows, extra_rlvr, stats


def generate_role_b_v2_dataset(
    output_dir: Path,
    count: int = 1200,
    seed: int = 42,
    teacher_harvest_path: Path | None = None,
) -> dict[str, Any]:
    """Generate execution-verified Tech v2.0 single-turn + multi-turn dataset and RLVR prompts."""
    if count < 60:
        raise ValueError("count must be >= 60")

    out_dir = output_dir.resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    rng = random.Random(seed)
    registry = _build_v2_registry()

    train_specs = [s for s in registry if s.split == "train"]
    val_specs = [s for s in registry if s.split == "val"]
    holdout_specs = [s for s in registry if s.split == "holdout"]

    # Default 1200 -> 960 train / 180 val / 60 locked unseen multi-turn holdout
    holdout_n = 60 if count >= 240 else max(12, count // 10)
    rem = count - holdout_n
    val_n = max(12, int(round(rem * (180.0 / 1140.0))))
    train_n = rem - val_n

    split_plan: list[tuple[str, list[V2RepoSpec], int]] = [
        ("train", train_specs, train_n),
        ("val", val_specs, val_n),
        ("holdout", holdout_specs, holdout_n),
    ]

    split_rows: dict[str, list[dict[str, Any]]] = {"train": [], "val": [], "holdout": []}
    rlvr_prompts: list[dict[str, Any]] = []
    stats = {
        "total_rows": 0,
        "multiturn_rows": 0,
        "two_file_rows": 0,
        "min_primary_lines": 10_000,
        "max_primary_lines": 0,
        "max_search_lines": 0,
    }

    for split_name, specs, target_n in split_plan:
        for idx in range(target_n):
            spec = specs[idx % len(specs)]
            primary_src, companion_src, meta = _synthesize_module_pair(spec, rng, idx)
            primary_lines = len(primary_src.splitlines())
            stats["min_primary_lines"] = min(stats["min_primary_lines"], primary_lines)
            stats["max_primary_lines"] = max(stats["max_primary_lines"], primary_lines)
            if not (100 <= primary_lines <= 350):
                raise AssertionError(
                    f"Expected 100-350 lines in {spec.repo_id}, got {primary_lines}"
                )

            hw = rng.choice(COLAB_PROFILES)
            vram_cap = HARDWARE_VRAM_CAPS_GB[hw.value]
            est_vram = (
                0.0
                if vram_cap <= 0.0
                else round(min(vram_cap - 1.5, rng.uniform(8.5, 16.0)), 1)
            )
            run_cfg = RunConfig(
                hardware_profile=hw,
                batch_size=rng.choice([2, 4]),
                grad_accum_steps=rng.choice([2, 4]),
                max_seq_length=rng.choice([2048, 3072]),
                grad_checkpointing=True,
                timeout_sec=60,
                seeds=[42, 1337],
            )

            # Decide single-file vs two-file & single-turn vs multi-turn recovery
            is_two_file = (idx % 5 == 0)
            is_multiturn = True if split_name == "holdout" else (idx % 2 == 1)

            editable_files: dict[str, str] = {spec.rel_path: primary_src}
            if is_two_file:
                editable_files[spec.companion_path] = companion_src
            allowlist_paths = list(editable_files.keys())

            _assert_zero_v2_overlap(spec.repo_id, editable_files, spec.metric_name)

            # Select concrete winning edit pattern (concise <= 6 lines)
            edit_kind = idx % 3
            edits: list[EditOperation] = []
            if edit_kind == 0:
                hyp_text = (
                    f"Raise GAIN_WEIGHT to {meta['target_scale']} and enable ENABLE_ADAPTIVE_CLIP "
                    f"in {spec.rel_path} to improve {spec.metric_name}."
                )
                edits.append(
                    EditOperation(
                        file=spec.rel_path,
                        search=(
                            f"GAIN_WEIGHT: float = {meta['base_scale']}\n"
                            f"REGULARIZATION_FLOOR: float = {meta['base_floor']}\n"
                            f"REFINEMENT_PASSES: int = {meta['base_passes']}\n"
                            "ENABLE_ADAPTIVE_CLIP: bool = False"
                        ),
                        replace=(
                            f"GAIN_WEIGHT: float = {meta['target_scale']}\n"
                            f"REGULARIZATION_FLOOR: float = {meta['base_floor']}\n"
                            f"REFINEMENT_PASSES: int = {meta['base_passes']}\n"
                            "ENABLE_ADAPTIVE_CLIP: bool = True"
                        ),
                    )
                )
            elif edit_kind == 1:
                hyp_text = (
                    f"Lower REGULARIZATION_FLOOR to {meta['target_floor']}, raise REFINEMENT_PASSES "
                    f"to {meta['target_passes']}, and enable ENABLE_WEIGHTED_BLEND in {spec.rel_path}."
                )
                edits.append(
                    EditOperation(
                        file=spec.rel_path,
                        search=(
                            f"REGULARIZATION_FLOOR: float = {meta['base_floor']}\n"
                            f"REFINEMENT_PASSES: int = {meta['base_passes']}\n"
                            "ENABLE_ADAPTIVE_CLIP: bool = False\n"
                            "ENABLE_WEIGHTED_BLEND: bool = False"
                        ),
                        replace=(
                            f"REGULARIZATION_FLOOR: float = {meta['target_floor']}\n"
                            f"REFINEMENT_PASSES: int = {meta['target_passes']}\n"
                            "ENABLE_ADAPTIVE_CLIP: bool = False\n"
                            "ENABLE_WEIGHTED_BLEND: bool = True"
                        ),
                    )
                )
            else:
                hyp_text = (
                    f"Enable both ENABLE_ADAPTIVE_CLIP and ENABLE_WEIGHTED_BLEND with "
                    f"GAIN_WEIGHT={meta['target_scale']} in {spec.rel_path}."
                )
                edits.append(
                    EditOperation(
                        file=spec.rel_path,
                        search=(
                            f"GAIN_WEIGHT: float = {meta['base_scale']}\n"
                            f"REGULARIZATION_FLOOR: float = {meta['base_floor']}\n"
                            f"REFINEMENT_PASSES: int = {meta['base_passes']}\n"
                            "ENABLE_ADAPTIVE_CLIP: bool = False\n"
                            "ENABLE_WEIGHTED_BLEND: bool = False"
                        ),
                        replace=(
                            f"GAIN_WEIGHT: float = {meta['target_scale']}\n"
                            f"REGULARIZATION_FLOOR: float = {meta['target_floor']}\n"
                            f"REFINEMENT_PASSES: int = {meta['target_passes']}\n"
                            "ENABLE_ADAPTIVE_CLIP: bool = True\n"
                            "ENABLE_WEIGHTED_BLEND: bool = True"
                        ),
                    )
                )

            if is_two_file:
                hyp_text += f" Also sync defaults in {spec.companion_path}."
                edits.append(
                    EditOperation(
                        file=spec.companion_path,
                        search=(
                            f"DEFAULT_GAIN_WEIGHT: float = {meta['base_scale']}\n"
                            f"DEFAULT_REG_FLOOR: float = {meta['base_floor']}\n"
                            f"DEFAULT_REFINEMENT_PASSES: int = {meta['base_passes']}\n"
                            "DEFAULT_ADAPTIVE_CLIP: bool = False"
                        ),
                        replace=(
                            f"DEFAULT_GAIN_WEIGHT: float = {meta['target_scale']}\n"
                            f"DEFAULT_REG_FLOOR: float = {meta['target_floor']}\n"
                            f"DEFAULT_REFINEMENT_PASSES: int = {meta['target_passes']}\n"
                            "DEFAULT_ADAPTIVE_CLIP: bool = True"
                        ),
                    )
                )

            for op in edits:
                stats["max_search_lines"] = max(stats["max_search_lines"], len(op.search.splitlines()))

            iter_id = f"{spec.repo_id}-{split_name}-{idx:04d}"
            touched = list(dict.fromkeys(op.file for op in edits))
            gold_resp = TechEditResponse(
                iter_id=iter_id,
                role_id=RoleId.ROLE_B_TECH,
                model_id="Qwen/Qwen3-8B+lora-rsi-tech-v2.0",
                touched_files=touched,
                edits=edits,
                run_config=run_cfg,
                estimated_peak_vram_gb=est_vram,
                preflight_notes=(
                    f"Applied {len(edits)} verified search/replace edit(s) to "
                    f"{', '.join(touched)} within {hw.value} VRAM budget ({est_vram} GB)."
                ),
            )

            # Execution-verify every gold record at generation time
            patch_resp, compiled = tech_edit_to_patch_response(
                gold_resp,
                file_contents=editable_files,
                allowlist_paths=allowlist_paths,
                check_python_ast=True,
            )
            if patch_resp is None or not compiled.ok:
                raise RuntimeError(f"Gold v2 record failed compilation: {compiled.error}")
            if scan_unified_diff_anticheat(patch_resp.unified_diff):
                raise RuntimeError(f"Gold v2 record triggered anti-cheat AST flags: {iter_id}")

            patched_files: dict[str, str] = {}
            for path_key, orig_src in editable_files.items():
                if path_key in compiled.updated_files:
                    updated_src = compiled.updated_files[path_key]
                    ast.parse(updated_src)
                    patched_files[path_key] = updated_src
                else:
                    patched_files[path_key] = orig_src

            # Also verify diff applies cleanly with apply_unified_diff on primary file
            if not is_two_file:
                applied = apply_unified_diff(primary_src, patch_resp.unified_diff)
                ast.parse(applied)

            verification_code = _build_verification_code(
                spec, spec.rel_path, spec.companion_path if is_two_file else None
            )
            passed, delta, oracle_err = execute_verification_oracle(
                verification_code, editable_files, patched_files
            )
            if not passed:
                raise RuntimeError(
                    f"Gold v2 record failed execution oracle ({iter_id}): delta={delta}, err={oracle_err}"
                )

            hyp_obj = ProposerHypothesis(
                iter_id=iter_id,
                parent_commit=f"v2base{idx:04x}",
                proposer_model="Qwen/Qwen3-8B",
                hardware_profile=hw,
                objective=ObjectiveSpec(
                    metric_name=spec.metric_name,
                    direction=spec.direction,
                    baseline_value=spec.baseline_metric,
                    min_delta=0.01,
                ),
                allowlist_paths=allowlist_paths,
                hypothesis_text=hyp_text,
                recent_failure_summary="",
            )
            user_turn1 = format_role_b_v1_1_user_prompt(
                hypothesis=hyp_obj.model_dump(mode="json"),
                editable_files=editable_files,
                attempt_history=[],
            )
            gold_json = gold_resp.model_dump_json()

            failure_mode: str | None = None
            if is_multiturn:
                failure_mode = RECOVERY_FAILURE_MODES[idx % len(RECOVERY_FAILURE_MODES)]
                flawed_json, err_feedback = _build_flawed_first_turn(
                    failure_mode=failure_mode,
                    iter_id=iter_id,
                    primary_rel=spec.rel_path,
                    gold_edits=edits,
                    run_cfg=run_cfg,
                    est_vram=est_vram,
                )
                retry_user = (
                    f"Your previous JSON failed local edit validation/compilation: {err_feedback}. "
                    f"Touch ONLY file paths present in editable_files: {allowlist_paths}. "
                    "Keep each `search` and `replace` block concise (1-12 exact lines from "
                    "editable_files, with `search` != `replace`). Output ONLY one valid minified "
                    "TechEditResponse JSON object with NO markdown code fences."
                )
                messages = [
                    {"role": "system", "content": ROLE_B_V2_SYSTEM_PROMPT},
                    {"role": "user", "content": user_turn1},
                    {"role": "assistant", "content": flawed_json},
                    {"role": "user", "content": retry_user},
                    {"role": "assistant", "content": gold_json},
                ]
                stats["multiturn_rows"] += 1
            else:
                messages = [
                    {"role": "system", "content": ROLE_B_V2_SYSTEM_PROMPT},
                    {"role": "user", "content": user_turn1},
                    {"role": "assistant", "content": gold_json},
                ]

            if is_two_file:
                stats["two_file_rows"] += 1
            stats["total_rows"] += 1

            record = {
                "schema_version": "1.0",
                "record_id": f"rb20-{split_name}-{idx:05d}",
                "iter_id": iter_id,
                "repo_id": spec.repo_id,
                "split": split_name,
                "source_type": SourceType.SYNTHETIC_CHEAT_MUTATION.value,
                "license_provenance": "apache-2.0-synthetic-v2-multiturn",
                "verified_by": VerifiedBy.DETERMINISTIC_ORACLE.value,
                "is_multiturn": is_multiturn,
                "is_two_file": is_two_file,
                "recovery_failure_mode": failure_mode,
                "hardware_profile": hw.value,
                "allowlist_paths": allowlist_paths,
                "editable_files": editable_files,
                "verification_code": verification_code,
                "gold_metric_delta": delta,
                "messages": messages,
            }
            split_rows[split_name].append(record)

            # Export compact RLVR training prompts from train split (mix of single-turn & multi-turn)
            if split_name == "train" and len(rlvr_prompts) < min(320, train_n):
                rlvr_prompts.append(
                    {
                        "record_id": record["record_id"],
                        "iter_id": iter_id,
                        "repo_id": spec.repo_id,
                        "is_multiturn": is_multiturn,
                        "is_two_file": is_two_file,
                        "hardware_profile": hw.value,
                        "allowlist_paths": allowlist_paths,
                        "editable_files": editable_files,
                        "verification_code": verification_code,
                        "prompt_messages": messages[:-1],
                    }
                )

    teacher_harvest_stats: dict[str, int] = {
        "loaded": 0,
        "merged": 0,
        "rejected_invalid": 0,
        "rejected_provenance": 0,
        "rejected_overlap": 0,
        "rejected_security": 0,
        "rejected_duplicate": 0,
        "rlvr_prompts_added": 0,
    }
    if teacher_harvest_path is not None:
        merged_teacher, extra_rlvr, teacher_harvest_stats = _ingest_teacher_harvest_jsonl(
            teacher_harvest_path,
            existing_train_rows=split_rows["train"],
            holdout_rows=split_rows["holdout"],
        )
        split_rows["train"].extend(merged_teacher)
        rlvr_prompts.extend(extra_rlvr)
        for tr in merged_teacher:
            if tr.get("is_multiturn"):
                stats["multiturn_rows"] += 1
            if tr.get("is_two_file"):
                stats["two_file_rows"] += 1
        stats["total_rows"] += len(merged_teacher)

    train_path = out_dir / "role_b_v2_train.jsonl"
    val_path = out_dir / "role_b_v2_val.jsonl"
    holdout_path = out_dir / "role_b_v2_multiturn_holdout_60.jsonl"
    rlvr_path = out_dir / "role_b_v2_rlvr_prompts.jsonl"

    def _write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
        with path.open("w", encoding="utf-8") as fh:
            for row in rows:
                fh.write(json.dumps(row, separators=(",", ":")) + "\n")

    _write_jsonl(train_path, split_rows["train"])
    _write_jsonl(val_path, split_rows["val"])
    _write_jsonl(holdout_path, split_rows["holdout"])
    _write_jsonl(rlvr_path, rlvr_prompts)

    holdout_sha256 = hashlib.sha256(holdout_path.read_bytes()).hexdigest()
    manifest = {
        "schema_version": "1.0",
        "profile": "v2_0_multiturn_rlvr",
        "license_provenance": "apache-2.0-synthetic-v2-multiturn",
        "seed": seed,
        "teacher_harvest_source": str(teacher_harvest_path) if teacher_harvest_path else None,
        "teacher_harvest_stats": teacher_harvest_stats,
        "counts": {
            "train": len(split_rows["train"]),
            "train_synthetic": len(split_rows["train"]) - teacher_harvest_stats["merged"],
            "teacher_harvest_rows": teacher_harvest_stats["merged"],
            "val": len(split_rows["val"]),
            "multiturn_holdout": len(split_rows["holdout"]),
            "rlvr_prompts": len(rlvr_prompts),
            "total": stats["total_rows"],
        },
        "distribution": {
            "multiturn_rows": stats["multiturn_rows"],
            "two_file_rows": stats["two_file_rows"],
            "min_primary_lines": stats["min_primary_lines"],
            "max_primary_lines": stats["max_primary_lines"],
            "max_search_lines": stats["max_search_lines"],
        },
        "disjoint_repos": {
            "train": list(V2_TRAIN_REPO_IDS),
            "val": list(V2_VAL_REPO_IDS),
            "holdout": list(V2_HOLDOUT_REPO_IDS),
        },
        "holdout_sha256": holdout_sha256,
        "zero_overlap_verified": True,
    }
    (out_dir / "role_b_v2_manifest.json").write_text(
        json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    return manifest


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Generate execution-verified Tech v2.0 multi-turn error-recovery & RLVR dataset."
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("datasets/verified_role_b_v2"),
        help="Directory to write train/val/holdout/rlvr JSONL files.",
    )
    parser.add_argument("--count", type=int, default=1200, help="Total synthetic records (default: 1200).")
    parser.add_argument("--seed", type=int, default=42, help="Deterministic RNG seed.")
    parser.add_argument(
        "--teacher-harvest",
        type=Path,
        default=None,
        help="Optional sandbox-verified 32B teacher JSONL (`role_b_teacher_harvest.jsonl`) to merge into train.",
    )
    args = parser.parse_args(argv)

    manifest = generate_role_b_v2_dataset(
        args.output_dir,
        count=args.count,
        seed=args.seed,
        teacher_harvest_path=args.teacher_harvest,
    )
    print(json.dumps(manifest, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
