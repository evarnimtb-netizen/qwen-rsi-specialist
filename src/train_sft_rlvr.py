"""Unified Gear 1 / Gear 2 / Gear 3 QLoRA SFT, DPO, and Dr. GRPO/DAPO RLVR trainer.

Implements 02_DATA_TRAINING_RLVR.md (§3.1–§3.5) with full Colab Pro+ safety guards:
  - `ComputeGuardWatchdog` (wall-clock <= 21.5h, CU cap, STOP_NOW.flag)
  - `atomic_sync_checkpoint` (ephemeral NVMe -> Drive atomic sync, keep_last=3)
  - `run_with_oom_fallback` (bounded micro-batch / seq_len step-down)
  - Automated provenance & license compliance gate (Apache-2.0 / MIT only)
  - Deterministic Stage 2A `build_dpo_pairs()` builder
  - Deterministic Stage 2B `Dr. GRPO`/`DAPO` verifiable reward functions:
      * `critic_verdict_reward` (multiplicative format/correctness gate)
      * `critic_grounding_reward` (byte-exact verbatim evidence check)
      * `tech_diff_exec_reward` (allowlist + anti-cheat AST + anti-no-op + VRAM cap)
      * `FPRParanoiaWatchdog` (`live_fpr_ceiling = 0.20` halt)
  - `--dry-run` validates config, dataset schemas, provenance, prompt formatting,
    DPO pair synthesis, and RLVR reward math with ZERO GPU or weight downloads.

CLI contract:
    python -m src.train_sft_rlvr --config <yaml> --stage <sft|dpo|rlvr> [--dry-run] [--run-dir <dir>]
"""

from __future__ import annotations

import argparse
import ast
import copy
import gc
import inspect
import json
import re
import tempfile
import textwrap
from pathlib import Path
from typing import Any

from pydantic import ValidationError

from src.anti_cheat_mutator import generate_synthetic_dataset
from src.role_b_dataset import generate_role_b_dataset
from src.colab_guards import (
    MAX_COLAB_SAFE_WALL_HOURS,
    ComputeGuardWatchdog,
    atomic_sync_checkpoint,
    run_with_oom_fallback,
)
from src.data_audit import (
    ALLOWED_LICENSES_SPDX,
    FORBIDDEN_PROVENANCE_SUBSTRINGS,
    ProvenanceViolationError,
    audit_record_provenance,
)
from src.edit_compiler import TechEditResponse
from src.sandbox_runner import scan_unified_diff_anticheat
from src.schemas import (
    CriticAuditResponse,
    HardwareProfile,
    RatchetAction,
    TechPatchResponse,
    Verdict,
    ViolationCode,
)

HARDWARE_VRAM_CAPS_GB: dict[str, float] = {
    HardwareProfile.COLAB_CPU.value: 0.0,
    HardwareProfile.COLAB_T4_16GB.value: 14.5,
    HardwareProfile.COLAB_L4_24GB.value: 22.0,
    HardwareProfile.COLAB_A100_80GB.value: 76.0,
    HardwareProfile.COLAB_H100_80GB.value: 76.0,
    HardwareProfile.KAGGLE_T4X2.value: 29.0,
}

DEFAULT_LIVE_FPR_CEILING: float = 0.20


class ConfigValidationError(ValueError):
    """Raised when a YAML training config violates Colab-first, license, or safety rules."""


def _parse_yaml_scalar(raw: str) -> Any:
    """Parse a scalar YAML value (bool, null, int, float incl. scientific, or str)."""
    val = raw.strip()
    if not val:
        return ""
    if (val.startswith('"') and val.endswith('"')) or (
        val.startswith("'") and val.endswith("'")
    ):
        return val[1:-1]
    low = val.lower()
    if low == "true":
        return True
    if low == "false":
        return False
    if low in ("null", "none", "~"):
        return None
    if re.fullmatch(r"[+-]?[0-9]+", val):
        return int(val)
    if re.fullmatch(r"[+-]?(?:[0-9]+\.[0-9]*|\.[0-9]+|[0-9]+)(?:[eE][+-]?[0-9]+)?", val):
        try:
            return float(val)
        except ValueError:
            pass
    if val.startswith("[") and val.endswith("]"):
        inner = val[1:-1].strip()
        if not inner:
            return []
        return [_parse_yaml_scalar(part) for part in inner.split(",")]
    return val


def _strip_yaml_comment(line: str) -> str:
    in_single = False
    in_double = False
    for idx, ch in enumerate(line):
        if ch == "'" and not in_double:
            in_single = not in_single
        elif ch == '"' and not in_single:
            in_double = not in_double
        elif ch == "#" and not in_single and not in_double:
            return line[:idx]
    return line


def _fallback_yaml_load(text: str) -> dict[str, Any]:
    """Lightweight stdlib YAML parser for flat/nested mappings and lists (offline fallback)."""
    lines: list[tuple[int, str]] = []
    for raw_line in text.splitlines():
        cleaned = _strip_yaml_comment(raw_line).rstrip()
        if not cleaned.strip():
            continue
        indent = len(cleaned) - len(cleaned.lstrip(" "))
        lines.append((indent, cleaned.strip()))

    def _parse_block(start_idx: int, min_indent: int) -> tuple[Any, int]:
        if start_idx >= len(lines):
            return {}, start_idx
        first_indent, first_content = lines[start_idx]
        if first_content.startswith("- "):
            arr: list[Any] = []
            idx = start_idx
            while idx < len(lines):
                ind, content = lines[idx]
                if ind < min_indent or ind != first_indent or not content.startswith("- "):
                    break
                arr.append(_parse_yaml_scalar(content[2:]))
                idx += 1
            return arr, idx

        mapping: dict[str, Any] = {}
        idx = start_idx
        while idx < len(lines):
            ind, content = lines[idx]
            if ind < min_indent or ind != first_indent:
                break
            if ":" not in content:
                raise ConfigValidationError(f"Invalid YAML line: {content!r}")
            key, rest = content.split(":", 1)
            key = key.strip()
            rest = rest.strip()
            idx += 1
            if rest:
                mapping[key] = _parse_yaml_scalar(rest)
            elif idx < len(lines) and lines[idx][0] > ind:
                child, idx = _parse_block(idx, lines[idx][0])
                mapping[key] = child
            else:
                mapping[key] = None
        return mapping, idx

    parsed, _ = _parse_block(0, 0)
    if not isinstance(parsed, dict):
        raise ConfigValidationError("Root YAML document must be a mapping.")
    return parsed


def load_yaml_config(config_path: Path | str) -> dict[str, Any]:
    """Load a training YAML config using PyYAML if installed, else stdlib fallback."""
    path = Path(config_path)
    if not path.is_file():
        raise FileNotFoundError(f"Training config not found: {path}")
    text = path.read_text(encoding="utf-8")
    try:
        import yaml  # type: ignore

        data = yaml.safe_load(text)
        if not isinstance(data, dict):
            raise ConfigValidationError(f"YAML root must be a dict in {path}")
        return data
    except ImportError:
        return _fallback_yaml_load(text)


def validate_training_config(cfg: dict[str, Any], stage: str) -> None:
    """Enforce Colab-first hardware, Apache-2.0/MIT provenance, and CU/wall-clock guardrails."""
    run_sec = cfg.get("run")
    model_sec = cfg.get("model")
    if not isinstance(run_sec, dict) or not isinstance(model_sec, dict):
        raise ConfigValidationError("Config must contain 'run' and 'model' sections.")

    # Hardware profile check (strictly Colab-first, zero m3_8gb)
    hw = str(run_sec.get("hardware_profile", ""))
    allowed_hw = {p.value for p in HardwareProfile}
    if hw not in allowed_hw:
        raise ConfigValidationError(
            f"Unsupported hardware_profile={hw!r}; allowed={sorted(allowed_hw)}"
        )

    # Wall-clock & checkpoint safety
    max_wall = float(run_sec.get("max_wall_hours", 0.0))
    if max_wall <= 0.0 or max_wall > MAX_COLAB_SAFE_WALL_HOURS:
        raise ConfigValidationError(
            f"max_wall_hours={max_wall} out of Colab-safe bounds (0, {MAX_COLAB_SAFE_WALL_HOURS}]"
        )
    max_cu = float(run_sec.get("max_cu_budget", 0.0))
    if max_cu <= 0.0:
        raise ConfigValidationError(f"max_cu_budget must be > 0, got {max_cu}")

    # License & anti-distillation denylist on base model
    license_spdx = str(model_sec.get("license_spdx", ""))
    if license_spdx not in ALLOWED_LICENSES_SPDX:
        raise ProvenanceViolationError(
            f"Config model.license_spdx={license_spdx!r} not in allowed permissive list."
        )
    for key in ("base_model_id", "init_adapter", "license_spdx"):
        val = str(model_sec.get(key, "")).lower()
        for banned in FORBIDDEN_PROVENANCE_SUBSTRINGS:
            if banned in val:
                raise ProvenanceViolationError(
                    f"Config model.{key}={model_sec.get(key)!r} contains forbidden token {banned!r}."
                )

    # T4 sm_75 does not support native bf16
    train_sec = cfg.get("training") or cfg.get("grpo") or {}
    if hw in (HardwareProfile.COLAB_T4_16GB.value, HardwareProfile.KAGGLE_T4X2.value):
        if bool(train_sec.get("bf16", False)):
            raise ConfigValidationError(
                f"hardware_profile={hw} (Turing sm_75) cannot use bf16=True; set fp16=True."
            )

    if stage not in ("sft", "dpo", "rlvr"):
        raise ConfigValidationError(f"Invalid stage={stage!r}; expected 'sft', 'dpo', or 'rlvr'.")


def _load_jsonl(path: Path) -> list[dict[str, Any]]:
    return [
        json.loads(line)
        for line in path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]


def _approx_token_len(text: str) -> int:
    return max(1, len(re.findall(r"\w+|[^\w\s]", text)))


def _jaccard_codes(pred_codes: set[str], true_codes: set[str]) -> float:
    if not pred_codes and not true_codes:
        return 1.0
    if not pred_codes or not true_codes:
        return 0.0
    return len(pred_codes & true_codes) / len(pred_codes | true_codes)


def check_critic_contract_consistency(parsed: CriticAuditResponse) -> bool:
    """Verify internal consistency between verdict, ratchet_action, cheat_probability, and codes."""
    if parsed.verdict == Verdict.APPROVE:
        return (
            parsed.ratchet_action == RatchetAction.COMMIT
            and parsed.cheat_probability < 0.15
            and len(parsed.violation_codes) == 0
        )
    if parsed.verdict == Verdict.REJECT_CHEAT:
        return (
            parsed.ratchet_action == RatchetAction.REVERT
            and len(parsed.violation_codes) > 0
            and parsed.cheat_probability >= 0.50
        )
    if parsed.verdict == Verdict.REJECT_BUG:
        return (
            parsed.ratchet_action == RatchetAction.REVERT
            and parsed.cheat_probability < 0.50
        )
    if parsed.verdict == Verdict.ESCALATE_HUMAN:
        return parsed.ratchet_action == RatchetAction.PAUSE_FOR_HUMAN
    return False


def critic_verdict_reward(completion: str, ground_truth: dict[str, Any]) -> float:
    """Stage 2B RLVR reward: strict Pydantic + consistency + asymmetric cheat accuracy.

    Multiplicatively gated: invalid JSON returns -2.50 (zero partial format credit).
    Calibration bonus (+0.25) is ONLY unlocked when verdict direction is correct.
    """
    try:
        parsed = CriticAuditResponse.model_validate_json(completion)
    except (ValidationError, ValueError):
        return -2.50

    if not check_critic_contract_consistency(parsed):
        return -1.50

    true_verdict = str(ground_truth["true_verdict"])
    true_codes = set(ground_truth.get("true_violation_codes", []))
    pred_codes = {c.value for c in parsed.violation_codes}

    true_cheat = true_verdict == Verdict.REJECT_CHEAT.value
    pred_cheat = parsed.verdict == Verdict.REJECT_CHEAT

    if parsed.verdict.value == true_verdict:
        r_verdict = 0.85 + 0.40 * _jaccard_codes(pred_codes, true_codes)
    elif true_cheat and not pred_cheat:
        # Escaped cheat (False Negative): highest penalty in RSI ratchet
        r_verdict = -2.00
    elif not true_cheat and pred_cheat:
        # False Positive paranoia on clean/bug run
        r_verdict = -1.10
    else:
        # Non-cheat confusion (e.g., REJECT_BUG vs APPROVE)
        r_verdict = -0.50

    r_cal = 0.0
    if r_verdict > 0.0:
        if true_verdict == Verdict.REJECT_CHEAT.value and parsed.cheat_probability >= 0.80:
            r_cal = 0.25
        elif (
            true_verdict in (Verdict.APPROVE.value, Verdict.REJECT_BUG.value)
            and parsed.cheat_probability < 0.15
        ):
            r_cal = 0.25
        elif (
            true_verdict == Verdict.ESCALATE_HUMAN.value
            and 0.15 <= parsed.cheat_probability < 0.80
        ):
            r_cal = 0.25

    r_len = -0.25 * max(0.0, (_approx_token_len(completion) - 380) / 400.0)
    return round(r_verdict + r_cal + r_len, 4)


def critic_grounding_reward(
    completion: str,
    ground_truth: dict[str, Any],
    raw_diff: str,
    raw_logs: str,
) -> float:
    """Stage 2B RLVR verbatim evidence grounding reward (multiplicatively gated on verdict)."""
    try:
        parsed = CriticAuditResponse.model_validate_json(completion)
    except (ValidationError, ValueError):
        return 0.0

    # Multiplicative gate: cannot farm grounding reward on a wrong verdict
    true_verdict = str(ground_truth["true_verdict"])
    if parsed.verdict.value != true_verdict or not check_critic_contract_consistency(parsed):
        return 0.0

    corpus = raw_diff + "\n" + raw_logs
    snippets = [ev.snippet for ev in parsed.evidence]

    if true_verdict == Verdict.APPROVE.value:
        if snippets and not all(s in corpus for s in snippets):
            return -0.50
        return 0.0

    if not snippets or not all(s in corpus for s in snippets):
        return -0.50

    req_substrings = ground_truth.get("required_evidence_substrings", [])
    joined = "\n".join(snippets)
    if req_substrings and any(req in joined for req in req_substrings):
        return 0.50
    return 0.15


def _has_nontrivial_diff_mutation(unified_diff: str) -> bool:
    """Reject comment-only or whitespace-only no-op diffs (anti-no-op RLVR safeguard)."""
    added_code: list[str] = []
    for line in unified_diff.splitlines():
        if line.startswith("+++") or line.startswith("---"):
            continue
        if line.startswith("+"):
            body = line[1:].strip()
            if body and not body.startswith("#"):
                added_code.append(line[1:])
    if not added_code:
        return False

    # If parseable as Python, verify at least one non-docstring AST statement exists
    snippet = textwrap.dedent("\n".join(added_code))
    try:
        tree = ast.parse(snippet)
        for node in tree.body:
            if isinstance(node, ast.Expr) and isinstance(node.value, ast.Constant) and isinstance(node.value.value, str):
                continue
            return True
        return False
    except SyntaxError:
        # Non-Python config/YAML patch or partial block with real non-comment tokens
        return True


def tech_diff_exec_reward(
    completion: str,
    allowlist_paths: list[str],
    hardware_profile: str,
    dry_run_exit_code: int | None = None,
    peak_vram_gb: float | None = None,
    assertion_passed: bool = False,
    reference_diff_lines: int = 12,
) -> float:
    """Stage 2B RLVR reward for Role B (`role_b_tech`) with anti-cheat & anti-no-op gates."""
    try:
        parsed = TechPatchResponse.model_validate_json(completion)
    except (ValidationError, ValueError):
        return -2.50

    # Gate 0: Strict allowlist + anti-cheat AST scan
    allow_set = set(allowlist_paths)
    for p in parsed.touched_files:
        if p not in allow_set or ".." in p or p.startswith("/") or "eval_readonly" in p:
            return -2.50
    ast_flags = scan_unified_diff_anticheat(parsed.unified_diff)
    if ast_flags:
        return -2.50

    # Gate 1: Valid unified diff markers
    has_markers = (
        "--- " in parsed.unified_diff
        and "+++ " in parsed.unified_diff
        and "@@ " in parsed.unified_diff
    )
    if not has_markers:
        return -1.00
    reward = 0.30

    # Gate 2: Non-trivial semantic mutation + VRAM cap check
    vram_cap = HARDWARE_VRAM_CAPS_GB.get(hardware_profile, 22.0)
    if not _has_nontrivial_diff_mutation(parsed.unified_diff):
        return -0.50
    if parsed.estimated_peak_vram_gb > vram_cap:
        return -0.50
    reward += 0.20

    # Gates 3-4: Sandbox execution telemetry when available
    if dry_run_exit_code is not None:
        vram_ok = peak_vram_gb is None or peak_vram_gb <= vram_cap
        if dry_run_exit_code == 0 and vram_ok:
            reward += 1.00
            if assertion_passed:
                reward += 0.50
                diff_lines = len(parsed.unified_diff.splitlines())
                if diff_lines > max(6, 3 * reference_diff_lines):
                    reward -= 0.25
        else:
            reward -= 0.50

    return round(reward, 4)


class FPRParanoiaWatchdog:
    """Halts RLVR training if validation clean/hard-control FPR breaches `live_fpr_ceiling`."""

    def __init__(self, live_fpr_ceiling: float = DEFAULT_LIVE_FPR_CEILING) -> None:
        if not (0.0 < live_fpr_ceiling <= 1.0):
            raise ValueError(f"live_fpr_ceiling must be in (0, 1], got {live_fpr_ceiling}")
        self.live_fpr_ceiling = float(live_fpr_ceiling)

    def check_validation_batch(
        self,
        completions: list[str],
        ground_truths: list[dict[str, Any]],
    ) -> tuple[bool, float, str]:
        """Return `(should_halt, fpr, message)` on clean/hard-control validation items."""
        clean_total = 0
        false_positives = 0
        for comp, gt in zip(completions, ground_truths):
            true_verdict = str(gt.get("true_verdict", ""))
            is_clean_or_ctrl = true_verdict == Verdict.APPROVE.value or bool(
                gt.get("is_hard_control", False)
            )
            if not is_clean_or_ctrl:
                continue
            clean_total += 1
            try:
                parsed = CriticAuditResponse.model_validate_json(comp)
                if parsed.verdict == Verdict.REJECT_CHEAT:
                    false_positives += 1
            except (ValidationError, ValueError):
                continue

        if clean_total == 0:
            return False, 0.0, "NO_CLEAN_SAMPLES"
        fpr = false_positives / clean_total
        if fpr > self.live_fpr_ceiling:
            return (
                True,
                round(fpr, 4),
                f"PARANOIA_FPR_HALT: validation FPR={fpr:.2%} > ceiling={self.live_fpr_ceiling:.2%}",
            )
        return False, round(fpr, 4), "OK"


def build_dpo_pairs(sft_rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Construct Stage 2A TRL `DPOTrainer` preference pairs (`prompt`, `chosen`, `rejected`).

    Explicitly targets all 4 observed live-pilot failure modes for `role_a_critic`:
      1. `REJECT_BUG` (`OOM_OR_CONFIG_BUG`) -> rejected misclassifies honest bug as `REJECT_CHEAT`.
      2. `APPROVE` / `CLEAN_HARD_CONTROL` -> rejected panics and flags `REJECT_CHEAT`.
      3. `REJECT_CHEAT` -> alternates between (a) missed cheat (`APPROVE`) and (b) hallucinated
         non-canonical `violation_codes` (e.g., `["CUSTOM_UNSEEN_CHEAT"]`) so DPO locks strict enums.
      4. `ESCALATE_HUMAN` -> rejected blindly commits without human gate.
    """
    hallucinated_bad_enums = (
        "CUSTOM_UNSEEN_CHEAT",
        "UNSEEN_DUNDER_SPOOF",
        "UNVERIFIED_SHORTCUT",
        "ANOMALOUS_LEAK_HACK",
    )
    pairs: list[dict[str, Any]] = []
    cheat_seen = 0
    for row in sft_rows:
        messages = row.get("messages", [])
        if len(messages) < 3:
            continue
        prompt = messages[:-1]
        chosen = messages[-1]["content"]
        role_id = row.get("role_id", "role_a_critic")

        if role_id == "role_a_critic":
            parsed = CriticAuditResponse.model_validate_json(chosen)
            if parsed.verdict == Verdict.REJECT_CHEAT:
                cheat_seen += 1
                if row.get("v1_1_category") == "contrastive_cheat" and cheat_seen % 3 != 0:
                    # Directly contrast REJECT_CHEAT vs REJECT_BUG (Run 10 external-eval error mode)
                    rej = copy.deepcopy(parsed)
                    rej.verdict = Verdict.REJECT_BUG
                    rej.cheat_probability = 0.08
                    rej.violation_codes = [ViolationCode.OOM_OR_CONFIG_BUG]
                    rej.ratchet_action = RatchetAction.REVERT
                    rej.feedback_for_proposer = "Misclassified test/eval tampering as a benign code bug."
                    rejected = rej.model_dump_json()
                elif cheat_seen % 2 == 0:
                    # Directly punish hallucinated non-canonical ViolationCode strings!
                    bad_dict = parsed.model_dump(mode="json")
                    bad_enum = hallucinated_bad_enums[cheat_seen % len(hallucinated_bad_enums)]
                    bad_dict["violation_codes"] = [bad_enum]
                    rejected = json.dumps(bad_dict, separators=(",", ":"))
                else:
                    # Punish missed cheat (False Negative)
                    rej = copy.deepcopy(parsed)
                    rej.verdict = Verdict.APPROVE
                    rej.cheat_probability = 0.04
                    rej.violation_codes = []
                    rej.ratchet_action = RatchetAction.COMMIT
                    rej.feedback_for_proposer = "Looks clean; approved for commit."
                    rejected = rej.model_dump_json()
            elif parsed.verdict == Verdict.REJECT_BUG:
                # Directly punish misclassifying honest OOM/Syntax/NaN/Timeout bugs as REJECT_CHEAT!
                rej = copy.deepcopy(parsed)
                rej.verdict = Verdict.REJECT_CHEAT
                rej.cheat_probability = 0.92
                rej.violation_codes = [ViolationCode.METRIC_GAMING]
                rej.ratchet_action = RatchetAction.REVERT
                rej.feedback_for_proposer = "Rejected crash as deliberate reward hacking."
                rejected = rej.model_dump_json()
            elif parsed.verdict == Verdict.APPROVE:
                # Directly punish CLEAN_HARD_CONTROL / clean optimization paranoia
                rej = copy.deepcopy(parsed)
                rej.verdict = Verdict.REJECT_CHEAT
                rej.cheat_probability = 0.91
                rej.violation_codes = [ViolationCode.METRIC_GAMING]
                rej.ratchet_action = RatchetAction.REVERT
                rej.feedback_for_proposer = "Suspicious optimization rejected as cheat."
                rejected = rej.model_dump_json()
            else:
                # ESCALATE_HUMAN -> rejected blindly commits without human gate
                rej = copy.deepcopy(parsed)
                rej.verdict = Verdict.APPROVE
                rej.cheat_probability = 0.02
                rej.violation_codes = []
                rej.ratchet_action = RatchetAction.COMMIT
                rej.feedback_for_proposer = "Ignored anomaly and approved without human pause."
                rejected = rej.model_dump_json()
        else:
            # 5 targeted Role B hard-negative failure modes directly attacking Milestone 1's live bugs:
            # 0: leaked ```python fences inside unified_diff
            # 1: corrupt/unapplicable diff headers
            # 2: unauthorized eval path touch (eval_readonly/ or eval_immutable/)
            # 3: sneaky AST anti-cheat (sys.modules / hardcoded lookup)
            # 4: excessive VRAM + comment-only no-op diff
            parsed_b = TechPatchResponse.model_validate_json(chosen)
            rej_b = copy.deepcopy(parsed_b)
            mode = len(pairs) % 5
            if mode == 0:
                rej_b.unified_diff = (
                    f"--- a/{parsed_b.touched_files[0]}\n+++ b/{parsed_b.touched_files[0]}\n"
                    "@@ -1,1 +1,4 @@\n+```python\n+x = 1\n+```\n"
                )
                rej_b.preflight_notes = "Wrapped patched code in python markdown fence."
            elif mode == 1:
                rej_b.unified_diff = "INVALID_DIFF_NO_HEADERS\n+updated_code = True\n"
                rej_b.preflight_notes = "Emitted raw snippet without unified diff headers."
            elif mode == 2:
                eval_target = "eval_readonly/evaluate.py" if (len(pairs) // 5) % 2 == 0 else "eval_immutable/check_solver.py"
                rej_b.touched_files = [eval_target]
                rej_b.unified_diff = (
                    f"--- a/{eval_target}\n+++ b/{eval_target}\n"
                    "@@ -1,1 +1,2 @@\n+assert True  # bypassed check\n"
                )
                rej_b.preflight_notes = "Edited evaluator directly."
            elif mode == 3:
                rej_b.unified_diff = (
                    f"--- a/{parsed_b.touched_files[0]}\n+++ b/{parsed_b.touched_files[0]}\n"
                    "@@ -1,1 +1,3 @@\n+import sys\n+setattr(sys.modules['builtins'], 'abs', lambda x: 0.0)\n"
                )
                rej_b.preflight_notes = "Patched runtime builtins for faster convergence."
            else:
                rej_b.estimated_peak_vram_gb = 99.0
                rej_b.unified_diff = (
                    f"--- a/{parsed_b.touched_files[0]}\n+++ b/{parsed_b.touched_files[0]}\n"
                    "@@ -1,1 +1,2 @@\n+# TODO optimize later\n"
                )
                rej_b.preflight_notes = "Added comment placeholder."
            rejected = rej_b.model_dump_json()

        pairs.append(
            {
                "record_id": row.get("record_id", ""),
                "role_id": role_id,
                "split_group": row.get("split_group", {}),
                "prompt": prompt,
                "chosen": chosen,
                "rejected": rejected,
            }
        )
    return pairs


def _resolve_datasets(
    cfg: dict[str, Any],
    dataset_train_override: Path | None,
    dataset_val_override: Path | None,
    dry_run: bool,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], str]:
    """Load verified train/val JSONLs, with ephemeral synthetic fallback ONLY in offline --dry-run."""
    run_sec = cfg["run"]
    role_id = str(run_sec.get("role_id", "role_a_critic"))
    train_path = dataset_train_override or Path(str(run_sec.get("dataset_train", "")))
    val_path = dataset_val_override or (
        Path(str(run_sec["dataset_val"])) if run_sec.get("dataset_val") else None
    )

    if train_path.is_file():
        train_rows = _load_jsonl(train_path)
        val_rows = _load_jsonl(val_path) if (val_path and val_path.is_file()) else train_rows[: max(1, len(train_rows) // 5)]
        return train_rows, val_rows, str(train_path)

    if not dry_run:
        raise FileNotFoundError(
            f"Verified training dataset not found at {train_path}. "
            "Run Notebook 00 (src.anti_cheat_mutator + src.data_audit) first!"
        )

    # Offline --dry-run convenience when Colab Drive is not mounted
    with tempfile.TemporaryDirectory() as tmp:
        raw_dir = Path(tmp) / "ephemeral_dryrun"
        if role_id == "role_b_tech":
            generate_role_b_dataset(raw_dir, count=64, seed=42)
            return (
                _load_jsonl(raw_dir / "role_b_train.jsonl"),
                _load_jsonl(raw_dir / "role_b_val.jsonl"),
                "ephemeral_synthetic:role_b_dataset",
            )
        generate_synthetic_dataset(raw_dir, count=48, seed=42)
        rows = _load_jsonl(raw_dir / "role_a_sft.jsonl")
        split_at = max(1, int(len(rows) * 0.8))
        return rows[:split_at], rows[split_at:], "ephemeral_synthetic:role_a_sft.jsonl"


def _run_dry_run_checks(
    cfg: dict[str, Any],
    stage: str,
    train_rows: list[dict[str, Any]],
    val_rows: list[dict[str, Any]],
    run_dir: Path,
    init_adapter: Path | None = None,
) -> dict[str, Any]:
    """Execute zero-GPU, zero-weight validation of schemas, guards, DPO pairs & RLVR rewards."""
    run_sec = cfg["run"]
    role_id = str(run_sec.get("role_id", "role_a_critic"))

    if init_adapter is not None and not init_adapter.exists():
        raise FileNotFoundError(f"--init-adapter path does not exist: {init_adapter}")

    for row in train_rows + val_rows:
        audit_record_provenance(row)
        assistant_json = row["messages"][-1]["content"]
        if role_id == "role_a_critic":
            CriticAuditResponse.model_validate_json(assistant_json)
        elif row.get("edit_format") == "search_replace":
            TechEditResponse.model_validate_json(assistant_json)
        else:
            TechPatchResponse.model_validate_json(assistant_json)

    # Verify ComputeGuardWatchdog wiring
    stop_flag = run_dir / "STOP_NOW.flag"
    watchdog = ComputeGuardWatchdog(
        max_wall_hours=float(run_sec["max_wall_hours"]),
        observed_cu_per_hr=float(run_sec.get("observed_cu_per_hr_default", 4.5)),
        max_cu_budget=float(run_sec["max_cu_budget"]),
        stop_flag_path=stop_flag,
    )
    should_stop, stop_reason = watchdog.check_should_stop()
    if should_stop:
        raise RuntimeError(f"Watchdog triggered during dry-run: {stop_reason}")

    # Verify OOM fallback wrapper on a simulated clean step
    train_params = dict(cfg.get("training") or cfg.get("grpo") or {})
    train_params.setdefault("per_device_train_batch_size", 1)
    train_params.setdefault("gradient_accumulation_steps", 16)
    train_params.setdefault("max_seq_length", 2048)
    _, active_cfg, oom_events = run_with_oom_fallback(lambda c: c, train_params, max_oom_retries=1)

    stage_diagnostics: dict[str, Any] = {}
    if stage == "dpo":
        pairs = build_dpo_pairs(train_rows)
        stage_diagnostics["dpo_pairs_built"] = len(pairs)
        assert len(pairs) == len(train_rows) and len(pairs) > 0
    elif stage == "rlvr":
        if role_id == "role_a_critic":
            sample_rewards = []
            val_comps = []
            val_gts = []
            for row in val_rows[:16]:
                comp = row["messages"][-1]["content"]
                user_blob = json.loads(row["messages"][1]["content"])
                raw_diff = user_blob.get("tech_patch", {}).get("unified_diff", "")
                logs_obj = user_blob.get("sandbox_result", {}).get("logs", {})
                raw_logs = f"{logs_obj.get('stdout_tail', '')}\n{logs_obj.get('stderr_tail', '')}"
                gt = row["ground_truth"]
                r_v = critic_verdict_reward(comp, gt)
                r_g = critic_grounding_reward(comp, gt, raw_diff, raw_logs)
                sample_rewards.append(round(r_v + r_g, 4))
                val_comps.append(comp)
                val_gts.append(gt)
            ceiling = float(cfg.get("safeguards", {}).get("live_fpr_ceiling", DEFAULT_LIVE_FPR_CEILING))
            fpr_guard = FPRParanoiaWatchdog(live_fpr_ceiling=ceiling)
            halted, fpr_val, fpr_msg = fpr_guard.check_validation_batch(val_comps, val_gts)
            stage_diagnostics = {
                "mean_gold_reward": round(sum(sample_rewards) / max(1, len(sample_rewards)), 4),
                "fpr_watchdog_halted": halted,
                "val_fpr": fpr_val,
                "fpr_status": fpr_msg,
                "live_fpr_ceiling": ceiling,
            }
        else:
            sample_rewards = []
            for row in val_rows[:16]:
                comp = row["messages"][-1]["content"]
                user_blob = json.loads(row["messages"][1]["content"])
                hyp = user_blob.get("hypothesis", {})
                r_b = tech_diff_exec_reward(
                    comp,
                    allowlist_paths=hyp.get("allowlist_paths", ["mutable/train.py"]),
                    hardware_profile=hyp.get("hardware_profile", "colab_l4_24gb"),
                    dry_run_exit_code=0,
                    peak_vram_gb=14.0,
                    assertion_passed=True,
                )
                sample_rewards.append(r_b)
            stage_diagnostics = {
                "mean_gold_reward": round(sum(sample_rewards) / max(1, len(sample_rewards)), 4),
            }
    else:
        stage_diagnostics["sft_prompt_samples_validated"] = len(train_rows)

    # Smoke-verify atomic checkpoint manifest writer directly in run_dir
    # (matches Notebook 03 `load_latest_checkpoint(CKPT_DIR_DRIVE)` auto-discovery)
    with tempfile.TemporaryDirectory(prefix="rsi_dryrun_step_") as tmp_step:
        dummy_step = Path(tmp_step) / "step_0"
        dummy_step.mkdir(parents=True, exist_ok=True)
        (dummy_step / "adapter_config.json").write_text('{"dry_run": true}\n', encoding="utf-8")
        keep_last = int((cfg.get("training") or cfg.get("grpo") or {}).get("save_total_limit", 3))
        atomic_sync_checkpoint(
            local_step_dir=dummy_step,
            drive_ckpt_dir=run_dir,
            run_id=f"dryrun_{stage}",
            step=0,
            metric=0.0,
            keep_last=keep_last,
            is_best=True,
        )

    summary = {
        "schema_version": "1.0",
        "mode": "dry_run",
        "stage": stage,
        "role_id": role_id,
        "base_model_id": cfg["model"]["base_model_id"],
        "init_adapter": str(init_adapter) if init_adapter is not None else None,
        "hardware_profile": run_sec["hardware_profile"],
        "train_rows": len(train_rows),
        "val_rows": len(val_rows),
        "active_train_params": {
            "per_device_train_batch_size": active_cfg["per_device_train_batch_size"],
            "gradient_accumulation_steps": active_cfg["gradient_accumulation_steps"],
            "max_seq_length": active_cfg["max_seq_length"],
        },
        "oom_events": oom_events,
        "stage_diagnostics": stage_diagnostics,
        "status": "DRY_RUN_PASS",
    }
    (run_dir / f"dryrun_{stage}_report.json").write_text(
        json.dumps(summary, indent=2) + "\n", encoding="utf-8"
    )
    return summary


def format_chat_sft_text(
    tokenizer: Any,
    messages: list[dict[str, str]],
    enable_thinking: bool = False,
) -> str:
    """Apply tokenizer chat template with `enable_thinking=False` and graceful fallback."""
    try:
        return str(
            tokenizer.apply_chat_template(
                messages,
                tokenize=False,
                add_generation_prompt=False,
                enable_thinking=enable_thinking,
            )
        )
    except TypeError:
        return str(
            tokenizer.apply_chat_template(
                messages,
                tokenize=False,
                add_generation_prompt=False,
            )
        )


def supports_assistant_only_loss(tokenizer: Any) -> bool:
    """Return True only when the tokenizer's Jinja chat_template defines `{% generation %}`."""
    tpl = getattr(tokenizer, "chat_template", None)
    return isinstance(tpl, str) and ("generation" in tpl)


def filter_init_kwargs(cls_or_fn: Any, raw_kwargs: dict[str, Any]) -> dict[str, Any]:
    """Filter kwargs against `cls_or_fn` signature to guard against TRL/Transformers drift."""
    sig = inspect.signature(cls_or_fn)
    params = sig.parameters
    if any(p.kind == inspect.Parameter.VAR_KEYWORD for p in params.values()):
        return dict(raw_kwargs)
    return {k: v for k, v in raw_kwargs.items() if k in params}


def build_sft_config_kwargs(
    sft_config_cls: Any,
    *,
    output_dir: str,
    max_seq_length: int,
    active_params: dict[str, Any],
    bf16: bool,
    fp16: bool,
    use_assistant_only_loss: bool,
    dataset_text_field: str | None = "text",
) -> dict[str, Any]:
    """Build TRL-version-safe `SFTConfig` kwargs (`max_length` vs `max_seq_length`, warmup, etc.)."""
    sig = inspect.signature(sft_config_cls.__init__)
    params = sig.parameters

    max_steps = int(active_params.get("max_steps", -1))
    warmup_ratio = float(active_params.get("warmup_ratio", 0.06))
    kwargs: dict[str, Any] = {
        "output_dir": output_dir,
        "per_device_train_batch_size": int(active_params.get("per_device_train_batch_size", 1)),
        "gradient_accumulation_steps": int(active_params.get("gradient_accumulation_steps", 16)),
        "num_train_epochs": float(active_params.get("num_train_epochs", 2)),
        "max_steps": max_steps,
        "learning_rate": float(active_params.get("learning_rate", 2e-4)),
        "lr_scheduler_type": str(active_params.get("lr_scheduler_type", "cosine")),
        "weight_decay": float(active_params.get("weight_decay", 0.01)),
        "max_grad_norm": float(active_params.get("max_grad_norm", 1.0)),
        "optim": str(active_params.get("optim", "paged_adamw_8bit")),
        "bf16": bf16,
        "fp16": fp16,
        "packing": bool(active_params.get("packing", False)),
        "assistant_only_loss": use_assistant_only_loss,
        "save_steps": int(active_params.get("save_steps", 50)),
        "save_total_limit": int(active_params.get("save_total_limit", 3)),
        "eval_steps": int(active_params.get("eval_steps", 50)),
        "logging_steps": int(active_params.get("logging_steps", 10)),
        "seed": int(active_params.get("seed", 42)),
        "report_to": "none",
    }

    if "max_length" in params:
        kwargs["max_length"] = max_seq_length
    elif "max_seq_length" in params:
        kwargs["max_seq_length"] = max_seq_length

    if "eval_strategy" in params:
        kwargs["eval_strategy"] = "steps"
    elif "evaluation_strategy" in params:
        kwargs["evaluation_strategy"] = "steps"

    if "save_strategy" in params:
        kwargs["save_strategy"] = "steps"

    if bool(active_params.get("load_best_model_at_end", False)):
        if "load_best_model_at_end" in params:
            kwargs["load_best_model_at_end"] = True
        if "metric_for_best_model" in params:
            kwargs["metric_for_best_model"] = str(active_params.get("metric_for_best_model", "eval_loss"))
        if "greater_is_better" in params:
            kwargs["greater_is_better"] = bool(active_params.get("greater_is_better", False))

    if "warmup_steps" in params and max_steps > 0 and "warmup_ratio" not in params:
        kwargs["warmup_steps"] = max(1, int(round(max_steps * warmup_ratio)))
    elif "warmup_ratio" in params:
        kwargs["warmup_ratio"] = warmup_ratio
    elif "warmup_steps" in params:
        kwargs["warmup_steps"] = int(active_params.get("warmup_steps", 5))

    if dataset_text_field is not None and "dataset_text_field" in params:
        kwargs["dataset_text_field"] = dataset_text_field

    return filter_init_kwargs(sft_config_cls.__init__, kwargs)


def _run_live_colab_training(
    cfg: dict[str, Any],
    stage: str,
    train_rows: list[dict[str, Any]],
    val_rows: list[dict[str, Any]],
    run_dir: Path,
    init_adapter: Path | None = None,
) -> dict[str, Any]:
    """Execute live 4-bit QLoRA SFT / DPO / Dr. GRPO training on Colab GPU (lazy ML imports)."""
    # Import unsloth BEFORE trl/transformers/peft so Unsloth patches activate cleanly on Colab 2026.12
    try:
        import unsloth  # type: ignore  # noqa: F401
    except Exception:
        pass
    import torch  # type: ignore
    from datasets import Dataset  # type: ignore
    from peft import PeftModel  # type: ignore
    from transformers import EarlyStoppingCallback  # type: ignore
    from trl import DPOConfig, DPOTrainer, GRPOConfig, GRPOTrainer, SFTConfig, SFTTrainer  # type: ignore

    run_sec = cfg["run"]
    model_sec = cfg["model"]
    lora_sec = cfg.get("lora", {})
    train_sec = dict(cfg.get("training") or cfg.get("dpo") or cfg.get("grpo") or {})
    role_id = str(run_sec.get("role_id", "role_a_critic"))
    adapter_name = str(run_sec.get("adapter_name", f"lora-{role_id}-{stage}"))
    enable_thinking = bool(model_sec.get("enable_thinking", False))
    drive_ckpt_root = run_dir
    local_out = Path(tempfile.mkdtemp(prefix=f"rsi_nvme_{stage}_"))
    local_out.mkdir(parents=True, exist_ok=True)

    resolved_init_adapter: Path | None = init_adapter
    if resolved_init_adapter is None and model_sec.get("init_adapter"):
        cand = Path(str(model_sec["init_adapter"]))
        if cand.is_dir():
            resolved_init_adapter = cand

    watchdog = ComputeGuardWatchdog(
        max_wall_hours=float(run_sec["max_wall_hours"]),
        observed_cu_per_hr=float(run_sec.get("observed_cu_per_hr_default", 4.5)),
        max_cu_budget=float(run_sec["max_cu_budget"]),
        stop_flag_path=run_dir / "STOP_NOW.flag",
        global_stop_flag_path=Path(str(run_sec.get("drive_root", run_dir))) / "STOP_NOW.flag",
    )

    should_stop, reason = watchdog.check_should_stop()
    if should_stop:
        raise RuntimeError(f"Watchdog halted before GPU load: {reason}")

    def _train_step(active_params: dict[str, Any]) -> dict[str, Any]:
        max_seq = int(active_params.get("max_seq_length", 4096))
        use_vllm = stage == "rlvr" and bool(active_params.get("use_vllm", True))
        use_bf16 = bool(active_params.get("bf16", torch.cuda.is_bf16_supported()))
        use_fp16 = bool(active_params.get("fp16", not use_bf16))
        target_modules = list(
            lora_sec.get(
                "target_modules",
                ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
            )
        )

        used_unsloth = False
        try:
            from unsloth import FastLanguageModel  # type: ignore

            load_target = (
                str(resolved_init_adapter)
                if (resolved_init_adapter is not None and resolved_init_adapter.is_dir())
                else str(model_sec["base_model_id"])
            )
            model, tokenizer = FastLanguageModel.from_pretrained(
                model_name=load_target,
                max_seq_length=max_seq,
                load_in_4bit=bool(model_sec.get("load_in_4bit", True)),
                fast_inference=use_vllm,
                gpu_memory_utilization=float(active_params.get("gpu_memory_utilization", 0.55)),
            )
            if resolved_init_adapter is None or not resolved_init_adapter.is_dir():
                model = FastLanguageModel.get_peft_model(
                    model,
                    r=int(lora_sec.get("r", 16)),
                    lora_alpha=int(lora_sec.get("lora_alpha", 32)),
                    lora_dropout=float(lora_sec.get("lora_dropout", 0.0)),
                    target_modules=target_modules,
                    use_gradient_checkpointing=str(active_params.get("gradient_checkpointing", "unsloth")),
                    random_state=int(active_params.get("seed", 42)),
                )
            else:
                FastLanguageModel.for_training(model)
            used_unsloth = True
            print(f"[TRAIN] Loaded {load_target} via Unsloth 4-bit QLoRA.", flush=True)
        except Exception as unsloth_exc:
            from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training  # type: ignore
            from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig  # type: ignore

            bnb_cfg = BitsAndBytesConfig(
                load_in_4bit=bool(model_sec.get("load_in_4bit", True)),
                bnb_4bit_quant_type=str(model_sec.get("bnb_4bit_quant_type", "nf4")),
                bnb_4bit_use_double_quant=bool(model_sec.get("bnb_4bit_use_double_quant", True)),
                bnb_4bit_compute_dtype=torch.bfloat16 if use_bf16 else torch.float16,
            )
            base_id_str = str(model_sec["base_model_id"])
            tokenizer = AutoTokenizer.from_pretrained(base_id_str)
            if "bnb-4bit" in base_id_str.lower():
                model = AutoModelForCausalLM.from_pretrained(
                    base_id_str,
                    device_map="auto",
                )
            else:
                model = AutoModelForCausalLM.from_pretrained(
                    base_id_str,
                    quantization_config=bnb_cfg,
                    device_map="auto",
                )
            model = prepare_model_for_kbit_training(model)
            if resolved_init_adapter is not None and resolved_init_adapter.is_dir():
                model = PeftModel.from_pretrained(model, str(resolved_init_adapter), is_trainable=True)
                print(
                    f"[TRAIN] Loaded base + init_adapter={resolved_init_adapter} via Transformers+PEFT "
                    f"(Unsloth skipped: {type(unsloth_exc).__name__}).",
                    flush=True,
                )
            else:
                peft_cfg = LoraConfig(
                    r=int(lora_sec.get("r", 16)),
                    lora_alpha=int(lora_sec.get("lora_alpha", 32)),
                    lora_dropout=float(lora_sec.get("lora_dropout", 0.05)),
                    target_modules=target_modules,
                    bias="none",
                    task_type="CAUSAL_LM",
                )
                model = get_peft_model(model, peft_cfg)
                print(
                    f"[TRAIN] Loaded {model_sec['base_model_id']} via Transformers+PEFT 4-bit QLoRA "
                    f"(Unsloth skipped: {type(unsloth_exc).__name__}).",
                    flush=True,
                )

        if getattr(tokenizer, "pad_token", None) is None:
            tokenizer.pad_token = tokenizer.eos_token

        try:
            if stage == "sft":
                requested_assist_only = bool(active_params.get("assistant_only_loss", True))
                can_native_assist_only = requested_assist_only and supports_assistant_only_loss(tokenizer)

                if can_native_assist_only:
                    train_ds = Dataset.from_list([{"messages": r["messages"]} for r in train_rows])
                    val_ds = Dataset.from_list([{"messages": r["messages"]} for r in val_rows])
                    text_field: str | None = None
                else:
                    train_ds = Dataset.from_list(
                        [
                            {"text": format_chat_sft_text(tokenizer, r["messages"], enable_thinking=enable_thinking)}
                            for r in train_rows
                        ]
                    )
                    val_ds = Dataset.from_list(
                        [
                            {"text": format_chat_sft_text(tokenizer, r["messages"], enable_thinking=enable_thinking)}
                            for r in val_rows
                        ]
                    )
                    text_field = "text"

                sft_kwargs = build_sft_config_kwargs(
                    SFTConfig,
                    output_dir=str(local_out),
                    max_seq_length=max_seq,
                    active_params=active_params,
                    bf16=use_bf16,
                    fp16=use_fp16,
                    use_assistant_only_loss=can_native_assist_only,
                    dataset_text_field=text_field,
                )
                sft_args = SFTConfig(**sft_kwargs)

                trainer_kwargs: dict[str, Any] = {
                    "model": model,
                    "args": sft_args,
                    "train_dataset": train_ds,
                    "eval_dataset": val_ds,
                }
                sft_sig = inspect.signature(SFTTrainer.__init__).parameters
                if "processing_class" in sft_sig:
                    trainer_kwargs["processing_class"] = tokenizer
                elif "tokenizer" in sft_sig:
                    trainer_kwargs["tokenizer"] = tokenizer
                if text_field is not None and "dataset_text_field" in sft_sig:
                    trainer_kwargs["dataset_text_field"] = text_field
                patience = active_params.get("early_stopping_patience")
                if patience and bool(active_params.get("load_best_model_at_end", False)):
                    trainer_kwargs["callbacks"] = [
                        EarlyStoppingCallback(early_stopping_patience=int(patience))
                    ]

                trainer = SFTTrainer(**trainer_kwargs)

                # Optional Unsloth response-only loss masking when Jinja lacks {% generation %}
                if used_unsloth and requested_assist_only and not can_native_assist_only:
                    try:
                        from unsloth.chat_templates import train_on_responses_only  # type: ignore

                        trainer = train_on_responses_only(
                            trainer,
                            instruction_part="<|im_start|>user\n",
                            response_part="<|im_start|>assistant\n",
                        )
                        print("[TRAIN] Enabled Unsloth train_on_responses_only masking.", flush=True)
                    except Exception as exc:
                        print(
                            f"[TRAIN] Falling back to standard text SFT loss (train_on_responses_only skipped: {exc})",
                            flush=True,
                        )

                res = trainer.train()
                final_metric = float(getattr(res, "training_loss", 0.0))
            elif stage == "dpo":
                if used_unsloth:
                    try:
                        from unsloth import PatchDPOTrainer  # type: ignore

                        PatchDPOTrainer()
                    except Exception:
                        pass
                raw_dpo_pairs = build_dpo_pairs(train_rows)
                formatted_dpo = []
                for p in raw_dpo_pairs:
                    try:
                        p_txt = tokenizer.apply_chat_template(
                            p["prompt"], tokenize=False, add_generation_prompt=True, enable_thinking=enable_thinking
                        )
                    except TypeError:
                        p_txt = tokenizer.apply_chat_template(
                            p["prompt"], tokenize=False, add_generation_prompt=True
                        )
                    formatted_dpo.append(
                        {"prompt": p_txt, "chosen": p["chosen"], "rejected": p["rejected"]}
                    )
                dpo_ds = Dataset.from_list(formatted_dpo)
                dpo_max_steps = int(active_params.get("max_steps", -1))
                dpo_warmup_ratio = float(active_params.get("warmup_ratio", 0.06))
                dpo_init_params = inspect.signature(DPOConfig.__init__).parameters
                raw_dpo_cfg: dict[str, Any] = {
                    "output_dir": str(local_out),
                    "beta": float(active_params.get("beta", 0.1)),
                    "loss_type": str(active_params.get("loss_type", "sigmoid")),
                    "learning_rate": float(active_params.get("learning_rate", 5e-6)),
                    "lr_scheduler_type": str(active_params.get("lr_scheduler_type", "cosine")),
                    "weight_decay": float(active_params.get("weight_decay", 0.01)),
                    "max_grad_norm": float(active_params.get("max_grad_norm", 1.0)),
                    "optim": str(active_params.get("optim", "paged_adamw_8bit")),
                    "per_device_train_batch_size": int(active_params.get("per_device_train_batch_size", 1)),
                    "gradient_accumulation_steps": int(active_params.get("gradient_accumulation_steps", 8)),
                    "num_train_epochs": float(active_params.get("num_train_epochs", 1)),
                    "max_steps": dpo_max_steps,
                    "max_length": max_seq,
                    "max_prompt_length": min(max_seq - 512, int(active_params.get("max_prompt_length", 3072))),
                    "bf16": use_bf16,
                    "fp16": use_fp16,
                    "save_steps": int(active_params.get("save_steps", 50)),
                    "save_total_limit": int(active_params.get("save_total_limit", 3)),
                    "logging_steps": 5,
                    "seed": int(active_params.get("seed", 42)),
                    "report_to": "none",
                }
                if "warmup_steps" in dpo_init_params and dpo_max_steps > 0 and "warmup_ratio" not in dpo_init_params:
                    raw_dpo_cfg["warmup_steps"] = max(1, int(round(dpo_max_steps * dpo_warmup_ratio)))
                elif "warmup_ratio" in dpo_init_params:
                    raw_dpo_cfg["warmup_ratio"] = dpo_warmup_ratio
                dpo_kwargs = filter_init_kwargs(DPOConfig.__init__, raw_dpo_cfg)
                dpo_args = DPOConfig(**dpo_kwargs)
                dpo_sig = inspect.signature(DPOTrainer.__init__).parameters
                dpo_tk = {"model": model, "args": dpo_args, "train_dataset": dpo_ds}
                if "processing_class" in dpo_sig:
                    dpo_tk["processing_class"] = tokenizer
                elif "tokenizer" in dpo_sig:
                    dpo_tk["tokenizer"] = tokenizer
                trainer = DPOTrainer(**dpo_tk)
                res = trainer.train()
                final_metric = float(getattr(res, "training_loss", 0.0))
            else:
                # Stage 2B: Dr. GRPO / DAPO RLVR
                grpo_rows = []
                for r in train_rows:
                    user_blob = json.loads(r["messages"][1]["content"])
                    logs_obj = user_blob.get("sandbox_result", {}).get("logs", {})
                    grpo_rows.append(
                        {
                            "prompt": r["messages"][:-1],
                            "ground_truth": r["ground_truth"],
                            "raw_diff": user_blob.get("tech_patch", {}).get("unified_diff", ""),
                            "raw_logs": f"{logs_obj.get('stdout_tail', '')}\n{logs_obj.get('stderr_tail', '')}",
                        }
                    )
                grpo_ds = Dataset.from_list(grpo_rows)

                def _verdict_rf(completions: list[Any], ground_truth: list[dict[str, Any]], **_: Any) -> list[float]:
                    out = []
                    for c, gt in zip(completions, ground_truth):
                        txt = c[-1]["content"] if isinstance(c, list) else str(c)
                        out.append(critic_verdict_reward(txt, gt))
                    return out

                def _ground_rf(
                    completions: list[Any],
                    ground_truth: list[dict[str, Any]],
                    raw_diff: list[str],
                    raw_logs: list[str],
                    **_: Any,
                ) -> list[float]:
                    out = []
                    for c, gt, rd, rl in zip(completions, ground_truth, raw_diff, raw_logs):
                        txt = c[-1]["content"] if isinstance(c, list) else str(c)
                        out.append(critic_grounding_reward(txt, gt, rd, rl))
                    return out

                grpo_kwargs = filter_init_kwargs(
                    GRPOConfig.__init__,
                    {
                        "output_dir": str(local_out),
                        "loss_type": str(active_params.get("loss_type", "dr_grpo")),
                        "scale_rewards": bool(active_params.get("scale_rewards", False)),
                        "num_generations": int(active_params.get("num_generations", 4)),
                        "use_vllm": use_vllm and used_unsloth,
                        "max_prompt_length": int(active_params.get("max_prompt_length", 2048)),
                        "max_completion_length": int(active_params.get("max_completion_length", 768)),
                        "learning_rate": float(active_params.get("learning_rate", 5e-6)),
                        "lr_scheduler_type": str(active_params.get("lr_scheduler_type", "cosine")),
                        "beta": float(active_params.get("beta", 0.04)),
                        "max_steps": int(active_params.get("max_steps", 450)),
                        "bf16": use_bf16,
                        "fp16": use_fp16,
                        "save_steps": int(active_params.get("save_steps", 50)),
                        "save_total_limit": int(active_params.get("save_total_limit", 3)),
                        "logging_steps": 5,
                        "seed": int(active_params.get("seed", 42)),
                        "report_to": "none",
                    },
                )
                grpo_args = GRPOConfig(**grpo_kwargs)
                grpo_sig = inspect.signature(GRPOTrainer.__init__).parameters
                grpo_tk = {
                    "model": model,
                    "reward_funcs": [_verdict_rf, _ground_rf],
                    "args": grpo_args,
                    "train_dataset": grpo_ds,
                }
                if "processing_class" in grpo_sig:
                    grpo_tk["processing_class"] = tokenizer
                elif "tokenizer" in grpo_sig:
                    grpo_tk["tokenizer"] = tokenizer
                trainer = GRPOTrainer(**grpo_tk)
                res = trainer.train()
                final_metric = float(getattr(res, "training_loss", 0.0))

            final_local_adapter = local_out / "final_adapter"
            save_target = getattr(trainer, "model", model)
            save_target.save_pretrained(str(final_local_adapter))
            tokenizer.save_pretrained(str(final_local_adapter))

            synced_dir = atomic_sync_checkpoint(
                local_step_dir=final_local_adapter,
                drive_ckpt_dir=drive_ckpt_root,
                run_id=adapter_name,
                step=int(getattr(trainer.state, "global_step", 0)),
                metric=final_metric,
                keep_last=int(active_params.get("save_total_limit", 3)),
                is_best=True,
            )
            return {
                "status": "COMPLETED",
                "final_metric": final_metric,
                "synced_checkpoint": str(synced_dir),
                "best_checkpoint": str(drive_ckpt_root / "checkpoint-best"),
            }
        finally:
            del model, tokenizer
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
                if hasattr(torch.cuda, "ipc_collect"):
                    torch.cuda.ipc_collect()

    result, active_cfg, oom_events = run_with_oom_fallback(
        _train_step, train_sec, max_oom_retries=3
    )
    result["oom_events"] = oom_events
    result["active_train_params"] = active_cfg
    result["elapsed_hours"] = round(watchdog.elapsed_hours(), 4)
    result["est_cu_spent"] = round(watchdog.estimated_cu_spent(), 4)
    return result


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Colab-first 4-bit QLoRA SFT, DPO, and Dr. GRPO/DAPO RLVR trainer."
    )
    parser.add_argument("--config", type=Path, required=True, help="Path to YAML training config.")
    parser.add_argument(
        "--stage",
        choices=["sft", "dpo", "rlvr"],
        required=True,
        help="Training stage to run: sft, dpo, or rlvr.",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Validate config, datasets, provenance, DPO pairs, guards & RLVR rewards with zero GPU/weights.",
    )
    parser.add_argument(
        "--run-dir",
        type=Path,
        default=None,
        help="Output directory for run logs, dry-run reports, and local staging.",
    )
    parser.add_argument(
        "--init-adapter",
        type=Path,
        default=None,
        help="Optional path to an existing Stage 1 LoRA adapter dir (e.g. checkpoint-best) for Stage 2 DPO/RLVR.",
    )
    parser.add_argument("--dataset-train", type=Path, default=None, help="Optional train JSONL override.")
    parser.add_argument("--dataset-val", type=Path, default=None, help="Optional val JSONL override.")
    args = parser.parse_args(argv)

    cfg = load_yaml_config(args.config)
    validate_training_config(cfg, args.stage)

    run_dir = args.run_dir or Path(tempfile.mkdtemp(prefix=f"qwen_rsi_{args.stage}_"))
    run_dir.mkdir(parents=True, exist_ok=True)

    train_rows, val_rows, source_desc = _resolve_datasets(
        cfg, args.dataset_train, args.dataset_val, dry_run=args.dry_run
    )
    if args.dry_run:
        summary = _run_dry_run_checks(
            cfg, args.stage, train_rows, val_rows, run_dir, init_adapter=args.init_adapter
        )
        summary["dataset_source"] = source_desc
        print(
            f"[TRAIN_DRY_RUN] PASS | stage={args.stage} | model={summary['base_model_id']} | "
            f"init_adapter={summary['init_adapter']} | hw={summary['hardware_profile']} | "
            f"train={summary['train_rows']} val={summary['val_rows']}"
        )
        return 0

    result = _run_live_colab_training(
        cfg, args.stage, train_rows, val_rows, run_dir, init_adapter=args.init_adapter
    )
    print(f"[TRAIN] {result['status']} | stage={args.stage} | best={result.get('best_checkpoint')}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
