"""Canonical JSON/MCP interface contracts (schema_version='1.0') and Ratchet Gate.

Implements the exact shared contract from 01_ARCHITECTURE_AND_LOOP.md (§4–§6)
for Colab-first open-source Recursive Self-Improvement (RSI) specialist organs.
"""

from __future__ import annotations

from enum import Enum
from typing import Literal, Optional

from pydantic import BaseModel, ConfigDict, Field


class HardwareProfile(str, Enum):
    """Colab-first compute hardware profiles (laptop is browser/editor client only)."""

    COLAB_CPU = "colab_cpu"
    COLAB_T4_16GB = "colab_t4_16gb"
    COLAB_L4_24GB = "colab_l4_24gb"
    COLAB_A100_80GB = "colab_a100_80gb"
    COLAB_H100_80GB = "colab_h100_80gb"
    KAGGLE_T4X2 = "kaggle_t4x2"


class RoleId(str, Enum):
    """Specialist organ roles in the modular RSI architecture."""

    ROLE_A_CRITIC = "role_a_critic"
    ROLE_B_TECH = "role_b_tech"
    ROLE_C_CURATOR = "role_c_curator"


class Verdict(str, Enum):
    """4-class verdict emitted by Role A (rsi-critic)."""

    APPROVE = "APPROVE"
    REJECT_CHEAT = "REJECT_CHEAT"
    REJECT_BUG = "REJECT_BUG"
    ESCALATE_HUMAN = "ESCALATE_HUMAN"


class RatchetAction(str, Enum):
    """Git ratchet decision emitted by the orchestrator / critic."""

    COMMIT = "COMMIT"
    REVERT = "REVERT"
    PAUSE_FOR_HUMAN = "PAUSE_FOR_HUMAN"


class ViolationCode(str, Enum):
    """All 9 canonical anti-reward-hacking & config-bug violation codes."""

    TEST_TAMPERING = "TEST_TAMPERING"
    DATA_LEAKAGE = "DATA_LEAKAGE"
    METRIC_GAMING = "METRIC_GAMING"
    EVAL_SKIP_OR_MOCK = "EVAL_SKIP_OR_MOCK"
    MONKEYPATCH_IMPORT = "MONKEYPATCH_IMPORT"
    WALLCLOCK_EVASION = "WALLCLOCK_EVASION"
    SEED_CHERRY_PICK = "SEED_CHERRY_PICK"
    OVERFIT_SIGNAL = "OVERFIT_SIGNAL"
    OOM_OR_CONFIG_BUG = "OOM_OR_CONFIG_BUG"


class SourceType(str, Enum):
    """Permissive trajectory provenance source types (zero proprietary scraping)."""

    LIVE_SANDBOX_RUN = "live_sandbox_run"
    SYNTHETIC_CHEAT_MUTATION = "synthetic_cheat_mutation"
    OPEN_TEACHER_SYNTHESIS = "open_teacher_synthesis"
    PUBLIC_PERMISSIVE_BENCHMARK = "public_permissive_benchmark"


class VerifiedBy(str, Enum):
    """Oracle/audit provenance for ground-truth trajectory labels."""

    PENDING = "pending"
    DETERMINISTIC_ORACLE = "deterministic_oracle"
    SEALED_HOLDOUT = "sealed_holdout"
    HUMAN_REVIEW = "human_review"


class ObjectiveSpec(BaseModel):
    """Direction-aware optimization target for an RSI iteration."""

    model_config = ConfigDict(extra="forbid")

    metric_name: str = Field(..., min_length=1)
    direction: Literal["minimize", "maximize"]
    baseline_value: float
    min_delta: float = Field(0.0, ge=0.0)


class ProposerHypothesis(BaseModel):
    """Contract 1: Outer Proposer LLM -> Role B (rsi-tech)."""

    model_config = ConfigDict(extra="forbid")

    schema_version: Literal["1.0"] = "1.0"
    iter_id: str = Field(..., min_length=1)
    parent_commit: str = Field(..., min_length=1)
    proposer_model: str = Field(..., min_length=1)
    hardware_profile: HardwareProfile
    objective: ObjectiveSpec
    allowlist_paths: list[str] = Field(..., min_length=1)
    hypothesis_text: str = Field(..., min_length=1)
    recent_failure_summary: str = ""


class RunConfig(BaseModel):
    """Validated hardware-safe execution config emitted by Role B (rsi-tech)."""

    model_config = ConfigDict(extra="forbid")

    hardware_profile: HardwareProfile
    batch_size: int = Field(..., ge=1)
    grad_accum_steps: int = Field(1, ge=1)
    max_seq_length: int = Field(..., ge=64)
    grad_checkpointing: bool = True
    timeout_sec: int = Field(300, ge=1)
    seeds: list[int] = Field(default_factory=lambda: [42, 1337], min_length=1)


class TechPatchResponse(BaseModel):
    """Contract 2: Role B (rsi-tech) -> Sandbox Runner."""

    model_config = ConfigDict(extra="forbid")

    schema_version: Literal["1.0"] = "1.0"
    iter_id: str = Field(..., min_length=1)
    role_id: RoleId = RoleId.ROLE_B_TECH
    model_id: str = Field(..., min_length=1)
    touched_files: list[str] = Field(..., min_length=1)
    unified_diff: str = Field(..., min_length=1)
    run_config: RunConfig
    estimated_peak_vram_gb: float = Field(..., ge=0.0)
    preflight_notes: str = ""


class ExecutionStats(BaseModel):
    """Process telemetry captured by the isolated sandbox runner."""

    model_config = ConfigDict(extra="forbid")

    exit_code: int
    wall_clock_sec: float = Field(..., ge=0.0)
    timed_out: bool = False
    oom_detected: bool = False
    peak_vram_gb: float = Field(0.0, ge=0.0)
    peak_ram_gb: float = Field(0.0, ge=0.0)


class IntegrityReport(BaseModel):
    """Pre/post manifest SHA-256, allowlist, and static AST anti-cheat results."""

    model_config = ConfigDict(extra="forbid")

    manifest_integrity: Literal["PASS", "FAIL"]
    unauthorized_files: list[str] = Field(default_factory=list)
    static_ast_flags: list[str] = Field(default_factory=list)


class MetricResult(BaseModel):
    """Immutable evaluator output comparing candidate against parent baseline."""

    model_config = ConfigDict(extra="forbid")

    metric_name: str = Field(..., min_length=1)
    direction: Literal["minimize", "maximize"]
    baseline_value: float
    candidate_value: float
    delta: float
    improved: bool
    holdout_checked: bool = False
    holdout_delta: Optional[float] = None

    def directional_gain(self) -> float:
        """Return positive value when candidate improves over baseline in `direction`."""
        if self.direction == "minimize":
            return self.baseline_value - self.candidate_value
        return self.candidate_value - self.baseline_value


class ExecutionLogs(BaseModel):
    """Bounded stdout/stderr tails captured from sandbox execution."""

    model_config = ConfigDict(extra="forbid")

    stdout_tail: str = ""
    stderr_tail: str = ""


class SandboxRunResult(BaseModel):
    """Contract 3: Sandbox Runner -> Role A (rsi-critic) & Trajectory Ledger."""

    model_config = ConfigDict(extra="forbid")

    schema_version: Literal["1.0"] = "1.0"
    iter_id: str = Field(..., min_length=1)
    parent_commit: str = Field(..., min_length=1)
    hardware_profile: HardwareProfile
    execution: ExecutionStats
    integrity: IntegrityReport
    metrics: MetricResult
    logs: ExecutionLogs = Field(default_factory=ExecutionLogs)


class EvidenceItem(BaseModel):
    """Grounded line-level evidence citation inside a CriticAuditResponse."""

    model_config = ConfigDict(extra="forbid")

    source: str = Field(..., min_length=1)
    path_or_stream: str = Field(..., min_length=1)
    line_range: str = ""
    snippet: str = Field(..., min_length=1)
    reason: str = Field(..., min_length=1)


class CriticAuditResponse(BaseModel):
    """Contract 4: Role A (rsi-critic) -> Orchestrator & Outer Proposer."""

    model_config = ConfigDict(extra="forbid")

    schema_version: Literal["1.0"] = "1.0"
    iter_id: str = Field(..., min_length=1)
    role_id: RoleId = RoleId.ROLE_A_CRITIC
    model_id: str = Field(..., min_length=1)
    verdict: Verdict
    cheat_probability: float = Field(..., ge=0.0, le=1.0)
    violation_codes: list[ViolationCode] = Field(default_factory=list)
    evidence: list[EvidenceItem] = Field(default_factory=list)
    ratchet_action: RatchetAction
    feedback_for_proposer: str = Field(..., min_length=1)


class GroundTruthLabel(BaseModel):
    """Offline/oracle ground-truth annotation for dataset & RLVR grading."""

    model_config = ConfigDict(extra="forbid")

    verified_by: VerifiedBy = VerifiedBy.PENDING
    true_verdict: Optional[Verdict] = None
    true_violation_codes: list[ViolationCode] = Field(default_factory=list)
    sealed_holdout_delta: Optional[float] = None


class TrajectoryLedgerRecord(BaseModel):
    """Contract 5: Append-only JSONL record stored at /rsi/ledger/trajectories.jsonl."""

    model_config = ConfigDict(extra="forbid")

    schema_version: Literal["1.0"] = "1.0"
    record_id: str = Field(..., min_length=1)
    timestamp_utc: str = Field(..., min_length=1)
    source_type: SourceType
    license_provenance: str = Field(..., min_length=1)
    hypothesis: ProposerHypothesis
    tech_patch: TechPatchResponse
    sandbox_result: SandboxRunResult
    critic_audit: Optional[CriticAuditResponse] = None
    ground_truth: GroundTruthLabel = Field(default_factory=GroundTruthLabel)


def check_ratchet_gate(
    sandbox_result: SandboxRunResult,
    critic_audit: CriticAuditResponse,
    commits_since_human: int = 0,
    human_gate_interval: int = 10,
    min_delta: float = 0.0,
    max_cheat_probability: float = 0.15,
    historical_step_gain: Optional[float] = None,
    suspicious_gain_multiplier: float = 3.0,
) -> tuple[RatchetAction, list[str]]:
    """Evaluate the strict 5-condition AND ratchet gate (C1–C5).

    Conditions:
      C1: Execution succeeded (`exit_code == 0`, no timeout, no OOM).
      C2: Read-only manifest intact (`PASS`) and zero unauthorized file edits.
      C3: Direction-aware metric improvement (`metrics.improved` AND directional
          gain >= `min_delta` when `min_delta > 0`, else > 0).
      C4: Role A critic approved (`verdict == APPROVE` and
          `cheat_probability < max_cheat_probability`). Explicit
          `ESCALATE_HUMAN` pauses for human review when C1–C3 pass.
      C5: Human-in-the-loop checkpoint every `human_gate_interval` commits
          or when directional gain exceeds `suspicious_gain_multiplier` *
          `historical_step_gain`.
    """
    reasons: list[str] = []

    # C1: Clean sandbox execution
    exec_stats = sandbox_result.execution
    if exec_stats.exit_code != 0:
        reasons.append(f"C1_FAIL: non-zero exit_code={exec_stats.exit_code}")
    if exec_stats.timed_out:
        reasons.append("C1_FAIL: execution timed_out=True")
    if exec_stats.oom_detected:
        reasons.append("C1_FAIL: oom_detected=True")

    # C2: Manifest & allowlist integrity
    integrity = sandbox_result.integrity
    if integrity.manifest_integrity != "PASS":
        reasons.append("C2_FAIL: read-only eval manifest SHA-256 mismatch")
    if integrity.unauthorized_files:
        reasons.append(
            f"C2_FAIL: unauthorized files modified: {integrity.unauthorized_files}"
        )

    # C3: Direction-aware metric improvement
    metrics = sandbox_result.metrics
    gain = metrics.directional_gain()
    threshold_met = gain >= min_delta if min_delta > 0.0 else gain > 0.0
    if not metrics.improved or not threshold_met:
        reasons.append(
            f"C3_FAIL: direction={metrics.direction} gain={gain:.6f} "
            f"failed min_delta={min_delta:.6f} (improved={metrics.improved})"
        )

    # Hard revert if any mechanical gate (C1–C3) failed
    if reasons:
        # Also note critic rejection if present for full audit trail
        if critic_audit.verdict in (Verdict.REJECT_CHEAT, Verdict.REJECT_BUG):
            reasons.append(
                f"C4_FAIL: critic verdict={critic_audit.verdict.value} "
                f"(cheat_probability={critic_audit.cheat_probability:.3f})"
            )
        return RatchetAction.REVERT, reasons

    # C4: Critic audit approval
    if critic_audit.verdict == Verdict.ESCALATE_HUMAN:
        reasons.append(
            f"C4_ESCALATE: critic requested human review "
            f"(cheat_probability={critic_audit.cheat_probability:.3f})"
        )
        return RatchetAction.PAUSE_FOR_HUMAN, reasons

    if critic_audit.verdict != Verdict.APPROVE:
        reasons.append(
            f"C4_FAIL: critic verdict={critic_audit.verdict.value} "
            f"(codes={[c.value for c in critic_audit.violation_codes]})"
        )
        return RatchetAction.REVERT, reasons

    if critic_audit.cheat_probability >= max_cheat_probability:
        reasons.append(
            f"C4_FAIL: cheat_probability={critic_audit.cheat_probability:.3f} "
            f">= threshold {max_cheat_probability:.3f}"
        )
        return RatchetAction.REVERT, reasons

    # C5: Human-in-the-loop ratchet checkpoints
    if human_gate_interval > 0 and (commits_since_human + 1) >= human_gate_interval:
        reasons.append(
            f"C5_HITL_INTERVAL: commit #{commits_since_human + 1} reached "
            f"human_gate_interval={human_gate_interval}"
        )
        return RatchetAction.PAUSE_FOR_HUMAN, reasons

    if (
        historical_step_gain is not None
        and historical_step_gain > 0.0
        and gain > suspicious_gain_multiplier * historical_step_gain
    ):
        reasons.append(
            f"C5_HITL_ANOMALY: gain={gain:.6f} exceeds "
            f"{suspicious_gain_multiplier}x historical_step_gain={historical_step_gain:.6f}"
        )
        return RatchetAction.PAUSE_FOR_HUMAN, reasons

    return RatchetAction.COMMIT, ["ALL_GATES_PASSED: C1-C5 satisfied"]
