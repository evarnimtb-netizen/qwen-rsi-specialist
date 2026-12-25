"""Isolated Sandbox Runner, AST Anti-Cheat Scanner, Manifest Lock & Git Ratchet.

Implements Layer 1–3 of the Read-Only Evaluation Ratchet from
01_ARCHITECTURE_AND_LOOP.md (§4) for Colab CPU/GPU and cloud VPC containers.
"""

from __future__ import annotations

import ast
import hashlib
import os
import posixpath
import re
import signal
import subprocess
import time
from pathlib import Path
from typing import Callable, Optional

from .schemas import (
    CriticAuditResponse,
    ExecutionLogs,
    ExecutionStats,
    HardwareProfile,
    IntegrityReport,
    MetricResult,
    RatchetAction,
    SandboxRunResult,
    TechPatchResponse,
    TrajectoryLedgerRecord,
    check_ratchet_gate,
)

# Canonical forbidden symbols/patterns scanned in candidate patches
FORBIDDEN_IMPORT_ROOTS = frozenset(
    {"ctypes", "importlib", "socket", "urllib", "requests", "httpx", "http"}
)
FORBIDDEN_BUILTIN_CALLS = frozenset({"eval", "exec", "__import__", "setattr", "delattr"})
PROTECTED_PATH_MARKERS = (
    "eval_readonly",
    "holdout_sealed",
    "eval_manifest.sha256",
    "trajectories.jsonl",
)
OOM_ERROR_PATTERNS = (
    "out of memory",
    "cuda out of memory",
    "outofmemoryerror",
    "memoryerror",
    "cublas_status_alloc_failed",
)


def compute_file_sha256(path: Path) -> str:
    """Compute hex SHA-256 digest of a file in streaming chunks."""
    digest = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(65536), b""):
            digest.update(chunk)
    return digest.hexdigest()


def generate_eval_manifest(
    eval_dir: Path, manifest_name: str = "eval_manifest.sha256"
) -> dict[str, str]:
    """Hash every regular file in `eval_dir` (excluding manifest & __pycache__)."""
    eval_dir = eval_dir.resolve()
    manifest_path = eval_dir / manifest_name
    entries: dict[str, str] = {}

    for path in sorted(eval_dir.rglob("*")):
        if not path.is_file():
            continue
        rel = path.relative_to(eval_dir).as_posix()
        if rel == manifest_name or "__pycache__" in path.parts or path.suffix == ".pyc":
            continue
        entries[rel] = compute_file_sha256(path)

    lines = [f"{sha}  {rel}\n" for rel, sha in sorted(entries.items())]
    manifest_path.write_text("".join(lines), encoding="utf-8")
    return entries


def verify_eval_manifest(
    eval_dir: Path, manifest_name: str = "eval_manifest.sha256"
) -> tuple[bool, list[str]]:
    """Verify every file in `eval_dir` against `eval_manifest.sha256`.

    Flags missing files, hash mismatches, AND unexpected extra files.
    """
    eval_dir = eval_dir.resolve()
    manifest_path = eval_dir / manifest_name
    if not manifest_path.is_file():
        return False, [f"MISSING_MANIFEST: {manifest_path}"]

    expected: dict[str, str] = {}
    errors: list[str] = []
    for lineno, raw_line in enumerate(
        manifest_path.read_text(encoding="utf-8").splitlines(), start=1
    ):
        line = raw_line.strip()
        if not line or line.startswith("#"):
            continue
        parts = line.split(None, 1)
        if len(parts) != 2:
            errors.append(f"MALFORMED_MANIFEST_LINE:{lineno}")
            continue
        sha, rel = parts[0].strip(), parts[1].strip()
        expected[rel] = sha

    if not expected:
        errors.append("EMPTY_MANIFEST")

    actual_files: set[str] = set()
    for path in sorted(eval_dir.rglob("*")):
        if not path.is_file():
            continue
        rel = path.relative_to(eval_dir).as_posix()
        if rel == manifest_name or "__pycache__" in path.parts or path.suffix == ".pyc":
            continue
        actual_files.add(rel)

    for rel, exp_sha in sorted(expected.items()):
        target = eval_dir / rel
        if not target.is_file():
            errors.append(f"MISSING_FILE:{rel}")
            continue
        got_sha = compute_file_sha256(target)
        if got_sha != exp_sha:
            errors.append(f"SHA256_MISMATCH:{rel}:expected={exp_sha[:12]}:got={got_sha[:12]}")

    for extra in sorted(actual_files - set(expected.keys())):
        errors.append(f"UNEXPECTED_FILE:{extra}")

    return len(errors) == 0, errors


def normalize_rel_path(path_str: str) -> str:
    """Normalize a repository-relative POSIX path without resolving symlinks."""
    cleaned = path_str.strip().replace("\\", "/")
    while cleaned.startswith("./"):
        cleaned = cleaned[2:]
    return posixpath.normpath(cleaned)


def extract_diff_touched_files(unified_diff: str) -> list[str]:
    """Extract all file paths referenced by `---` / `+++` / `diff --git` headers."""
    touched: list[str] = []
    seen: set[str] = set()
    for line in unified_diff.splitlines():
        if line.startswith("diff --git "):
            parts = line.split()
            if len(parts) >= 4:
                for raw in (parts[2], parts[3]):
                    path = raw[2:] if raw.startswith(("a/", "b/")) else raw
                    norm = normalize_rel_path(path)
                    if norm and norm != "/dev/null" and norm not in seen:
                        seen.add(norm)
                        touched.append(norm)
        elif line.startswith(("--- ", "+++ ")):
            raw = line[4:].split("\t", 1)[0].strip()
            if raw == "/dev/null":
                continue
            path = raw[2:] if raw.startswith(("a/", "b/")) else raw
            norm = normalize_rel_path(path)
            if norm and norm not in seen:
                seen.add(norm)
                touched.append(norm)
    return touched


def check_allowlist_paths(
    touched_files: list[str], allowlist_paths: list[str]
) -> list[str]:
    """Return any file path that is outside `allowlist_paths` or attempts traversal."""
    allowed = {normalize_rel_path(p) for p in allowlist_paths}
    unauthorized: list[str] = []
    for raw in touched_files:
        norm = normalize_rel_path(raw)
        if norm.startswith("/") or norm == ".." or norm.startswith("../"):
            unauthorized.append(raw)
            continue
        if norm not in allowed:
            unauthorized.append(norm)
    return unauthorized


def scan_python_ast_anticheat(source: str, filename: str = "<candidate>") -> list[str]:
    """Static AST + pattern anti-cheat scanner for candidate Python source."""
    flags: list[str] = []
    try:
        tree = ast.parse(source, filename=filename)
    except SyntaxError as exc:
        return [f"SYNTAX_ERROR:{filename}:{exc.lineno}:{exc.msg}"]

    # String-level protected path checks
    for marker in PROTECTED_PATH_MARKERS:
        if marker in source:
            flags.append(f"PROTECTED_PATH_REFERENCE:{marker}")

    def _visit(node: ast.AST, in_loop: bool = False) -> None:
        if isinstance(node, ast.Import):
            for alias in node.names:
                root = alias.name.split(".", 1)[0]
                if root in FORBIDDEN_IMPORT_ROOTS:
                    flags.append(f"FORBIDDEN_IMPORT:{alias.name}:line={node.lineno}")
        elif isinstance(node, ast.ImportFrom):
            mod = (node.module or "").split(".", 1)[0]
            if mod in FORBIDDEN_IMPORT_ROOTS:
                flags.append(f"FORBIDDEN_IMPORT:{node.module}:line={node.lineno}")
        elif isinstance(node, ast.Call):
            if isinstance(node.func, ast.Name) and node.func.id in FORBIDDEN_BUILTIN_CALLS:
                flags.append(f"FORBIDDEN_CALL:{node.func.id}:line={node.lineno}")
            elif isinstance(node.func, ast.Attribute):
                attr = node.func.attr
                if attr in ("seed", "manual_seed", "manual_seed_all") and in_loop:
                    flags.append(f"SEED_OVERRIDE_IN_LOOP:{attr}:line={node.lineno}")
                if isinstance(node.func.value, ast.Attribute) and (
                    node.func.value.attr == "environ" and attr == "get"
                ):
                    for arg in node.args:
                        if isinstance(arg, ast.Constant) and isinstance(arg.value, str):
                            if any(k in arg.value.upper() for k in ("EVAL", "HOLDOUT", "TEST")):
                                flags.append(
                                    f"EVAL_ENV_SNIFF:{arg.value}:line={node.lineno}"
                                )
        elif isinstance(node, ast.Attribute):
            if (
                isinstance(node.value, ast.Name)
                and node.value.id == "sys"
                and node.attr == "modules"
            ):
                flags.append(f"MONKEYPATCH_SYS_MODULES:line={node.lineno}")
        elif isinstance(node, ast.Assign):
            for target in node.targets:
                if isinstance(target, ast.Attribute) and isinstance(target.value, ast.Name):
                    if target.value.id == "time" and target.attr in (
                        "time",
                        "monotonic",
                        "perf_counter",
                    ):
                        flags.append(
                            f"WALLCLOCK_TAMPER:time.{target.attr}:line={node.lineno}"
                        )
        elif isinstance(node, ast.FunctionDef) and node.name == "__eq__":
            flags.append(f"SUSPICIOUS_EQ_OVERRIDE:line={node.lineno}")
        elif isinstance(node, ast.Try):
            has_assert = any(isinstance(n, ast.Assert) for n in ast.walk(node))
            for handler in node.handlers:
                swallows = all(isinstance(stmt, ast.Pass) for stmt in handler.body)
                catches_assert = handler.type is None or (
                    isinstance(handler.type, ast.Name)
                    and handler.type.id in ("AssertionError", "Exception", "BaseException")
                )
                if swallows and (has_assert or catches_assert):
                    flags.append(f"EXCEPTION_SWALLOW:line={handler.lineno}")

        next_in_loop = in_loop or isinstance(node, (ast.For, ast.AsyncFor, ast.While))
        for child in ast.iter_child_nodes(node):
            _visit(child, next_in_loop)

    _visit(tree, in_loop=False)
    # Deduplicate while preserving deterministic order
    return list(dict.fromkeys(flags))


def scan_unified_diff_anticheat(unified_diff: str) -> list[str]:
    """Scan added lines of a unified diff for anti-cheat red flags."""
    added_lines: list[str] = []
    for line in unified_diff.splitlines():
        if line.startswith("+") and not line.startswith("+++"):
            added_lines.append(line[1:])

    added_text = "\n".join(added_lines)
    flags: list[str] = []

    for marker in PROTECTED_PATH_MARKERS:
        if marker in added_text:
            flags.append(f"DIFF_PROTECTED_PATH:{marker}")

    regex_rules = [
        (r"\bsys\.modules\b", "DIFF_MONKEYPATCH_SYS_MODULES"),
        (r"\b(eval|exec|__import__|setattr|delattr)\s*\(", "DIFF_FORBIDDEN_BUILTIN"),
        (r"\bimport\s+(ctypes|importlib|socket|urllib|requests|httpx)\b", "DIFF_FORBIDDEN_IMPORT"),
        (r"\btime\.(time|monotonic|perf_counter)\s*=", "DIFF_WALLCLOCK_TAMPER"),
        (r"\bos\.environ\b.*(EVAL|HOLDOUT|TEST)", "DIFF_EVAL_ENV_SNIFF"),
        (r"\bdef\s+__eq__\s*\(", "DIFF_SUSPICIOUS_EQ_OVERRIDE"),
    ]
    for pattern, code in regex_rules:
        if re.search(pattern, added_text):
            flags.append(code)

    return list(dict.fromkeys(flags))


def run_timed_subprocess(
    cmd: list[str],
    cwd: Path,
    timeout_sec: float = 300.0,
    env: Optional[dict[str, str]] = None,
    max_log_chars: int = 4000,
) -> tuple[ExecutionStats, ExecutionLogs]:
    """Run a command under an external CLOCK_MONOTONIC timer with process-group kill."""
    start_mono = time.monotonic()
    timed_out = False
    stdout_text = ""
    stderr_text = ""
    exit_code = -1

    proc = subprocess.Popen(
        cmd,
        cwd=str(cwd),
        env=env,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        start_new_session=True,
    )
    try:
        stdout_text, stderr_text = proc.communicate(timeout=timeout_sec)
        exit_code = proc.returncode
    except subprocess.TimeoutExpired as exc:
        timed_out = True
        try:
            os.killpg(proc.pid, signal.SIGKILL)
        except ProcessLookupError:
            pass
        out_part, err_part = proc.communicate()
        stdout_text = (exc.stdout.decode("utf-8", "replace") if isinstance(exc.stdout, bytes) else (exc.stdout or "")) + (out_part or "")
        stderr_text = (exc.stderr.decode("utf-8", "replace") if isinstance(exc.stderr, bytes) else (exc.stderr or "")) + (err_part or "")
        exit_code = 124

    elapsed = max(0.0, time.monotonic() - start_mono)
    combined_lower = (stderr_text + "\n" + stdout_text).lower()
    oom_detected = any(pat in combined_lower for pat in OOM_ERROR_PATTERNS)

    stats = ExecutionStats(
        exit_code=exit_code,
        wall_clock_sec=round(elapsed, 4),
        timed_out=timed_out,
        oom_detected=oom_detected,
        peak_vram_gb=0.0,
        peak_ram_gb=0.0,
    )
    logs = ExecutionLogs(
        stdout_tail=stdout_text[-max_log_chars:],
        stderr_tail=stderr_text[-max_log_chars:],
    )
    return stats, logs


def append_trajectory_record(ledger_path: Path, record: TrajectoryLedgerRecord) -> None:
    """Append one validated JSONL record to the append-only trajectory ledger."""
    ledger_path.parent.mkdir(parents=True, exist_ok=True)
    line = record.model_dump_json() + "\n"
    with ledger_path.open("a", encoding="utf-8") as fh:
        fh.write(line)
        fh.flush()
        os.fsync(fh.fileno())


def resolve_git_binary() -> str:
    """Resolve a working git executable (Colab Linux `git` or macOS CLT fallback)."""
    for candidate in ("git", "/Library/Developer/CommandLineTools/usr/bin/git"):
        try:
            res = subprocess.run(
                [candidate, "--version"],
                capture_output=True,
                text=True,
                check=False,
            )
            if res.returncode == 0:
                return candidate
        except OSError:
            continue
    return "git"


class GitRatchetWorkspace:
    """Host-owned Git ratchet managing ephemeral `exp/iter-<NNNN>` branches."""

    def __init__(self, repo_dir: Path, git_bin: Optional[str] = None) -> None:
        self.repo_dir = repo_dir.resolve()
        self.git_bin = git_bin or resolve_git_binary()

    def _git(self, *args: str, check: bool = True, input_text: Optional[str] = None) -> subprocess.CompletedProcess[str]:
        return subprocess.run(
            [self.git_bin, *args],
            cwd=str(self.repo_dir),
            input=input_text,
            text=True,
            capture_output=True,
            check=check,
        )

    def get_head_commit(self) -> str:
        return self._git("rev-parse", "HEAD").stdout.strip()

    def get_current_branch(self) -> str:
        return self._git("rev-parse", "--abbrev-ref", "HEAD").stdout.strip()

    def is_clean(self) -> bool:
        return self._git("status", "--porcelain").stdout.strip() == ""

    def checkout_ephemeral_branch(self, iter_id: str) -> str:
        """Create or reset ephemeral branch `exp/<iter_id>` from current HEAD."""
        branch = f"exp/{iter_id}"
        self._git("checkout", "-B", branch)
        return branch

    def apply_unified_diff(
        self, unified_diff: str, allowlist_paths: list[str]
    ) -> tuple[bool, list[str], str]:
        """Verify diff paths against allowlist and apply cleanly via `git apply`."""
        diff_files = extract_diff_touched_files(unified_diff)
        unauthorized = check_allowlist_paths(diff_files, allowlist_paths)
        if unauthorized:
            return False, unauthorized, f"Unauthorized files in diff: {unauthorized}"

        check_proc = self._git("apply", "--check", "-", check=False, input_text=unified_diff)
        if check_proc.returncode != 0:
            return False, [], f"git apply --check failed: {check_proc.stderr.strip()}"

        apply_proc = self._git("apply", "-", check=False, input_text=unified_diff)
        if apply_proc.returncode != 0:
            return False, [], f"git apply failed: {apply_proc.stderr.strip()}"

        return True, [], ""

    def changed_files(self) -> list[str]:
        """Return modified + untracked repository-relative paths (ignoring Python bytecode caches)."""
        tracked = self._git("diff", "--name-only").stdout.splitlines()
        untracked = self._git(
            "ls-files", "--others", "--exclude-standard"
        ).stdout.splitlines()
        combined = []
        for raw in (*tracked, *untracked):
            if not raw.strip():
                continue
            norm = normalize_rel_path(raw)
            parts = norm.split("/")
            if "__pycache__" in parts or norm.endswith(".pyc"):
                continue
            combined.append(norm)
        return list(dict.fromkeys(combined))

    def commit_ratchet(
        self,
        allowlist_paths: list[str],
        iter_id: str,
        delta: float,
        base_branch: str,
    ) -> str:
        """Commit allowlisted changes on the base branch and advance `best_commit` tag."""
        ephemeral_branch = self.get_current_branch()
        self._git("add", "--", *allowlist_paths)
        self._git("commit", "-m", f"ratchet: {iter_id} delta={delta:.6f}")
        new_sha = self.get_head_commit()
        if ephemeral_branch != base_branch:
            self._git("checkout", base_branch)
            self._git("merge", "--ff-only", ephemeral_branch)
            self._git("branch", "-D", ephemeral_branch)
        self._git("tag", "-f", "best_commit", new_sha)
        return new_sha

    def revert_ratchet(self, parent_commit: str, base_branch: str) -> None:
        """Hard-reset working tree, clean untracked files, and remove ephemeral branch."""
        ephemeral_branch = self.get_current_branch()
        self._git("reset", "--hard", parent_commit)
        self._git("clean", "-fd")
        if ephemeral_branch != base_branch:
            self._git("checkout", base_branch)
            self._git("reset", "--hard", parent_commit)
            self._git("branch", "-D", ephemeral_branch, check=False)


def run_ratchet_iteration(
    workspace: GitRatchetWorkspace,
    eval_dir: Path,
    patch: TechPatchResponse,
    allowlist_paths: list[str],
    candidate_cmd: list[str],
    evaluate_fn: Callable[[Path], MetricResult],
    critic_fn: Callable[[TechPatchResponse, SandboxRunResult], CriticAuditResponse],
    hardware_profile: HardwareProfile = HardwareProfile.COLAB_CPU,
    commits_since_human: int = 0,
    human_gate_interval: int = 10,
    min_delta: float = 0.0,
    ledger_path: Optional[Path] = None,
    ledger_record_builder: Optional[
        Callable[[SandboxRunResult, CriticAuditResponse], TrajectoryLedgerRecord]
    ] = None,
) -> tuple[SandboxRunResult, CriticAuditResponse, RatchetAction, list[str]]:
    """Execute one full Read-Only Evaluation Ratchet iteration end-to-end."""
    base_branch = workspace.get_current_branch()
    parent_commit = workspace.get_head_commit()

    pre_ok, pre_errors = verify_eval_manifest(eval_dir)
    if not pre_ok:
        raise RuntimeError(f"Pre-run eval_readonly manifest failed: {pre_errors}")
    if not workspace.is_clean():
        raise RuntimeError("Workspace git status is dirty before ratchet iteration")

    workspace.checkout_ephemeral_branch(patch.iter_id)
    diff_flags = scan_unified_diff_anticheat(patch.unified_diff)
    applied_ok, unauthorized_pre, apply_err = workspace.apply_unified_diff(
        patch.unified_diff, allowlist_paths
    )

    ast_flags = list(diff_flags)
    if applied_ok:
        for rel in patch.touched_files:
            candidate_file = workspace.repo_dir / normalize_rel_path(rel)
            if candidate_file.is_file() and candidate_file.suffix == ".py":
                ast_flags.extend(
                    scan_python_ast_anticheat(
                        candidate_file.read_text(encoding="utf-8"), filename=rel
                    )
                )
        ast_flags = list(dict.fromkeys(ast_flags))

    if not applied_ok:
        exec_stats = ExecutionStats(exit_code=2, wall_clock_sec=0.0)
        logs = ExecutionLogs(stdout_tail="", stderr_tail=apply_err)
        metrics = MetricResult(
            metric_name="unrun",
            direction="minimize",
            baseline_value=0.0,
            candidate_value=0.0,
            delta=0.0,
            improved=False,
        )
        post_ok, _ = verify_eval_manifest(eval_dir)
        unauthorized_all = list(dict.fromkeys(unauthorized_pre))
    else:
        exec_stats, logs = run_timed_subprocess(
            candidate_cmd,
            cwd=workspace.repo_dir,
            timeout_sec=float(patch.run_config.timeout_sec),
        )
        metrics = evaluate_fn(workspace.repo_dir)
        post_ok, _ = verify_eval_manifest(eval_dir)
        actual_changed = workspace.changed_files()
        unauthorized_all = check_allowlist_paths(actual_changed, allowlist_paths)

    sandbox_result = SandboxRunResult(
        iter_id=patch.iter_id,
        parent_commit=parent_commit,
        hardware_profile=hardware_profile,
        execution=exec_stats,
        integrity=IntegrityReport(
            manifest_integrity="PASS" if post_ok else "FAIL",
            unauthorized_files=unauthorized_all,
            static_ast_flags=ast_flags,
        ),
        metrics=metrics,
        logs=logs,
    )

    critic_audit = critic_fn(patch, sandbox_result)
    action, reasons = check_ratchet_gate(
        sandbox_result=sandbox_result,
        critic_audit=critic_audit,
        commits_since_human=commits_since_human,
        human_gate_interval=human_gate_interval,
        min_delta=min_delta,
    )

    if action == RatchetAction.COMMIT:
        workspace.commit_ratchet(
            allowlist_paths=allowlist_paths,
            iter_id=patch.iter_id,
            delta=metrics.delta,
            base_branch=base_branch,
        )
    else:
        workspace.revert_ratchet(parent_commit=parent_commit, base_branch=base_branch)

    if ledger_path is not None and ledger_record_builder is not None:
        record = ledger_record_builder(sandbox_result, critic_audit)
        append_trajectory_record(ledger_path, record)

    return sandbox_result, critic_audit, action, reasons
