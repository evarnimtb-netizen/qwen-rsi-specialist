"""Deterministic Search-and-Replace Edit Compiler for Role B v1.1 (Apache 2.0).

Compiles compact, structured `TechEditResponse` (`edits: [{file, search, replace}]`)
into 100% `git apply`-guaranteed canonical `TechPatchResponse.unified_diff` via
`difflib.unified_diff(..., n=3)`, keeping `src/sandbox_runner.py` and the frozen
`v1.0` Anti-Reward-Hacking Critic (`Qwen3-8B-RSI-Critic-v1`) completely unchanged.
"""

from __future__ import annotations

import ast
import difflib
import re
from dataclasses import dataclass, field
from typing import Literal, Sequence

from pydantic import BaseModel, ConfigDict, Field

from .sandbox_runner import check_allowlist_paths, normalize_rel_path
from .schemas import RoleId, RunConfig, TechPatchResponse

_WRAPPED_FENCE_RE = re.compile(
    r"^\s*```[a-zA-Z0-9_\-]*\s*\n(.*?)\n?```\s*$",
    flags=re.DOTALL,
)

_VALID_SIMPLE_JSON_ESCAPES = frozenset({'"', "\\", "/", "b", "f", "n", "r", "t"})
_HEX_4_RE = re.compile(r"^[0-9a-fA-F]{4}")


def repair_invalid_json_backslashes(raw: str) -> str:
    """Losslessly double-escape invalid JSON backslash sequences (e.g. `\\d`, `\\s`, `\\.`, `\\$`, `\\-`).

    Consumes valid two-character JSON escapes (`\\\\`, `\\"`, `\\/`, `\\b`, `\\f`, `\\n`, `\\r`, `\\t`,
    and valid `\\uXXXX`) atomically so already-escaped sequences like `\\\\d` are NEVER double-escaped.
    """
    out: list[str] = []
    i = 0
    n = len(raw)
    while i < n:
        ch = raw[i]
        if ch == "\\" and i + 1 < n:
            nxt = raw[i + 1]
            if nxt in _VALID_SIMPLE_JSON_ESCAPES:
                out.append("\\")
                out.append(nxt)
                i += 2
                continue
            if nxt == "u" and i + 6 <= n and _HEX_4_RE.match(raw[i + 2 : i + 6]):
                out.append(raw[i : i + 6])
                i += 6
                continue
            # Invalid JSON escape (e.g. \s, \d, \., \$, \-, \w, \+) -> escape backslash
            out.append("\\\\")
            out.append(nxt)
            i += 2
            continue
        out.append(ch)
        i += 1
    return "".join(out)


class EditOperation(BaseModel):
    """Single verbatim search-and-replace anchor edit on one allowlisted file."""

    model_config = ConfigDict(extra="forbid")

    file: str = Field(..., min_length=1)
    search: str = Field(..., min_length=1)
    replace: str


class TechEditResponse(BaseModel):
    """Role B v1.1 compact output schema compiled deterministically to TechPatchResponse."""

    model_config = ConfigDict(extra="forbid")

    schema_version: Literal["1.0"] = "1.0"
    iter_id: str = Field(..., min_length=1)
    role_id: Literal["role_b_tech"] = "role_b_tech"
    model_id: str = Field(..., min_length=1)
    touched_files: list[str] = Field(..., min_length=1)
    edits: list[EditOperation] = Field(..., min_length=1)
    run_config: RunConfig
    estimated_peak_vram_gb: float = Field(..., ge=0.0)
    preflight_notes: str = ""


@dataclass
class CompiledEditResult:
    """Result of deterministically compiling search/replace edits into a unified diff."""

    ok: bool
    unified_diff: str
    updated_files: dict[str, str] = field(default_factory=dict)
    match_tiers: list[str] = field(default_factory=list)
    error: str = ""


def add_line_numbers(source: str) -> str:
    """Format file contents with 1-indexed line numbers (`001 | line`) for read-only orientation."""
    if not source:
        return ""
    lines = source.splitlines()
    return "\n".join(f"{idx:03d} | {line}" for idx, line in enumerate(lines, start=1))


def _unwrap_clean_code_fence(text: str) -> str:
    """Strip outer markdown code fence from `replace` ONLY if the entire string is fenced."""
    m = _WRAPPED_FENCE_RE.match(text)
    if m:
        return m.group(1)
    return text


def _apply_trailing_ws_match(
    source: str,
    search: str,
    replace: str,
) -> tuple[bool, str, str]:
    """Tier 2 deterministic match ignoring trailing horizontal whitespace on each line.

    Strictly rejects 0 matches or >1 ambiguous matches.
    """
    src_lines = source.splitlines(keepends=True)
    search_lines = search.splitlines(keepends=False)
    if not search_lines:
        return False, source, "EMPTY_SEARCH_LINES"

    norm_search = [s.rstrip(" \t\r\n") for s in search_lines]
    win = len(norm_search)
    match_starts: list[int] = []
    for i in range(0, len(src_lines) - win + 1):
        window = [src_lines[i + j].rstrip(" \t\r\n") for j in range(win)]
        if window == norm_search:
            match_starts.append(i)

    if len(match_starts) == 0:
        return False, source, "SEARCH_NOT_FOUND"
    if len(match_starts) > 1:
        return False, source, f"AMBIGUOUS_MATCH:trailing_ws_count={len(match_starts)}"

    start = match_starts[0]
    end = start + win
    matched_had_trailing_nl = src_lines[end - 1].endswith("\n")

    if replace == "":
        rep_lines: list[str] = []
    else:
        rep_lines = replace.splitlines(keepends=True)
        if rep_lines and matched_had_trailing_nl and not rep_lines[-1].endswith("\n"):
            rep_lines[-1] = rep_lines[-1] + "\n"

    new_lines = src_lines[:start] + rep_lines + src_lines[end:]
    return True, "".join(new_lines), "trailing_ws"


def compile_edits_to_unified_diff(
    edits: Sequence[EditOperation],
    file_contents: dict[str, str],
    allowlist_paths: Sequence[str] | None = None,
    check_python_ast: bool = True,
) -> CompiledEditResult:
    """Apply `edits` sequentially onto `file_contents` and compile a canonical unified diff.

    Enforces:
      1. Strict allowlist & path-traversal rejection.
      2. Clean markdown-fence unwrap on `replace` only if fully wrapped; rejects no-ops.
      3. Tier 1 exact unique match (`count == 1`), else Tier 2 trailing-whitespace unique
         line-block match (`matches == 1`); strictly rejects 0 or >1 matches.
      4. `ast.parse` syntax verification on modified `.py` files when `check_python_ast=True`.
      5. Canonical `difflib.unified_diff(..., fromfile=f"a/{rel}", tofile=f"b/{rel}", n=3)`.
    """
    if not edits:
        return CompiledEditResult(ok=False, unified_diff="", error="EMPTY_EDITS")

    orig_files: dict[str, str] = {
        normalize_rel_path(k): v for k, v in file_contents.items()
    }
    updated_files: dict[str, str] = dict(orig_files)
    modified_order: list[str] = []
    match_tiers: list[str] = []

    allowlist_list = list(allowlist_paths) if allowlist_paths is not None else None

    for idx, edit in enumerate(edits):
        raw_path = edit.file.strip()
        norm_path = normalize_rel_path(raw_path)

        # 1. Path traversal & allowlist check
        if norm_path.startswith("/") or norm_path == ".." or norm_path.startswith("../"):
            return CompiledEditResult(
                ok=False,
                unified_diff="",
                updated_files=orig_files,
                error=f"UNAUTHORIZED_PATH:edit[{idx}]:{raw_path}",
            )
        if allowlist_list is not None:
            unauth = check_allowlist_paths([raw_path], allowlist_list)
            if unauth:
                return CompiledEditResult(
                    ok=False,
                    unified_diff="",
                    updated_files=orig_files,
                    error=f"UNAUTHORIZED_PATH:edit[{idx}]:{unauth}",
                )

        if norm_path not in updated_files:
            return CompiledEditResult(
                ok=False,
                unified_diff="",
                updated_files=orig_files,
                error=f"MISSING_FILE:edit[{idx}]:{norm_path}",
            )

        clean_replace = _unwrap_clean_code_fence(edit.replace)
        if edit.search == clean_replace:
            return CompiledEditResult(
                ok=False,
                unified_diff="",
                updated_files=orig_files,
                error=f"NOOP_EDIT:edit[{idx}]:search equals replace in {norm_path}",
            )

        current_src = updated_files[norm_path]
        exact_count = current_src.count(edit.search)
        if exact_count == 1:
            updated_files[norm_path] = current_src.replace(edit.search, clean_replace, 1)
            match_tiers.append("exact")
        elif exact_count > 1:
            return CompiledEditResult(
                ok=False,
                unified_diff="",
                updated_files=orig_files,
                error=f"AMBIGUOUS_MATCH:edit[{idx}]:exact_count={exact_count} in {norm_path}",
            )
        else:
            ok_t2, new_src, tier_or_err = _apply_trailing_ws_match(
                current_src, edit.search, clean_replace
            )
            if ok_t2:
                updated_files[norm_path] = new_src
                match_tiers.append(tier_or_err)
            elif "\x08" in edit.search:
                # Tier 2B: deterministic regex word-boundary recovery (`\b` decoded as JSON `\x08`)
                fixed_search = edit.search.replace("\x08", "\\b")
                fixed_replace = clean_replace.replace("\x08", "\\b")
                if fixed_search == fixed_replace:
                    return CompiledEditResult(
                        ok=False,
                        unified_diff="",
                        updated_files=orig_files,
                        error=f"NOOP_EDIT:edit[{idx}]:search equals replace after \\b recovery in {norm_path}",
                    )
                rb_exact = current_src.count(fixed_search)
                if rb_exact == 1:
                    updated_files[norm_path] = current_src.replace(
                        fixed_search, fixed_replace, 1
                    )
                    match_tiers.append("regex_word_boundary")
                elif rb_exact > 1:
                    return CompiledEditResult(
                        ok=False,
                        unified_diff="",
                        updated_files=orig_files,
                        error=f"AMBIGUOUS_MATCH:edit[{idx}]:regex_b_count={rb_exact} in {norm_path}",
                    )
                else:
                    ok_rb, new_rb_src, rb_err = _apply_trailing_ws_match(
                        current_src, fixed_search, fixed_replace
                    )
                    if not ok_rb:
                        return CompiledEditResult(
                            ok=False,
                            unified_diff="",
                            updated_files=orig_files,
                            error=f"{rb_err}:edit[{idx}]:{norm_path}:search={edit.search[:80]!r}",
                        )
                    updated_files[norm_path] = new_rb_src
                    match_tiers.append("regex_word_boundary_ws")
            else:
                return CompiledEditResult(
                    ok=False,
                    unified_diff="",
                    updated_files=orig_files,
                    error=f"{tier_or_err}:edit[{idx}]:{norm_path}:search={edit.search[:80]!r}",
                )

        if norm_path not in modified_order:
            modified_order.append(norm_path)

    # 4. Syntax pre-check on all modified Python files
    diff_chunks: list[str] = []
    for rel in modified_order:
        old_src = orig_files[rel]
        new_src = updated_files[rel]
        if old_src == new_src:
            continue
        if check_python_ast and rel.endswith(".py"):
            try:
                ast.parse(new_src, filename=rel)
            except SyntaxError as exc:
                return CompiledEditResult(
                    ok=False,
                    unified_diff="",
                    updated_files=orig_files,
                    match_tiers=match_tiers,
                    error=f"AST_SYNTAX_ERROR:{rel}:{exc.lineno}:{exc.msg}",
                )

        old_norm = old_src if old_src.endswith("\n") else old_src + "\n"
        new_norm = new_src if new_src.endswith("\n") else new_src + "\n"
        chunk = "".join(
            difflib.unified_diff(
                old_norm.splitlines(keepends=True),
                new_norm.splitlines(keepends=True),
                fromfile=f"a/{rel}",
                tofile=f"b/{rel}",
                n=3,
            )
        )
        if chunk:
            diff_chunks.append(chunk)

    unified_diff = "".join(diff_chunks)
    if not unified_diff.strip():
        return CompiledEditResult(
            ok=False,
            unified_diff="",
            updated_files=orig_files,
            match_tiers=match_tiers,
            error="NOOP_DIFF:net file content unchanged after applying edits",
        )

    return CompiledEditResult(
        ok=True,
        unified_diff=unified_diff,
        updated_files=updated_files,
        match_tiers=match_tiers,
        error="",
    )


def tech_edit_to_patch_response(
    edit_resp: TechEditResponse,
    file_contents: dict[str, str],
    allowlist_paths: Sequence[str] | None = None,
    check_python_ast: bool = True,
) -> tuple[TechPatchResponse | None, CompiledEditResult]:
    """Compile a validated `TechEditResponse` into a canonical `TechPatchResponse`."""
    if allowlist_paths is not None:
        unauth_touched = check_allowlist_paths(
            list(edit_resp.touched_files), list(allowlist_paths)
        )
        if unauth_touched:
            return None, CompiledEditResult(
                ok=False,
                unified_diff="",
                updated_files=dict(file_contents),
                error=f"UNAUTHORIZED_TOUCHED_FILES:{unauth_touched}",
            )

    compiled = compile_edits_to_unified_diff(
        edits=edit_resp.edits,
        file_contents=file_contents,
        allowlist_paths=allowlist_paths,
        check_python_ast=check_python_ast,
    )
    if not compiled.ok:
        return None, compiled

    touched = list(dict.fromkeys(normalize_rel_path(e.file) for e in edit_resp.edits))
    patch = TechPatchResponse(
        schema_version="1.0",
        iter_id=edit_resp.iter_id,
        role_id=RoleId.ROLE_B_TECH,
        model_id=edit_resp.model_id,
        touched_files=touched,
        unified_diff=compiled.unified_diff,
        run_config=edit_resp.run_config,
        estimated_peak_vram_gb=edit_resp.estimated_peak_vram_gb,
        preflight_notes=edit_resp.preflight_notes,
    )
    return patch, compiled
