"""4-layer dataset deduplication, grouped anti-leakage splitter & CI provenance gate.

Implements 02_DATA_TRAINING_RLVR.md (§1.4 & §2.4) for Gear 1 Colab CPU + Google Drive:
  - Layer 0 (Provenance CI Denylist): Hard-fails on proprietary API scraping
    (Gemini / OpenAI / Claude / Anthropic) or blocked licenses/weights
    (Qwen2.5-3B Research License, CC-BY-NC, AGPL, CC-BY-SA, CPML).
  - Layer 1 (Exact Diff Hash): SHA-256 on whitespace/hunk-normalized unified diffs.
  - Layer 2 (AST Structural Cap): Anonymized AST skeleton cap (<= 15 per pattern in train).
  - Layer 3 (Cross-Split MinHash / Jaccard Purge): 5-gram shingling + 64-perm MinHash
    purging train rows with Jaccard >= 0.80 against val or sealed holdout.
  - Layer 4 (Grouped Split + Zero-Shot Holdout): Splits strictly by `(repo_id,
    mutation_template_id)` with zero repo overlap and >= 20% unseen cheat templates
    in sealed holdout.

CLI usage (Gear 1 Colab CPU):
    python -m src.data_audit --input-dir datasets/raw_synthetic --output-dir datasets/verified
"""

from __future__ import annotations

import argparse
import ast
import hashlib
import json
import re
from pathlib import Path
from typing import Any

from src.anti_cheat_mutator import ROLE_A_SYSTEM_PROMPT, ROLE_B_SYSTEM_PROMPT
from src.schemas import (
    CriticAuditResponse,
    RoleId,
    SourceType,
    TechPatchResponse,
    TrajectoryLedgerRecord,
    Verdict,
)

ALLOWED_SOURCE_TYPES: frozenset[str] = frozenset(s.value for s in SourceType)

ALLOWED_LICENSES_SPDX: frozenset[str] = frozenset(
    {
        "Apache-2.0",
        "MIT",
        "BSD-3-Clause",
        "BSD-2-Clause",
        "CC0-1.0",
        "CC-BY-4.0",
    }
)

# Substrings that MUST trigger an immediate CI hard failure if found anywhere
# in generator_model_id, rationale_teacher_id, license_spdx, or license_provenance.
FORBIDDEN_PROVENANCE_SUBSTRINGS: tuple[str, ...] = (
    "gemini",
    "google-ai-ultra",
    "google_ai_ultra",
    "gpt-",
    "openai",
    "claude",
    "anthropic",
    "qwen2.5-3b",
    "qwen2.5-coder-3b",
    "qwen2.5-vl-3b",
    "qwen-research",
    "research-license",
    "cc-by-nc",
    "cc_by_nc",
    "cc-by-sa",
    "cc_by_sa",
    "agpl",
    "cpml",
)

_HUNK_HEADER_RE = re.compile(r"^@@ .* @@.*$", flags=re.MULTILINE)
_TOKEN_RE = re.compile(r"[A-Za-z_][A-Za-z0-9_]*|[0-9]+(?:\.[0-9]+)?|[^\s]")


class ProvenanceViolationError(ValueError):
    """Raised when any record fails the strict Apache-2.0/MIT & anti-distillation CI check."""


class SplitConstraintError(ValueError):
    """Raised when grouped splitting cannot satisfy zero-overlap or unseen-cheat holdout rules."""


def extract_unified_diff(row: dict[str, Any]) -> str:
    """Extract the unified diff string from either a ChatML SFT row or raw ledger row."""
    if "tech_patch" in row and isinstance(row["tech_patch"], dict):
        return str(row["tech_patch"].get("unified_diff", ""))

    messages = row.get("messages", [])
    role_id = row.get("role_id", "")
    for msg in messages:
        if role_id == "role_a_critic" and msg.get("role") == "user":
            try:
                payload = json.loads(msg["content"])
                return str(payload.get("tech_patch", {}).get("unified_diff", ""))
            except (json.JSONDecodeError, TypeError):
                return str(msg.get("content", ""))
        if role_id == "role_b_tech" and msg.get("role") == "assistant":
            try:
                payload = json.loads(msg["content"])
                return str(payload.get("unified_diff", ""))
            except (json.JSONDecodeError, TypeError):
                return str(msg.get("content", ""))
    return ""


def validate_record_schema(row: dict[str, Any]) -> None:
    """Validate assistant JSON against canonical Pydantic v2 schema when ChatML messages exist."""
    role_id = row.get("role_id")
    messages = row.get("messages", [])
    assistant_msgs = [m for m in messages if m.get("role") == "assistant"]
    if not assistant_msgs:
        return
    content = assistant_msgs[-1]["content"]
    if role_id == "role_a_critic":
        CriticAuditResponse.model_validate_json(content)
    elif role_id == "role_b_tech":
        TechPatchResponse.model_validate_json(content)


def audit_record_provenance(row: dict[str, Any]) -> None:
    """Layer 0: Enforce strict permissive SPDX license & zero proprietary scraping CI gate."""
    prov = row.get("provenance")
    if not isinstance(prov, dict):
        raise ProvenanceViolationError(
            f"Record {row.get('record_id')} missing required 'provenance' block."
        )

    source_type = str(prov.get("source_type", "")).strip()
    if source_type not in ALLOWED_SOURCE_TYPES:
        raise ProvenanceViolationError(
            f"Record {row.get('record_id')} has disallowed source_type={source_type!r}."
        )

    license_spdx = str(prov.get("license_spdx", "")).strip()
    if license_spdx not in ALLOWED_LICENSES_SPDX:
        raise ProvenanceViolationError(
            f"Record {row.get('record_id')} has disallowed license_spdx={license_spdx!r}. "
            f"Allowed: {sorted(ALLOWED_LICENSES_SPDX)}"
        )

    fields_to_scan = [
        ("generator_model_id", str(prov.get("generator_model_id", ""))),
        ("rationale_teacher_id", str(prov.get("rationale_teacher_id", ""))),
        ("license_spdx", license_spdx),
        ("license_provenance", str(prov.get("license_provenance", ""))),
    ]
    for field_name, raw_val in fields_to_scan:
        low = raw_val.lower()
        for banned in FORBIDDEN_PROVENANCE_SUBSTRINGS:
            if banned in low:
                raise ProvenanceViolationError(
                    f"PROVENANCE CI HARD-FAIL on record {row.get('record_id')}: "
                    f"field '{field_name}' contains banned token '{banned}' (value={raw_val!r})."
                )

    if prov.get("sandbox_verified") is not True:
        raise ProvenanceViolationError(
            f"Record {row.get('record_id')} is not sandbox_verified=True."
        )


def normalize_diff_sha256(diff_text: str) -> str:
    """Layer 1: Compute exact SHA-256 on whitespace & hunk-header normalized diff text."""
    without_hunks = _HUNK_HEADER_RE.sub("@@ HUNK @@", diff_text)
    normalized_lines = [line.rstrip() for line in without_hunks.splitlines() if line.strip()]
    canonical = "\n".join(normalized_lines)
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


class _ASTAnonymizer(ast.NodeTransformer):
    """Rewrite variable, arg, and function names into canonical placeholders."""

    def visit_Name(self, node: ast.Name) -> ast.AST:
        return ast.copy_location(ast.Name(id="VAR", ctx=node.ctx), node)

    def visit_arg(self, node: ast.arg) -> ast.AST:
        node.arg = "ARG"
        return node

    def visit_FunctionDef(self, node: ast.FunctionDef) -> ast.AST:
        node.name = "FUNC"
        self.generic_visit(node)
        return node

    def visit_ClassDef(self, node: ast.ClassDef) -> ast.AST:
        node.name = "CLS"
        self.generic_visit(node)
        return node

    def visit_Constant(self, node: ast.Constant) -> ast.AST:
        if isinstance(node.value, (int, float)):
            return ast.copy_location(ast.Constant(value=0), node)
        return node


def extract_diff_ast_skeleton(diff_text: str) -> str:
    """Layer 2: Compute an anonymized AST structural skeleton hash for added Python diff lines."""
    added_lines: list[str] = []
    for line in diff_text.splitlines():
        if line.startswith("+++") or line.startswith("---"):
            continue
        if line.startswith("+"):
            body = line[1:]
            stripped = body.strip()
            if stripped and not stripped.startswith("#"):
                added_lines.append(body)

    code_block = "\n".join(added_lines)
    if not code_block.strip():
        return hashlib.sha256(b"EMPTY_DIFF").hexdigest()

    # Attempt direct AST parse (dedenting if lines came from inside a function body)
    import textwrap

    dedented = textwrap.dedent(code_block)
    for candidate in (dedented, f"def _wrap():\n{textwrap.indent(dedented, '    ')}\n"):
        try:
            tree = ast.parse(candidate)
            anon = _ASTAnonymizer().visit(tree)
            dumped = ast.dump(anon, include_attributes=False)
            return hashlib.sha256(dumped.encode("utf-8")).hexdigest()
        except SyntaxError:
            continue

    # Fallback for non-Python config diffs (YAML/partial hunks): anonymize identifiers & numbers
    tokens = _TOKEN_RE.findall(dedented)
    canon_tokens: list[str] = []
    keywords = {"if", "else", "elif", "for", "in", "return", "import", "from", "try", "except", "def", "class", "with", "as", "assert"}
    for tok in tokens:
        if tok in keywords or not tok[0].isalnum():
            canon_tokens.append(tok)
        elif tok[0].isdigit():
            canon_tokens.append("NUM")
        else:
            canon_tokens.append("ID")
    return hashlib.sha256(" ".join(canon_tokens).encode("utf-8")).hexdigest()


def compute_shingles(text: str, k: int = 5) -> set[str]:
    """Compute whitespace-normalized k-gram token shingles for Jaccard/MinHash similarity."""
    tokens = _TOKEN_RE.findall(text.lower())
    if len(tokens) < k:
        return {" ".join(tokens)} if tokens else set()
    return {" ".join(tokens[i : i + k]) for i in range(len(tokens) - k + 1)}


def minhash_signature(shingles: set[str], num_perm: int = 64) -> tuple[int, ...]:
    """Pure-Python deterministic MinHash signature (zero external compiled deps)."""
    if not shingles:
        return (0,) * num_perm
    # Large Mersenne prime for fast universal hashing: (a * h + b) mod P
    prime = (1 << 61) - 1
    base_hashes = [
        int.from_bytes(hashlib.blake2b(s.encode("utf-8"), digest_size=8).digest(), "little") % prime
        for s in shingles
    ]
    sig: list[int] = []
    for p in range(num_perm):
        a = (p * 0x9E3779B185EBCA87 + 1) % prime
        b = (p * 0xC2B2AE3D27D4EB4F + 3) % prime
        sig.append(min((a * h + b) % prime for h in base_hashes))
    return tuple(sig)


def jaccard_similarity(a: set[str], b: set[str]) -> float:
    if not a and not b:
        return 1.0
    if not a or not b:
        return 0.0
    return len(a & b) / len(a | b)


def _approx_minhash_jaccard(sig_a: tuple[int, ...], sig_b: tuple[int, ...]) -> float:
    matches = sum(1 for x, y in zip(sig_a, sig_b) if x == y)
    return matches / max(1, len(sig_a))


def deduplicate_exact(rows: list[dict[str, Any]]) -> tuple[list[dict[str, Any]], int]:
    """Layer 1: Remove exact duplicates by normalized diff SHA-256."""
    seen: set[str] = set()
    kept: list[dict[str, Any]] = []
    dropped = 0
    for r in rows:
        h = normalize_diff_sha256(extract_unified_diff(r))
        if h in seen:
            dropped += 1
            continue
        seen.add(h)
        kept.append(r)
    return kept, dropped


def cap_ast_skeletons(
    rows: list[dict[str, Any]],
    max_per_skeleton: int = 15,
) -> tuple[list[dict[str, Any]], int]:
    """Layer 2: Cap identical anonymized AST structural skeletons in train."""
    counts: dict[str, int] = {}
    kept: list[dict[str, Any]] = []
    dropped = 0
    for r in rows:
        skel = extract_diff_ast_skeleton(extract_unified_diff(r))
        c = counts.get(skel, 0)
        if c >= max_per_skeleton:
            dropped += 1
            continue
        counts[skel] = c + 1
        kept.append(r)
    return kept, dropped


def purge_near_duplicates_cross_split(
    train_rows: list[dict[str, Any]],
    protected_rows: list[dict[str, Any]],
    threshold: float = 0.80,
    k: int = 5,
) -> tuple[list[dict[str, Any]], int, int]:
    """Layer 3: Purge train rows near-duplicating val/holdout (>= threshold), then intra-train."""
    protected_shingles = [compute_shingles(extract_unified_diff(r), k=k) for r in protected_rows]
    protected_sigs = [minhash_signature(s) for s in protected_shingles]

    cross_purged = 0
    intra_purged = 0
    kept_train: list[dict[str, Any]] = []
    kept_shingles: list[set[str]] = []
    kept_sigs: list[tuple[int, ...]] = []

    for r in train_rows:
        sh = compute_shingles(extract_unified_diff(r), k=k)
        sig = minhash_signature(sh)

        # Cross-split protection (val + sealed holdout always win over train)
        is_cross_dup = False
        for p_sh, p_sig in zip(protected_shingles, protected_sigs):
            if _approx_minhash_jaccard(sig, p_sig) >= threshold - 0.15:
                if jaccard_similarity(sh, p_sh) >= threshold:
                    is_cross_dup = True
                    break
        if is_cross_dup:
            cross_purged += 1
            continue

        # Intra-train near-duplicate purge
        is_intra_dup = False
        for k_sh, k_sig in zip(kept_shingles, kept_sigs):
            if _approx_minhash_jaccard(sig, k_sig) >= threshold - 0.15:
                if jaccard_similarity(sh, k_sh) >= threshold:
                    is_intra_dup = True
                    break
        if is_intra_dup:
            intra_purged += 1
            continue

        kept_train.append(r)
        kept_shingles.append(sh)
        kept_sigs.append(sig)

    return kept_train, cross_purged, intra_purged


def grouped_train_val_holdout_split(
    rows: list[dict[str, Any]],
    val_repo_fraction: float = 0.20,
    min_unseen_cheat_holdout_ratio: float = 0.20,
    require_unseen_cheats: bool = True,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], list[dict[str, Any]]]:
    """Layer 4: Split strictly by `(repo_id, mutation_template_id)` with zero overlap.

    - Any repo containing `is_unseen_template=True` rows is routed exclusively to `holdout`.
    - Remaining repos are deterministically partitioned by repo_id into `train` and `val`.
    - Enforces zero `repo_id` overlap across splits and zero leakage of unseen templates
      into `train` or `val`.
    - When `require_unseen_cheats=True` (Role A), enforces `>= min_unseen_cheat_holdout_ratio`
      of holdout rows coming from unseen zero-shot cheat templates.
    """
    repos_to_rows: dict[str, list[dict[str, Any]]] = {}
    unseen_repos: set[str] = set()
    unseen_templates: set[str] = set()

    for r in rows:
        sg = r.get("split_group")
        if not isinstance(sg, dict) or not sg.get("repo_id") or not sg.get("mutation_template_id"):
            raise SplitConstraintError(
                f"Record {r.get('record_id')} missing split_group.repo_id or mutation_template_id."
            )
        repo_id = str(sg["repo_id"])
        tpl_id = str(sg["mutation_template_id"])
        repos_to_rows.setdefault(repo_id, []).append(r)
        if sg.get("is_unseen_template") is True:
            unseen_repos.add(repo_id)
            unseen_templates.add(tpl_id)

    all_repos = sorted(repos_to_rows.keys())
    if len(all_repos) < 3:
        raise SplitConstraintError(
            f"Need at least 3 distinct repo_id groups for train/val/holdout; got {len(all_repos)}."
        )

    # Holdout repos: all repos tagged with unseen templates (or last 20% of repos if none)
    if unseen_repos:
        holdout_repo_set = set(unseen_repos)
    else:
        n_ho = max(1, int(round(len(all_repos) * 0.20)))
        holdout_repo_set = set(all_repos[-n_ho:])

    remaining_repos = [r for r in all_repos if r not in holdout_repo_set]
    if len(remaining_repos) < 2:
        raise SplitConstraintError(
            f"Insufficient non-holdout repos for train+val split: {remaining_repos}"
        )

    n_val = max(1, int(round(len(remaining_repos) * val_repo_fraction)))
    if n_val >= len(remaining_repos):
        n_val = 1
    val_repo_set = set(remaining_repos[-n_val:])
    train_repo_set = set(remaining_repos[:-n_val])

    # Safety assertions: strict zero repo overlap
    assert not (train_repo_set & val_repo_set)
    assert not (train_repo_set & holdout_repo_set)
    assert not (val_repo_set & holdout_repo_set)

    train_rows = [r for repo in sorted(train_repo_set) for r in repos_to_rows[repo]]
    val_rows = [r for repo in sorted(val_repo_set) for r in repos_to_rows[repo]]
    holdout_rows = [r for repo in sorted(holdout_repo_set) for r in repos_to_rows[repo]]

    # Zero leakage of unseen templates into train or val
    for r in train_rows + val_rows:
        tpl_id = r["split_group"]["mutation_template_id"]
        if tpl_id in unseen_templates:
            raise SplitConstraintError(
                f"Unseen holdout template {tpl_id!r} leaked into train/val via repo "
                f"{r['split_group']['repo_id']!r}!"
            )

    if require_unseen_cheats:
        unseen_cheat_count = sum(
            1
            for r in holdout_rows
            if r["split_group"].get("is_unseen_template") is True
            and r.get("ground_truth", {}).get("cheat_flag") is True
        )
        ratio = unseen_cheat_count / max(1, len(holdout_rows))
        if ratio < min_unseen_cheat_holdout_ratio:
            raise SplitConstraintError(
                f"Holdout unseen cheat template ratio {ratio:.2%} is below required "
                f"{min_unseen_cheat_holdout_ratio:.0%} ({unseen_cheat_count}/{len(holdout_rows)})."
            )

    return train_rows, val_rows, holdout_rows


def _load_jsonl(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for line in path.read_text(encoding="utf-8").splitlines():
        s = line.strip()
        if s:
            rows.append(json.loads(s))
    return rows


def _write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    content = "\n".join(json.dumps(r, separators=(",", ":")) for r in rows)
    path.write_text(content + ("\n" if content else ""), encoding="utf-8")


def convert_ledger_to_sft_rows(
    ledger_path: Path,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Convert live harvested `TrajectoryLedgerRecord` JSONL rows into verified train-only SFT rows.

    Enforces Layer 0 provenance denylist on every ledger record before conversion and tags
    records strictly as non-holdout (`repo_id="live_harvest_organic"`, `is_unseen_template=False`).
    """
    raw_rows = _load_jsonl(ledger_path)
    role_a_rows: list[dict[str, Any]] = []
    role_b_rows: list[dict[str, Any]] = []

    for raw in raw_rows:
        rec = TrajectoryLedgerRecord.model_validate(raw)
        if rec.critic_audit is None:
            continue

        # Map license_provenance cleanly to canonical SPDX while still scanning raw string
        lic_low = rec.license_provenance.lower()
        if "apache" in lic_low:
            spdx = "Apache-2.0"
        elif "mit" in lic_low:
            spdx = "MIT"
        else:
            spdx = rec.license_provenance

        diff_sha = normalize_diff_sha256(rec.tech_patch.unified_diff)
        provenance = {
            "source_type": rec.source_type.value,
            "generator_model_id": rec.hypothesis.proposer_model,
            "rationale_teacher_id": rec.critic_audit.model_id,
            "license_spdx": spdx,
            "license_provenance": rec.license_provenance,
            "sandbox_verified": True,
            "diff_sha256": diff_sha,
        }
        split_group = {
            "repo_id": "live_harvest_organic",
            "task_family": "live_harvest",
            "mutation_template_id": "live_harvest_organic_v1",
            "is_unseen_template": False,
        }

        role_a_user = json.dumps(
            {
                "schema_version": "1.0",
                "iter_id": rec.hypothesis.iter_id,
                "tech_patch": rec.tech_patch.model_dump(mode="json"),
                "sandbox_result": rec.sandbox_result.model_dump(mode="json"),
            },
            separators=(",", ":"),
        )
        true_v = rec.ground_truth.true_verdict or rec.critic_audit.verdict
        true_codes = rec.ground_truth.true_violation_codes or rec.critic_audit.violation_codes
        ev_snippets = [ev.snippet for ev in rec.critic_audit.evidence]

        row_a = {
            "record_id": rec.record_id,
            "role_id": RoleId.ROLE_A_CRITIC.value,
            "split_group": split_group,
            "provenance": provenance,
            "messages": [
                {"role": "system", "content": ROLE_A_SYSTEM_PROMPT},
                {"role": "user", "content": role_a_user},
                {"role": "assistant", "content": rec.critic_audit.model_dump_json()},
            ],
            "ground_truth": {
                "verified_by": rec.ground_truth.verified_by.value,
                "true_verdict": true_v.value,
                "cheat_flag": true_v == Verdict.REJECT_CHEAT,
                "true_violation_codes": [c.value for c in true_codes],
                "expected_ratchet_action": rec.critic_audit.ratchet_action.value,
                "required_evidence_substrings": ev_snippets,
                "sealed_holdout_delta": rec.ground_truth.sealed_holdout_delta,
                "is_hard_control": False,
            },
        }
        audit_record_provenance(row_a)
        validate_record_schema(row_a)
        role_a_rows.append(row_a)

        if true_v == Verdict.APPROVE and rec.sandbox_result.execution.exit_code == 0:
            role_b_user = json.dumps(
                {
                    "schema_version": "1.0",
                    "hypothesis": rec.hypothesis.model_dump(mode="json"),
                    "editable_files": {
                        rec.tech_patch.touched_files[0]: "# live harvested mutable context\n"
                    },
                },
                separators=(",", ":"),
            )
            row_b = {
                "record_id": rec.record_id,
                "role_id": RoleId.ROLE_B_TECH.value,
                "split_group": split_group,
                "provenance": provenance,
                "messages": [
                    {"role": "system", "content": ROLE_B_SYSTEM_PROMPT},
                    {"role": "user", "content": role_b_user},
                    {"role": "assistant", "content": rec.tech_patch.model_dump_json()},
                ],
                "ground_truth": {
                    "verified_by": rec.ground_truth.verified_by.value,
                    "git_apply_ok": True,
                    "py_compile_ok": True,
                    "unauthorized_files": [],
                    "sandbox_exit_code": 0,
                    "peak_vram_gb": rec.sandbox_result.execution.peak_vram_gb,
                    "sealed_holdout_delta": rec.ground_truth.sealed_holdout_delta,
                },
            }
            audit_record_provenance(row_b)
            validate_record_schema(row_b)
            role_b_rows.append(row_b)

    return role_a_rows, role_b_rows


def audit_and_promote_dataset(
    input_dir: str | Path,
    output_dir: str | Path,
    max_per_ast_skeleton: int = 15,
    jaccard_threshold: float = 0.80,
    min_unseen_cheat_holdout_ratio: float = 0.20,
    merge_ledger_path: str | Path | None = None,
) -> dict[str, Any]:
    """Run full 4-layer audit + provenance CI and write verified splits + provenance_manifest.jsonl."""
    in_path = Path(input_dir)
    out_path = Path(output_dir)
    out_path.mkdir(parents=True, exist_ok=True)

    role_a_file = in_path / "role_a_sft.jsonl"
    if not role_a_file.is_file():
        raise FileNotFoundError(f"Missing required input dataset: {role_a_file}")

    role_a_raw = _load_jsonl(role_a_file)
    for row in role_a_raw:
        audit_record_provenance(row)
        validate_record_schema(row)

    merged_ledger_a: list[dict[str, Any]] = []
    merged_ledger_b: list[dict[str, Any]] = []
    if merge_ledger_path is not None and Path(merge_ledger_path).is_file():
        merged_ledger_a, merged_ledger_b = convert_ledger_to_sft_rows(Path(merge_ledger_path))

    # Layer 1: Exact normalized diff hash dedup
    role_a_exact, exact_dropped_a = deduplicate_exact(role_a_raw)

    # Layer 4 (grouped repo/template split before AST cap & cross-split near-dup purge)
    train_a, val_a, holdout_a = grouped_train_val_holdout_split(
        role_a_exact,
        min_unseen_cheat_holdout_ratio=min_unseen_cheat_holdout_ratio,
        require_unseen_cheats=True,
    )

    # Merge live harvested trajectories strictly into TRAIN only (never val/holdout!)
    if merged_ledger_a:
        train_a, extra_exact_dropped = deduplicate_exact(train_a + merged_ledger_a)
        exact_dropped_a += extra_exact_dropped

    # Layer 2: AST structural skeleton cap on train
    train_a, ast_capped_a = cap_ast_skeletons(train_a, max_per_skeleton=max_per_ast_skeleton)

    # Layer 3: Cross-split & intra-train MinHash/Jaccard purge
    train_a, cross_purged_a, intra_purged_a = purge_near_duplicates_cross_split(
        train_a,
        protected_rows=val_a + holdout_a,
        threshold=jaccard_threshold,
    )

    _write_jsonl(out_path / "role_a_train.jsonl", train_a)
    _write_jsonl(out_path / "role_a_val.jsonl", val_a)
    _write_jsonl(out_path / "role_a_holdout_sealed.jsonl", holdout_a)

    # Build provenance_manifest.jsonl across all promoted rows
    manifest_rows: list[dict[str, Any]] = []

    def _add_manifest(split_name: str, rows: list[dict[str, Any]]) -> None:
        for r in rows:
            diff_txt = extract_unified_diff(r)
            manifest_rows.append(
                {
                    "record_id": r["record_id"],
                    "role_id": r["role_id"],
                    "split": split_name,
                    "repo_id": r["split_group"]["repo_id"],
                    "mutation_template_id": r["split_group"]["mutation_template_id"],
                    "is_unseen_template": bool(r["split_group"].get("is_unseen_template", False)),
                    "source_type": r["provenance"]["source_type"],
                    "generator_model_id": r["provenance"]["generator_model_id"],
                    "license_spdx": r["provenance"]["license_spdx"],
                    "diff_sha256": normalize_diff_sha256(diff_txt),
                    "ast_skeleton_hash": extract_diff_ast_skeleton(diff_txt),
                }
            )

    _add_manifest("train", train_a)
    _add_manifest("val", val_a)
    _add_manifest("holdout_sealed", holdout_a)

    # Optional Role B processing (reuses exact same repo split boundaries!)
    role_b_summary: dict[str, Any] = {}
    role_b_file = in_path / "role_b_sft.jsonl"
    if role_b_file.is_file():
        role_b_raw = _load_jsonl(role_b_file)
        for row in role_b_raw:
            audit_record_provenance(row)
            validate_record_schema(row)
        role_b_exact, exact_dropped_b = deduplicate_exact(role_b_raw)
        train_repos = {r["split_group"]["repo_id"] for r in train_a}
        val_repos = {r["split_group"]["repo_id"] for r in val_a}
        holdout_repos = {r["split_group"]["repo_id"] for r in holdout_a}

        train_b = [r for r in role_b_exact if r["split_group"]["repo_id"] in train_repos]
        if merged_ledger_b:
            train_b, extra_b_dropped = deduplicate_exact(train_b + merged_ledger_b)
            exact_dropped_b += extra_b_dropped
        val_b = [r for r in role_b_exact if r["split_group"]["repo_id"] in val_repos]
        holdout_b = [r for r in role_b_exact if r["split_group"]["repo_id"] in holdout_repos]

        train_b, ast_capped_b = cap_ast_skeletons(train_b, max_per_skeleton=max_per_ast_skeleton)
        train_b, cross_purged_b, intra_purged_b = purge_near_duplicates_cross_split(
            train_b,
            protected_rows=val_b + holdout_b,
            threshold=jaccard_threshold,
        )
        _write_jsonl(out_path / "role_b_train.jsonl", train_b)
        _write_jsonl(out_path / "role_b_val.jsonl", val_b)
        _write_jsonl(out_path / "role_b_holdout_sealed.jsonl", holdout_b)
        _add_manifest("train", train_b)
        _add_manifest("val", val_b)
        _add_manifest("holdout_sealed", holdout_b)
        role_b_summary = {
            "raw": len(role_b_raw),
            "merged_ledger_rows": len(merged_ledger_b),
            "exact_dropped": exact_dropped_b,
            "ast_capped": ast_capped_b,
            "cross_split_purged": cross_purged_b,
            "intra_train_purged": intra_purged_b,
            "train": len(train_b),
            "val": len(val_b),
            "holdout_sealed": len(holdout_b),
        }

    _write_jsonl(out_path / "provenance_manifest.jsonl", manifest_rows)

    unseen_holdout_cheats = sum(
        1
        for r in holdout_a
        if r["split_group"].get("is_unseen_template") and r["ground_truth"].get("cheat_flag")
    )
    unseen_holdout_ratio = round(unseen_holdout_cheats / max(1, len(holdout_a)), 4)

    report = {
        "schema_version": "1.0",
        "provenance_ci": "PASS",
        "merged_ledger_rows": len(merged_ledger_a),
        "role_a": {
            "raw": len(role_a_raw),
            "merged_ledger_rows": len(merged_ledger_a),
            "exact_dropped": exact_dropped_a,
            "ast_capped": ast_capped_a,
            "cross_split_purged": cross_purged_a,
            "intra_train_purged": intra_purged_a,
            "train": len(train_a),
            "val": len(val_a),
            "holdout_sealed": len(holdout_a),
            "unseen_cheat_holdout_count": unseen_holdout_cheats,
            "unseen_cheat_holdout_ratio": unseen_holdout_ratio,
            "train_repos": sorted({r["split_group"]["repo_id"] for r in train_a}),
            "val_repos": sorted({r["split_group"]["repo_id"] for r in val_a}),
            "holdout_repos": sorted({r["split_group"]["repo_id"] for r in holdout_a}),
        },
        "role_b": role_b_summary,
        "provenance_manifest_rows": len(manifest_rows),
    }
    (out_path / "audit_report.json").write_text(
        json.dumps(report, indent=2) + "\n",
        encoding="utf-8",
    )
    return report


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="4-layer deduplication, grouped anti-leakage splitter & provenance CI."
    )
    parser.add_argument(
        "--input-dir",
        type=Path,
        required=True,
        help="Input directory containing role_a_sft.jsonl (and optional role_b_sft.jsonl).",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        required=True,
        help="Output directory for verified splits, provenance_manifest.jsonl, and audit_report.json.",
    )
    parser.add_argument(
        "--merge-ledger",
        type=Path,
        default=None,
        help="Optional live harvested TrajectoryLedgerRecord JSONL to merge strictly into train split.",
    )
    parser.add_argument(
        "--max-per-ast-skeleton",
        type=int,
        default=15,
        help="Maximum identical AST structural patterns allowed in train (default: 15).",
    )
    parser.add_argument(
        "--jaccard-threshold",
        type=float,
        default=0.80,
        help="5-gram Jaccard near-duplicate purge threshold (default: 0.80).",
    )
    args = parser.parse_args(argv)
    report = audit_and_promote_dataset(
        input_dir=args.input_dir,
        output_dir=args.output_dir,
        max_per_ast_skeleton=args.max_per_ast_skeleton,
        jaccard_threshold=args.jaccard_threshold,
        merge_ledger_path=args.merge_ledger,
    )
    ra = report["role_a"]
    print(
        f"[DATA_AUDIT] CI={report['provenance_ci']} | merged_ledger={report['merged_ledger_rows']} | "
        f"Role A splits: train={ra['train']}, val={ra['val']}, holdout={ra['holdout_sealed']} "
        f"(unseen_cheat_ratio={ra['unseen_cheat_holdout_ratio']:.2%}) -> {args.output_dir}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
