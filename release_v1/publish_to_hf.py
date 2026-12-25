"""Dry-Run-by-Default Hugging Face Release Packager & Compliance Gate (Apache 2.0).

Packages `Qwen3-8B-RSI-Critic-v1` and/or `Qwen3-8B-RSI-Tech-v1` LoRA adapters
together with their Model Card (`README.md`), `LICENSE`, and `PROVENANCE.json`.

Safety Rules:
  - DRY-RUN BY DEFAULT: makes ZERO network calls unless `--push` is explicitly passed.
  - HARD COMPLIANCE GATE: verifies `PROVENANCE.json` (Apache-2.0, zero proprietary
    Gemini/OpenAI/Claude scraping, clean commercial license), valid HF YAML Model Card
    frontmatter (`license: apache-2.0`, `base_model: Qwen/Qwen3-8B`, zero images),
    Apache 2.0 `LICENSE`, and intact `eval_readonly/eval_manifest.sha256` before
    staging or uploading anything.

Usage:
    python3 release_v1/publish_to_hf.py --dry-run
    python3 release_v1/publish_to_hf.py --target critic --adapter-dir <path> --repo-id EvaRnimtb/Qwen3-8B-RSI-Critic-v1 --push
"""

from __future__ import annotations

import argparse
import json
import shutil
import sys
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.sandbox_runner import verify_eval_manifest  # noqa: E402

TECH_CHECKPOINT_PRESETS: dict[str, str] = {
    "v1.2": "checkpoints/v1_2_grand_slam_20261225_034714_sft/checkpoint-best",
    "v1.1": "checkpoints/path_b_v1_1_20261225_000911_sft/checkpoint-best",
    "v1.0": "checkpoints/milestone2_role_b_20261224_210247_sft/checkpoint-best",
}

TARGETS: dict[str, dict[str, str]] = {
    "critic": {
        "name": "Qwen3-8B-RSI-Critic-v1",
        "card_rel": "release_v1/huggingface_critic_v1/README.md",
        "default_repo_id": "EvaRnimtb/Qwen3-8B-RSI-Critic-v1",
        "default_adapter_rel": "checkpoints/v2_great_20261224_171119_dpo/checkpoint-best",
    },
    "tech": {
        "name": "Qwen3-8B-RSI-Tech-v1",
        "card_rel": "release_v1/huggingface_tech_v1/README.md",
        "default_repo_id": "EvaRnimtb/Qwen3-8B-RSI-Tech-v1",
        "default_adapter_rel": TECH_CHECKPOINT_PRESETS["v1.2"],
    },
}

ADAPTER_WEIGHT_EXTENSIONS = (".safetensors", ".bin", ".json", ".jinja", ".model", ".txt")


def verify_model_card(card_path: Path) -> list[str]:
    """Validate HF YAML frontmatter, Apache 2.0 license, base_model, and zero images."""
    errors: list[str] = []
    if not card_path.is_file():
        return [f"MISSING_MODEL_CARD:{card_path}"]

    text = card_path.read_text(encoding="utf-8")
    if not text.startswith("---\n"):
        errors.append(f"MISSING_YAML_FRONTMATTER:{card_path.name}")
    else:
        end_idx = text.find("\n---\n", 4)
        if end_idx == -1:
            errors.append(f"UNCLOSED_YAML_FRONTMATTER:{card_path.name}")
        else:
            fm = text[4:end_idx]
            if "license: apache-2.0" not in fm:
                errors.append(f"MISSING_APACHE2_FRONTMATTER:{card_path.name}")
            if "base_model: Qwen/Qwen3-8B" not in fm:
                errors.append(f"MISSING_BASE_MODEL_FRONTMATTER:{card_path.name}")

    if "![" in text:
        errors.append(f"FORBIDDEN_MARKDOWN_IMAGE:{card_path.name}")
    return errors


def verify_release_compliance(repo_root: Path, selected_targets: list[str]) -> dict[str, Any]:
    """Run all mandatory license, provenance, manifest, and Model Card checks."""
    errors: list[str] = []

    license_path = repo_root / "LICENSE"
    if not license_path.is_file():
        errors.append("MISSING_LICENSE")
    else:
        lic_text = license_path.read_text(encoding="utf-8")
        if "Apache License" not in lic_text or "Version 2.0" not in lic_text:
            errors.append("LICENSE_NOT_APACHE_2_0")

    prov_path = repo_root / "PROVENANCE.json"
    prov_data: dict[str, Any] = {}
    if not prov_path.is_file():
        errors.append("MISSING_PROVENANCE_JSON")
    else:
        prov_data = json.loads(prov_path.read_text(encoding="utf-8"))
        if prov_data.get("repository_license") != "Apache-2.0":
            errors.append("PROVENANCE_LICENSE_MISMATCH")
        att = prov_data.get("attestation", {})
        if att.get("zero_gemini_openai_claude_scraping") is not True:
            errors.append("PROVENANCE_SCRAPING_ATTESTATION_FALSE")
        if att.get("commercial_license_clean") is not True:
            errors.append("PROVENANCE_COMMERCIAL_CLEAN_FALSE")

    eval_ok, eval_errs = verify_eval_manifest(repo_root / "eval_readonly")
    if not eval_ok:
        errors.extend([f"EVAL_MANIFEST:{e}" for e in eval_errs])

    for tgt in selected_targets:
        card_path = repo_root / TARGETS[tgt]["card_rel"]
        errors.extend(verify_model_card(card_path))

    return {
        "passed": len(errors) == 0,
        "errors": errors,
        "repository_license": prov_data.get("repository_license"),
        "zero_proprietary_scraping": prov_data.get("attestation", {}).get(
            "zero_gemini_openai_claude_scraping"
        ),
        "eval_readonly_manifest_ok": eval_ok,
    }


def stage_release_bundle(
    repo_root: Path,
    target_key: str,
    staging_root: Path,
    adapter_dir: Path | None = None,
) -> dict[str, Any]:
    """Assemble a clean local staging directory with Model Card, LICENSE, PROVENANCE, and optional adapter."""
    meta = TARGETS[target_key]
    bundle_dir = staging_root / meta["name"]
    if bundle_dir.exists():
        shutil.rmtree(bundle_dir)
    bundle_dir.mkdir(parents=True, exist_ok=True)

    files_staged: list[str] = []
    for src, dst_name in (
        (repo_root / meta["card_rel"], "README.md"),
        (repo_root / "LICENSE", "LICENSE"),
        (repo_root / "PROVENANCE.json", "PROVENANCE.json"),
    ):
        shutil.copy2(src, bundle_dir / dst_name)
        files_staged.append(dst_name)

    adapter_files: list[str] = []
    if adapter_dir is not None:
        if not adapter_dir.is_dir():
            raise FileNotFoundError(f"Adapter directory not found: {adapter_dir}")
        for item in sorted(adapter_dir.iterdir()):
            if item.is_file() and item.suffix.lower() in ADAPTER_WEIGHT_EXTENSIONS:
                shutil.copy2(item, bundle_dir / item.name)
                adapter_files.append(item.name)
                files_staged.append(item.name)

    return {
        "target": target_key,
        "artifact_name": meta["name"],
        "bundle_dir": str(bundle_dir),
        "files_staged": files_staged,
        "adapter_attached": bool(adapter_files),
        "adapter_files": adapter_files,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Package and optionally publish Qwen RSI Specialist v1.0 LoRA adapters to Hugging Face."
    )
    parser.add_argument(
        "--target",
        choices=["critic", "tech", "both"],
        default="both",
        help="Which specialist release bundle to package (default: both).",
    )
    parser.add_argument(
        "--adapter-dir",
        type=Path,
        default=None,
        help=(
            "Path to local LoRA checkpoint-best directory "
            "(defaults to official checkpoint per target when omitted)."
        ),
    )
    parser.add_argument(
        "--tech-checkpoint",
        type=str,
        default="v1.2",
        help=(
            "Role B checkpoint preset ('v1.2' default 97.50%% multi-file long-context, "
            "'v1.1' live single-file RSI champion, 'v1.0' 100%% short-diff SFT) or custom path."
        ),
    )
    parser.add_argument(
        "--repo-id",
        type=str,
        default=None,
        help="Target Hugging Face repo_id (e.g., EvaRnimtb/Qwen3-8B-RSI-Critic-v1).",
    )
    parser.add_argument(
        "--staging-dir",
        type=Path,
        default=None,
        help="Optional local staging directory to write packaged bundle(s).",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        default=False,
        help="Validate compliance and preview/stage bundle without network upload (default behavior).",
    )
    parser.add_argument(
        "--push",
        action="store_true",
        default=False,
        help="Explicit opt-in required to upload staged bundle to Hugging Face Hub.",
    )
    args = parser.parse_args(argv)

    if args.push and args.dry_run:
        raise SystemExit("ERROR: Cannot combine --push and --dry-run.")

    selected = ["critic", "tech"] if args.target == "both" else [args.target]
    compliance = verify_release_compliance(REPO_ROOT, selected)
    if not compliance["passed"]:
        print(json.dumps({"status": "COMPLIANCE_FAILED", "compliance": compliance}, indent=2))
        return 1

    def _resolve_target_adapter_rel(tgt: str) -> str:
        if tgt == "tech" and args.tech_checkpoint:
            return TECH_CHECKPOINT_PRESETS.get(args.tech_checkpoint, args.tech_checkpoint)
        return TARGETS[tgt]["default_adapter_rel"]

    mode = "PUSH" if args.push else "DRY_RUN"
    bundles: list[dict[str, Any]] = []

    if args.staging_dir is not None:
        for tgt in selected:
            adapter_rel = _resolve_target_adapter_rel(tgt)
            resolved_adapter = args.adapter_dir if len(selected) == 1 else None
            if resolved_adapter is None:
                cand_path = Path(adapter_rel)
                candidate = cand_path if cand_path.is_absolute() else (REPO_ROOT / cand_path)
                if candidate.is_dir():
                    resolved_adapter = candidate
            bundles.append(
                stage_release_bundle(
                    REPO_ROOT,
                    tgt,
                    args.staging_dir.resolve(),
                    adapter_dir=resolved_adapter,
                )
            )
    else:
        for tgt in selected:
            meta = TARGETS[tgt]
            adapter_rel = _resolve_target_adapter_rel(tgt)
            entry: dict[str, Any] = {
                "target": tgt,
                "artifact_name": meta["name"],
                "repo_id": args.repo_id or meta["default_repo_id"],
                "files_planned": [meta["card_rel"], "LICENSE", "PROVENANCE.json"],
                "default_adapter_rel": adapter_rel,
                "adapter_dir": str(args.adapter_dir) if args.adapter_dir else adapter_rel,
            }
            if tgt == "tech":
                entry["available_tech_presets"] = dict(TECH_CHECKPOINT_PRESETS)
            bundles.append(entry)

    if not args.push:
        print(
            json.dumps(
                {
                    "status": "DRY_RUN_PASS",
                    "mode": mode,
                    "network_calls_made": 0,
                    "compliance": compliance,
                    "bundles": bundles,
                },
                indent=2,
            )
        )
        return 0

    # Explicit --push path (single target + real adapter_dir + real repo_id required)
    if len(selected) != 1:
        raise SystemExit("ERROR: --push requires --target critic OR --target tech (one repo per push).")
    sel_adapter_rel = _resolve_target_adapter_rel(selected[0])
    sel_cand = Path(sel_adapter_rel)
    push_adapter_dir = args.adapter_dir or (sel_cand if sel_cand.is_absolute() else (REPO_ROOT / sel_cand))
    if not push_adapter_dir.is_dir():
        raise SystemExit(
            f"ERROR: --push requires an existing --adapter-dir containing checkpoint weights "
            f"(checked: {push_adapter_dir})."
        )
    if not args.repo_id or "<your-hf" in args.repo_id:
        raise SystemExit("ERROR: --push requires an explicit Hugging Face --repo-id <org/model-name>.")

    import tempfile
    from huggingface_hub import HfApi  # lazy import strictly inside --push

    with tempfile.TemporaryDirectory(prefix="hf_release_v1_") as tmp:
        staged = stage_release_bundle(REPO_ROOT, selected[0], Path(tmp), adapter_dir=push_adapter_dir)
        if not staged["adapter_attached"]:
            raise SystemExit(f"ERROR: No adapter weight files found in {args.adapter_dir}")
        api = HfApi()
        api.create_repo(repo_id=args.repo_id, repo_type="model", exist_ok=True)
        api.upload_folder(
            folder_path=staged["bundle_dir"],
            repo_id=args.repo_id,
            repo_type="model",
            commit_message=f"Release {staged['artifact_name']} (Apache-2.0, verified compliance)",
        )
        print(
            json.dumps(
                {
                    "status": "PUSHED",
                    "repo_id": args.repo_id,
                    "files_uploaded": staged["files_staged"],
                },
                indent=2,
            )
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
