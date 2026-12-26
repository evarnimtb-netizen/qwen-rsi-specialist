"""Frontier Open-Weight Teacher Distillation CLI Wrapper (Apache 2.0 / MIT).

Thin convenience wrapper over `src.multi_teacher_harvest` defaulting to `--backend openai_api`
with presets for sanctioned open-weight frontier APIs (DeepSeek / OpenRouter Qwen3-Coder-480B,
GLM-5.3, Kimi K3), enforcing the exact same:
  - Hard proprietary-model blocklist (zero Claude / OpenAI GPT / Gemini scraping)
  - Hard `--max-usd-budget` cost-cap stop (default `$5.00`)
  - 100% deterministic Python subprocess sandbox + AST + dev/sealed-oracle rejection filter!

CLI usage:
    python -m src.frontier_teacher_distill --provider deepseek --models deepseek-flash,deepseek-v4-pro \
        --max-usd-budget 5.0 --output-dir datasets/frontier_teacher_harvest
    python -m src.frontier_teacher_distill --provider openrouter \
        --models qwen/qwen3-coder,z-ai/glm-5.3,moonshotai/kimi-k3 \
        --max-usd-budget 5.0 --output-dir datasets/frontier_teacher_harvest
    python -m src.frontier_teacher_distill --backend dry_run --output-dir /tmp/frontier_dry
"""

from __future__ import annotations

import argparse
from pathlib import Path

from src.multi_teacher_harvest import _parse_models_arg, run_multi_teacher_harvest


def build_arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description="Frontier Open-Weight Teacher Sandbox-Filtered Distillation CLI (Apache-2.0 / MIT)."
    )
    p.add_argument(
        "--backend",
        choices=["openai_api", "unsloth_l4", "dry_run"],
        default="openai_api",
        help="Execution backend (default: openai_api).",
    )
    p.add_argument("--provider", choices=["deepseek", "openrouter", "custom"], default="deepseek")
    p.add_argument("--base-url", type=str, default=None)
    p.add_argument("--api-key", type=str, default=None)
    p.add_argument(
        "--models",
        nargs="+",
        default=None,
        help="Space or comma-separated open-weight frontier models (e.g., deepseek-flash,deepseek-v4-pro).",
    )
    p.add_argument("--num-repos", type=int, default=36)
    p.add_argument("--pass-k", type=int, default=3)
    p.add_argument("--temperature", type=float, default=0.7)
    p.add_argument("--max-usd-budget", type=float, default=5.0)
    p.add_argument("--max-wall-minutes", type=float, default=None)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--output-dir", type=Path, required=True)
    return p


def main(argv: list[str] | None = None) -> int:
    args = build_arg_parser().parse_args(argv)
    summary = run_multi_teacher_harvest(
        output_dir=args.output_dir,
        backend=args.backend,
        models=_parse_models_arg(args.models),
        provider=args.provider,
        base_url=args.base_url,
        api_key=args.api_key,
        num_repos=args.num_repos,
        pass_k=args.pass_k,
        temperature=args.temperature,
        max_usd_budget=args.max_usd_budget,
        max_wall_minutes=args.max_wall_minutes,
        seed=args.seed,
    )
    st = summary["stats"]
    print(
        f"[FRONTIER_DISTILL] backend={summary['backend']} | "
        f"role_a={st['role_a_kept']} | role_b={st['role_b_kept']} | "
        f"spent=${summary['cost_tracking']['spent_usd']:.4f} -> {args.output_dir}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
