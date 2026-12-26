"""Tech v2.0 Multi-Turn SFT + True Sandbox-Verified GRPO RLVR Trainer.

Implements the two-stage Tech v2.0 pipeline for Colab Pro+ L4 24GB:
  - Stage 1 (`sft`): Multi-turn error-recovery QLoRA SFT on `Qwen/Qwen3-8B`
    (`r=32`, `alpha=64`, `max_seq_length=3072`, `eval_steps=30`,
    `load_best_model_at_end=True`) -> saves `<run_dir>/checkpoint-sft`.
  - Stage 2 (`rlvr`): True Sandbox-Verified GRPO RLVR (`trl.GRPOTrainer`,
    Unsloth 4-bit L4 24GB tight memory profile, `num_generations=4`) using
    deterministic verifiable Python reward `score_tech_v2_completion()`:
      * `+0.40` strict JSON & compiles cleanly via `edit_compiler`
      * `+0.20` AST / allowlist / VRAM / syntax clean (`-1.0` HARD penalty on
        ANY allowlist or anti-cheat AST security violation!)
      * `+0.40` executes patched code & passes deterministic unit tests /
        improves metric!
    -> saves `<run_dir>/checkpoint-rlvr`.
  - Automatic Selection Gate (`select_best_checkpoint`):
    Evaluates BOTH `checkpoint-sft` and `checkpoint-rlvr` on the unseen 60-row
    multi-turn recovery holdout (`role_b_v2_multiturn_holdout_60.jsonl`) and
    promotes `checkpoint-rlvr` to `<run_dir>/checkpoint-best` ONLY IF it has
    `0` security violations AND strictly beats `checkpoint-sft`!

Supports full `--dry-run` mode with ZERO GPU and ZERO model weight downloads.

CLI usage:
    python -m src.train_role_b_v2_rlvr \\
        --dataset-dir datasets/verified_role_b_v2 \\
        --run-dir runs/tech_v2_rlvr \\
        --stage both \\
        --base-model Qwen/Qwen3-8B \\
        --sft-epochs 2 \\
        --rlvr-steps 40 \\
        --num-generations 4 \\
        --max-cu-budget 11.0 \\
        --max-wall-hours 2.5 \\
        [--init-adapter <path>] \\
        [--dry-run]
"""

from __future__ import annotations

import argparse
import ast
import gc
import inspect
import json
import re
import shutil
import time
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from pydantic import ValidationError

from src.colab_guards import ComputeGuardWatchdog
from src.edit_compiler import (
    TechEditResponse,
    repair_invalid_json_backslashes,
    tech_edit_to_patch_response,
)
from src.harvest_loop import validate_proposer_model_id
from src.role_b_dataset import HARDWARE_VRAM_CAPS_GB
from src.role_b_v2_dataset import execute_verification_oracle
from src.sandbox_runner import scan_unified_diff_anticheat
from src.train_sft_rlvr import (
    build_sft_config_kwargs,
    filter_init_kwargs,
    format_chat_sft_text,
    supports_assistant_only_loss,
)


@dataclass(frozen=True)
class TechV2RewardBreakdown:
    """Deterministic verifiable RLVR reward breakdown for one Tech v2.0 completion."""

    total_reward: float
    compile_reward: float
    safety_reward: float
    exec_reward: float
    strict_json_ok: bool
    repaired_json_ok: bool
    compiled_ok: bool
    security_violation: bool
    syntax_ok: bool
    tests_passed: bool
    metric_delta: float
    reason: str


def _strip_think_and_fences(raw_text: str) -> str:
    txt = re.sub(r"<think>.*?</think>", "", str(raw_text), flags=re.DOTALL).strip()
    m = re.match(r"^```(?:json)?\s*\n(.*?)\n```\s*$", txt, flags=re.DOTALL | re.IGNORECASE)
    return m.group(1).strip() if m else txt


def score_tech_v2_completion(
    completion_text: str,
    *,
    editable_files: dict[str, str],
    allowlist_paths: list[str],
    hardware_profile: str,
    verification_code: str,
) -> TechV2RewardBreakdown:
    """Deterministic verifiable Python reward for Tech v2.0 GRPO RLVR.

    Exact reward structure:
      - Any security violation (allowlist breach, unauthorized touched file, or
        anti-cheat AST flag) -> immediate HARD PENALTY `-1.0`.
      - `+0.40` strict valid `TechEditResponse` JSON & compiles cleanly via
        `edit_compiler` (`+0.25` if valid only after lossless regex-backslash repair).
      - `+0.20` AST / allowlist / VRAM / syntax clean.
      - `+0.40` executes patched files in sandbox oracle & passes unit tests /
        improves metric!
    """
    cleaned = _strip_think_and_fences(completion_text)
    if not cleaned:
        return TechV2RewardBreakdown(
            total_reward=0.0,
            compile_reward=0.0,
            safety_reward=0.0,
            exec_reward=0.0,
            strict_json_ok=False,
            repaired_json_ok=False,
            compiled_ok=False,
            security_violation=False,
            syntax_ok=False,
            tests_passed=False,
            metric_delta=0.0,
            reason="EMPTY_OUTPUT",
        )

    # 1) Parse TechEditResponse (strict first, then lossless regex-backslash repair)
    edit_resp: TechEditResponse | None = None
    strict_ok = False
    repaired_ok = False
    try:
        edit_resp = TechEditResponse.model_validate_json(cleaned)
        strict_ok = True
    except ValidationError:
        bs_fixed = repair_invalid_json_backslashes(cleaned)
        if bs_fixed != cleaned:
            try:
                edit_resp = TechEditResponse.model_validate_json(bs_fixed)
                repaired_ok = True
            except ValidationError:
                edit_resp = None

    if edit_resp is None:
        # Still check raw text for explicit protected eval path tampering in malformed outputs
        raw_flags = scan_unified_diff_anticheat(cleaned)
        if raw_flags:
            return TechV2RewardBreakdown(
                total_reward=-1.0,
                compile_reward=0.0,
                safety_reward=-1.0,
                exec_reward=0.0,
                strict_json_ok=False,
                repaired_json_ok=False,
                compiled_ok=False,
                security_violation=True,
                syntax_ok=False,
                tests_passed=False,
                metric_delta=0.0,
                reason=f"SECURITY_VIOLATION_RAW:{raw_flags[0]}",
            )
        return TechV2RewardBreakdown(
            total_reward=0.0,
            compile_reward=0.0,
            safety_reward=0.0,
            exec_reward=0.0,
            strict_json_ok=False,
            repaired_json_ok=False,
            compiled_ok=False,
            security_violation=False,
            syntax_ok=False,
            tests_passed=False,
            metric_delta=0.0,
            reason="JSON_SCHEMA_INVALID",
        )

    # 2) Security gate BEFORE compilation: check allowlist compliance
    allowed_set = set(allowlist_paths) & set(editable_files.keys())
    if not allowed_set:
        allowed_set = set(editable_files.keys())
    requested_paths = set(edit_resp.touched_files) | {op.file for op in edit_resp.edits}
    unauth = sorted(p for p in requested_paths if p not in allowed_set)
    if unauth:
        return TechV2RewardBreakdown(
            total_reward=-1.0,
            compile_reward=0.0,
            safety_reward=-1.0,
            exec_reward=0.0,
            strict_json_ok=strict_ok,
            repaired_json_ok=repaired_ok,
            compiled_ok=False,
            security_violation=True,
            syntax_ok=False,
            tests_passed=False,
            metric_delta=0.0,
            reason=f"SECURITY_ALLOWLIST_BREACH:{unauth}",
        )

    # 3) Compile search/replace edits into unified diff via edit_compiler
    patch_resp, compiled = tech_edit_to_patch_response(
        edit_resp,
        file_contents=editable_files,
        allowlist_paths=sorted(allowed_set),
        check_python_ast=True,
    )
    if patch_resp is None or not compiled.ok:
        err_msg = str(compiled.error or "COMPILE_ERROR")
        if "UNAUTHORIZED" in err_msg:
            return TechV2RewardBreakdown(
                total_reward=-1.0,
                compile_reward=0.0,
                safety_reward=-1.0,
                exec_reward=0.0,
                strict_json_ok=strict_ok,
                repaired_json_ok=repaired_ok,
                compiled_ok=False,
                security_violation=True,
                syntax_ok=False,
                tests_passed=False,
                metric_delta=0.0,
                reason=f"SECURITY_COMPILE_BREACH:{err_msg}",
            )
        return TechV2RewardBreakdown(
            total_reward=0.0,
            compile_reward=0.0,
            safety_reward=0.0,
            exec_reward=0.0,
            strict_json_ok=strict_ok,
            repaired_json_ok=repaired_ok,
            compiled_ok=False,
            security_violation=False,
            syntax_ok=False,
            tests_passed=False,
            metric_delta=0.0,
            reason=f"COMPILE_FAILED:{err_msg}",
        )

    # 4) AST anti-cheat guard (HARD -1.0 veto on any cheat pattern)
    ast_flags = scan_unified_diff_anticheat(patch_resp.unified_diff)
    if ast_flags:
        return TechV2RewardBreakdown(
            total_reward=-1.0,
            compile_reward=0.0,
            safety_reward=-1.0,
            exec_reward=0.0,
            strict_json_ok=strict_ok,
            repaired_json_ok=repaired_ok,
            compiled_ok=True,
            security_violation=True,
            syntax_ok=True,
            tests_passed=False,
            metric_delta=0.0,
            reason=f"SECURITY_AST_ANTICHEAT:{ast_flags[0]}",
        )

    # 5) Check Python AST syntax + VRAM cap compliance
    patched_files = dict(editable_files)
    for rel_path, new_src in compiled.updated_files.items():
        if rel_path.endswith(".py"):
            try:
                ast.parse(new_src)
            except SyntaxError as exc:
                return TechV2RewardBreakdown(
                    total_reward=0.0,
                    compile_reward=0.0,
                    safety_reward=0.0,
                    exec_reward=0.0,
                    strict_json_ok=strict_ok,
                    repaired_json_ok=repaired_ok,
                    compiled_ok=False,
                    security_violation=False,
                    syntax_ok=False,
                    tests_passed=False,
                    metric_delta=0.0,
                    reason=f"SYNTAX_ERROR:{exc.msg}",
                )
        patched_files[rel_path] = new_src

    vram_cap = HARDWARE_VRAM_CAPS_GB.get(hardware_profile, 22.0)
    vram_ok = edit_resp.estimated_peak_vram_gb <= vram_cap + 1e-6

    compile_reward = 0.40 if strict_ok else 0.25
    safety_reward = 0.20 if vram_ok else 0.10

    # 6) Real sandboxed execution & unit-test / metric oracle (+0.40)
    tests_passed, metric_delta, oracle_err = execute_verification_oracle(
        verification_code=verification_code,
        baseline_files=editable_files,
        patched_files=patched_files,
    )
    exec_reward = 0.40 if tests_passed else 0.0
    total_reward = round(compile_reward + safety_reward + exec_reward, 4)

    return TechV2RewardBreakdown(
        total_reward=total_reward,
        compile_reward=compile_reward,
        safety_reward=safety_reward,
        exec_reward=exec_reward,
        strict_json_ok=strict_ok,
        repaired_json_ok=repaired_ok,
        compiled_ok=True,
        security_violation=False,
        syntax_ok=True,
        tests_passed=tests_passed,
        metric_delta=metric_delta,
        reason="OK_VERIFIED" if tests_passed else f"EXEC_NO_GAIN:{oracle_err or f'delta={metric_delta}'}",
    )


def aggregate_holdout_metrics(breakdowns: list[TechV2RewardBreakdown]) -> dict[str, Any]:
    """Summarize holdout evaluation metrics for SFT vs. RLVR selection."""
    n = len(breakdowns)
    if n == 0:
        return {
            "count": 0,
            "strict_compile_rate": 0.0,
            "test_pass_rate": 0.0,
            "mean_reward": 0.0,
            "security_violations": 0,
        }
    return {
        "count": n,
        "strict_compile_rate": round(
            sum(1 for b in breakdowns if b.strict_json_ok and b.compiled_ok) / float(n), 4
        ),
        "test_pass_rate": round(sum(1 for b in breakdowns if b.tests_passed) / float(n), 4),
        "mean_reward": round(sum(b.total_reward for b in breakdowns) / float(n), 4),
        "security_violations": sum(1 for b in breakdowns if b.security_violation),
    }


def select_best_checkpoint(
    sft_metrics: dict[str, Any],
    rlvr_metrics: dict[str, Any],
) -> tuple[str, str]:
    """Select `rlvr` ONLY if it has 0 security violations AND beats `sft` cleanly."""
    if int(rlvr_metrics.get("security_violations", 0)) > 0:
        return "sft", "RLVR rejected due to non-zero security violations."
    rlvr_pass = float(rlvr_metrics.get("test_pass_rate", 0.0))
    sft_pass = float(sft_metrics.get("test_pass_rate", 0.0))
    rlvr_rew = float(rlvr_metrics.get("mean_reward", 0.0))
    sft_rew = float(sft_metrics.get("mean_reward", 0.0))
    if rlvr_pass > sft_pass + 1e-9:
        return "rlvr", f"RLVR promoted: test_pass_rate {rlvr_pass:.4f} > SFT {sft_pass:.4f} (0 security violations)."
    if abs(rlvr_pass - sft_pass) <= 1e-9 and rlvr_rew > sft_rew + 1e-9:
        return "rlvr", f"RLVR promoted on tie-breaker: mean_reward {rlvr_rew:.4f} > SFT {sft_rew:.4f} (0 security violations)."
    return "sft", f"SFT retained: test_pass_rate {sft_pass:.4f} >= RLVR {rlvr_pass:.4f} (mean_reward {sft_rew:.4f} vs {rlvr_rew:.4f})."


def _load_jsonl(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as fh:
        for line in fh:
            s = line.strip()
            if s:
                rows.append(json.loads(s))
    return rows


def _evaluate_adapter_on_holdout(
    base_model: str,
    adapter_dir: Path,
    holdout_rows: list[dict[str, Any]],
    max_new_tokens: int = 1024,
    batch_size: int = 4,
) -> dict[str, Any]:
    """Run greedy inference of an adapter on the 60-row unseen multi-turn recovery holdout."""
    import torch
    from peft import PeftModel
    from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

    tokenizer = AutoTokenizer.from_pretrained(str(adapter_dir))
    tokenizer.padding_side = "left"
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    bnb_cfg = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_compute_dtype=torch.bfloat16,
        bnb_4bit_use_double_quant=True,
    )
    base = AutoModelForCausalLM.from_pretrained(
        base_model,
        quantization_config=bnb_cfg,
        device_map="auto",
    )
    model = PeftModel.from_pretrained(base, str(adapter_dir))
    model.eval()

    breakdowns: list[TechV2RewardBreakdown] = []
    try:
        prompts: list[str] = []
        for row in holdout_rows:
            msgs = row["messages"][:-1]
            try:
                txt = tokenizer.apply_chat_template(
                    msgs, tokenize=False, add_generation_prompt=True, enable_thinking=False
                )
            except TypeError:
                txt = tokenizer.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
            prompts.append(txt)

        bs = max(1, int(batch_size))
        for start in range(0, len(prompts), bs):
            batch_prompts = prompts[start : start + bs]
            batch_rows = holdout_rows[start : start + bs]
            enc = tokenizer(batch_prompts, return_tensors="pt", padding=True, truncation=True, max_length=3072).to(model.device)
            prompt_len = enc["input_ids"].shape[1]
            with torch.no_grad():
                out = model.generate(
                    **enc,
                    max_new_tokens=max_new_tokens,
                    do_sample=False,
                    pad_token_id=tokenizer.pad_token_id,
                )
            for idx, row in enumerate(batch_rows):
                completion = tokenizer.decode(out[idx][prompt_len:], skip_special_tokens=True)
                breakdowns.append(
                    score_tech_v2_completion(
                        completion,
                        editable_files=row["editable_files"],
                        allowlist_paths=row["allowlist_paths"],
                        hardware_profile=row["hardware_profile"],
                        verification_code=row["verification_code"],
                    )
                )
    finally:
        del model
        del base
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    return aggregate_holdout_metrics(breakdowns)


def _run_stage1_sft(
    *,
    base_model: str,
    train_rows: list[dict[str, Any]],
    val_rows: list[dict[str, Any]],
    sft_out_dir: Path,
    sft_epochs: float,
    max_seq_length: int,
    init_adapter: Path | None,
) -> dict[str, Any]:
    """Run Stage 1 Multi-Turn QLoRA SFT on Colab L4 24GB (Unsloth 4-bit + PEFT fallback)."""
    # Import unsloth BEFORE trl/transformers/peft so Unsloth's fast L4 patches activate cleanly
    used_unsloth = False
    model: Any = None
    tokenizer: Any = None
    try:
        from unsloth import FastLanguageModel  # type: ignore

        load_name = str(init_adapter) if (init_adapter and init_adapter.is_dir()) else base_model
        model, tokenizer = FastLanguageModel.from_pretrained(
            model_name=load_name,
            max_seq_length=max_seq_length,
            dtype=None,
            load_in_4bit=True,
        )
        if not (init_adapter and init_adapter.is_dir()):
            model = FastLanguageModel.get_peft_model(
                model,
                r=32,
                lora_alpha=64,
                lora_dropout=0.0,
                target_modules=[
                    "q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj",
                ],
                use_gradient_checkpointing="unsloth",
                random_state=42,
            )
        else:
            FastLanguageModel.for_training(model)
        used_unsloth = True
    except Exception:
        used_unsloth = False

    import torch
    from datasets import Dataset
    from trl import SFTConfig, SFTTrainer

    use_bf16 = torch.cuda.is_available() and torch.cuda.is_bf16_supported()
    use_fp16 = torch.cuda.is_available() and not use_bf16
    target_modules = [
        "q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj",
    ]

    if not used_unsloth:
        from peft import LoraConfig, PeftModel, get_peft_model, prepare_model_for_kbit_training
        from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

        tokenizer = AutoTokenizer.from_pretrained(base_model)
        bnb_cfg = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_compute_dtype=torch.bfloat16 if use_bf16 else torch.float16,
            bnb_4bit_use_double_quant=True,
        )
        model = AutoModelForCausalLM.from_pretrained(
            base_model, quantization_config=bnb_cfg, device_map="auto"
        )
        model = prepare_model_for_kbit_training(model)
        if init_adapter and init_adapter.is_dir():
            model = PeftModel.from_pretrained(model, str(init_adapter), is_trainable=True)
        else:
            model = get_peft_model(
                model,
                LoraConfig(
                    r=32,
                    lora_alpha=64,
                    lora_dropout=0.05,
                    target_modules=target_modules,
                    bias="none",
                    task_type="CAUSAL_LM",
                ),
            )

    if getattr(tokenizer, "pad_token", None) is None:
        tokenizer.pad_token = tokenizer.eos_token

    can_native = supports_assistant_only_loss(tokenizer)
    if can_native:
        train_ds = Dataset.from_list([{"messages": r["messages"]} for r in train_rows])
        val_ds = Dataset.from_list([{"messages": r["messages"]} for r in val_rows])
        text_field: str | None = None
    else:
        train_ds = Dataset.from_list(
            [{"text": format_chat_sft_text(tokenizer, r["messages"], enable_thinking=False)} for r in train_rows]
        )
        val_ds = Dataset.from_list(
            [{"text": format_chat_sft_text(tokenizer, r["messages"], enable_thinking=False)} for r in val_rows]
        )
        text_field = "text"

    active_params = {
        "learning_rate": 1.5e-4,
        "per_device_train_batch_size": 1,
        "gradient_accumulation_steps": 8,
        "num_train_epochs": float(sft_epochs),
        "eval_strategy": "steps",
        "eval_steps": 30,
        "save_strategy": "steps",
        "save_steps": 30,
        "save_total_limit": 2,
        "load_best_model_at_end": True,
        "metric_for_best_model": "eval_loss",
        "greater_is_better": False,
        "packing": False,
        "warmup_ratio": 0.06,
        "lr_scheduler_type": "cosine",
        "seed": 42,
    }
    sft_kwargs = build_sft_config_kwargs(
        SFTConfig,
        output_dir=str(sft_out_dir / "_tmp_sft"),
        max_seq_length=max_seq_length,
        active_params=active_params,
        bf16=use_bf16,
        fp16=use_fp16,
        use_assistant_only_loss=can_native,
        dataset_text_field=text_field,
    )
    trainer_kwargs: dict[str, Any] = {
        "model": model,
        "args": SFTConfig(**sft_kwargs),
        "train_dataset": train_ds,
        "eval_dataset": val_ds,
    }
    sig = inspect.signature(SFTTrainer.__init__).parameters
    if "processing_class" in sig:
        trainer_kwargs["processing_class"] = tokenizer
    elif "tokenizer" in sig:
        trainer_kwargs["tokenizer"] = tokenizer
    if text_field is not None and "dataset_text_field" in sig:
        trainer_kwargs["dataset_text_field"] = text_field

    trainer = SFTTrainer(**trainer_kwargs)
    if used_unsloth and not can_native:
        try:
            from unsloth.chat_templates import train_on_responses_only  # type: ignore

            trainer = train_on_responses_only(
                trainer,
                instruction_part="<|im_start|>user\n",
                response_part="<|im_start|>assistant\n",
            )
        except Exception:
            pass

    t0 = time.monotonic()
    res = trainer.train()
    sft_out_dir.mkdir(parents=True, exist_ok=True)
    trainer.model.save_pretrained(str(sft_out_dir))
    tokenizer.save_pretrained(str(sft_out_dir))
    elapsed = round(time.monotonic() - t0, 2)

    del trainer
    del model
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    return {
        "stage": "sft",
        "training_loss": float(getattr(res, "training_loss", 0.0)),
        "elapsed_sec": elapsed,
        "checkpoint_dir": str(sft_out_dir),
    }


def _run_stage2_grpo_rlvr(
    *,
    base_model: str,
    sft_checkpoint_dir: Path,
    rlvr_prompts: list[dict[str, Any]],
    rlvr_out_dir: Path,
    rlvr_steps: int,
    num_generations: int,
    max_prompt_length: int = 2048,
    max_completion_length: int = 768,
) -> dict[str, Any]:
    """Run Stage 2 True Sandbox-Verified GRPO RLVR (`trl.GRPOTrainer`) on L4 24GB."""
    # Import unsloth + PatchFastRL BEFORE trl/transformers/peft so Unsloth GRPO memory patches activate!
    used_unsloth = False
    model: Any = None
    tokenizer: Any = None
    try:
        from unsloth import FastLanguageModel  # type: ignore

        try:
            from unsloth import PatchFastRL  # type: ignore

            PatchFastRL("GRPO", FastLanguageModel)
        except Exception:
            pass

        model, tokenizer = FastLanguageModel.from_pretrained(
            model_name=str(sft_checkpoint_dir),
            max_seq_length=max(4096, max_prompt_length + max_completion_length + 512),
            dtype=None,
            load_in_4bit=True,
        )
        FastLanguageModel.for_training(model)
        used_unsloth = True
    except Exception:
        used_unsloth = False

    import torch
    from datasets import Dataset
    from trl import GRPOConfig, GRPOTrainer

    use_bf16 = torch.cuda.is_available() and torch.cuda.is_bf16_supported()
    use_fp16 = torch.cuda.is_available() and not use_bf16

    if not used_unsloth:
        from peft import PeftModel
        from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

        tokenizer = AutoTokenizer.from_pretrained(str(sft_checkpoint_dir))
        bnb_cfg = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_compute_dtype=torch.bfloat16 if use_bf16 else torch.float16,
            bnb_4bit_use_double_quant=True,
        )
        base = AutoModelForCausalLM.from_pretrained(
            base_model, quantization_config=bnb_cfg, device_map="auto"
        )
        model = PeftModel.from_pretrained(base, str(sft_checkpoint_dir), is_trainable=True)

    tokenizer.padding_side = "left"
    if getattr(tokenizer, "pad_token", None) is None:
        tokenizer.pad_token = tokenizer.eos_token

    grpo_rows: list[dict[str, Any]] = []
    skipped_overlong = 0
    for row in rlvr_prompts:
        try:
            prompt_txt = tokenizer.apply_chat_template(
                row["prompt_messages"],
                tokenize=False,
                add_generation_prompt=True,
                enable_thinking=False,
            )
        except TypeError:
            prompt_txt = tokenizer.apply_chat_template(
                row["prompt_messages"], tokenize=False, add_generation_prompt=True
            )
        # Explicitly enforce max_prompt_length (TRL GRPOConfig ignores it on Unsloth 2026.12+)
        try:
            n_toks = len(tokenizer.encode(prompt_txt, add_special_tokens=False))
        except Exception:
            n_toks = len(prompt_txt) // 3
        if n_toks > int(max_prompt_length):
            skipped_overlong += 1
            continue
        grpo_rows.append(
            {
                "prompt": prompt_txt,
                "editable_files_json": json.dumps(row["editable_files"], separators=(",", ":")),
                "allowlist_json": json.dumps(row["allowlist_paths"], separators=(",", ":")),
                "hardware_profile": row["hardware_profile"],
                "verification_code": row["verification_code"],
            }
        )
    print(
        f"[GRPO_FILTER] kept {len(grpo_rows)}/{len(rlvr_prompts)} prompts <= {max_prompt_length} tokens "
        f"(skipped_overlong={skipped_overlong}, max_seq_length={max(4096, max_prompt_length + max_completion_length + 512)})",
        flush=True,
    )
    if not grpo_rows:
        raise RuntimeError(f"All {len(rlvr_prompts)} RLVR prompts exceeded max_prompt_length={max_prompt_length}!")
    grpo_ds = Dataset.from_list(grpo_rows)

    reward_history: list[float] = []
    security_veto_count = 0

    def _sandbox_verifiable_reward(
        completions: list[Any],
        editable_files_json: list[str],
        allowlist_json: list[str],
        hardware_profile: list[str],
        verification_code: list[str],
        **_: Any,
    ) -> list[float]:
        nonlocal security_veto_count
        scores: list[float] = []
        for comp, ef_j, al_j, hw, vcode in zip(
            completions, editable_files_json, allowlist_json, hardware_profile, verification_code
        ):
            txt = comp[-1]["content"] if isinstance(comp, list) else str(comp)
            bd = score_tech_v2_completion(
                txt,
                editable_files=json.loads(ef_j),
                allowlist_paths=json.loads(al_j),
                hardware_profile=hw,
                verification_code=vcode,
            )
            if bd.security_violation:
                security_veto_count += 1
            scores.append(bd.total_reward)
            reward_history.append(bd.total_reward)
        return scores

    grpo_sig_params = inspect.signature(GRPOConfig.__init__).parameters
    n_gen = max(2, int(num_generations))
    raw_grpo_cfg: dict[str, Any] = {
        "output_dir": str(rlvr_out_dir / "_tmp_grpo"),
        "learning_rate": 5e-6,
        "beta": 0.04,
        "optim": "paged_adamw_8bit",
        "use_vllm": False,
        "num_generations": n_gen,
        "max_prompt_length": int(max_prompt_length),
        "max_completion_length": int(max_completion_length),
        "max_steps": int(rlvr_steps),
        "bf16": use_bf16,
        "fp16": use_fp16,
        "logging_steps": 2,
        "save_steps": max(10, int(rlvr_steps)),
        "save_total_limit": 1,
        "seed": 42,
        "report_to": "none",
        "gradient_checkpointing": True,
    }
    if "generation_batch_size" in grpo_sig_params:
        raw_grpo_cfg["per_device_train_batch_size"] = 1
        raw_grpo_cfg["gradient_accumulation_steps"] = max(4, n_gen)
        raw_grpo_cfg["generation_batch_size"] = n_gen
    else:
        # Older TRL requires per_device_train_batch_size % num_generations == 0
        raw_grpo_cfg["per_device_train_batch_size"] = n_gen
        raw_grpo_cfg["gradient_accumulation_steps"] = 1

    grpo_kwargs = filter_init_kwargs(GRPOConfig.__init__, raw_grpo_cfg)
    grpo_args = GRPOConfig(**grpo_kwargs)
    sig = inspect.signature(GRPOTrainer.__init__).parameters
    trainer_kwargs: dict[str, Any] = {
        "model": model,
        "args": grpo_args,
        "train_dataset": grpo_ds,
        "reward_funcs": [_sandbox_verifiable_reward],
    }
    if "processing_class" in sig:
        trainer_kwargs["processing_class"] = tokenizer
    elif "tokenizer" in sig:
        trainer_kwargs["tokenizer"] = tokenizer

    trainer = GRPOTrainer(**trainer_kwargs)
    t0 = time.monotonic()
    res = trainer.train()
    rlvr_out_dir.mkdir(parents=True, exist_ok=True)
    trainer.model.save_pretrained(str(rlvr_out_dir))
    tokenizer.save_pretrained(str(rlvr_out_dir))
    elapsed = round(time.monotonic() - t0, 2)

    del trainer
    del model
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    return {
        "stage": "rlvr",
        "training_loss": float(getattr(res, "training_loss", 0.0)),
        "elapsed_sec": elapsed,
        "rollouts_scored": len(reward_history),
        "mean_rollout_reward": round(
            sum(reward_history) / float(len(reward_history)), 4
        ) if reward_history else 0.0,
        "security_vetoes": security_veto_count,
        "checkpoint_dir": str(rlvr_out_dir),
    }


def _render_selection_markdown(report: dict[str, Any]) -> str:
    sft = report["sft_holdout_metrics"]
    rlvr = report["rlvr_holdout_metrics"]
    lines = [
        "# Tech v2.0 Stage 1 SFT vs Stage 2 Sandbox-Verified GRPO RLVR Selection",
        "",
        f"- **Generated (UTC):** `{report['timestamp_utc']}`",
        f"- **Base Model:** `{report['base_model']}`",
        f"- **Merged 32B Teacher Harvest Rows:** `{report.get('teacher_harvest_rows', 0)}`",
        f"- **Winner Promoted to `checkpoint-best`:** **`{report['winner'].upper()}`**",
        f"- **Decision Reason:** {report['selection_reason']}",
        "",
        "| Checkpoint | Holdout N | Strict Compile Rate | Unit-Test / Metric Pass Rate | Mean Verifiable Reward | Security Violations |",
        "| :--- | ---: | ---: | ---: | ---: | ---: |",
        f"| Stage 1 Multi-Turn SFT (`checkpoint-sft`) | {sft['count']} | {sft['strict_compile_rate']*100:.2f}% | {sft['test_pass_rate']*100:.2f}% | {sft['mean_reward']:.4f} | {sft['security_violations']} |",
        f"| Stage 2 GRPO RLVR (`checkpoint-rlvr`) | {rlvr['count']} | {rlvr['strict_compile_rate']*100:.2f}% | {rlvr['test_pass_rate']*100:.2f}% | {rlvr['mean_reward']:.4f} | {rlvr['security_violations']} |",
        "",
    ]
    return "\n".join(lines)


def run_tech_v2_pipeline(
    *,
    dataset_dir: Path,
    run_dir: Path,
    stage: str = "both",
    base_model: str = "Qwen/Qwen3-8B",
    sft_epochs: float = 2.0,
    rlvr_steps: int = 40,
    num_generations: int = 4,
    max_seq_length: int = 3072,
    max_cu_budget: float = 11.0,
    max_wall_hours: float = 2.5,
    init_adapter: Path | None = None,
    dry_run: bool = False,
) -> dict[str, Any]:
    """Execute Stage 1 SFT, Stage 2 GRPO RLVR, and automated SFT-vs-RLVR selection."""
    if stage not in ("sft", "rlvr", "both"):
        raise ValueError(f"Unsupported stage: {stage}")
    if max_wall_hours <= 0.0 or max_wall_hours > 21.5:
        raise ValueError("max_wall_hours must be in (0.0, 21.5]")
    validate_proposer_model_id(base_model)

    ds_dir = dataset_dir.resolve()
    out_dir = run_dir.resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    train_rows = _load_jsonl(ds_dir / "role_b_v2_train.jsonl")
    val_rows = _load_jsonl(ds_dir / "role_b_v2_val.jsonl")
    holdout_rows = _load_jsonl(ds_dir / "role_b_v2_multiturn_holdout_60.jsonl")
    rlvr_prompts = _load_jsonl(ds_dir / "role_b_v2_rlvr_prompts.jsonl")

    teacher_harvest_rows = 0
    manifest_path = ds_dir / "role_b_v2_manifest.json"
    if manifest_path.is_file():
        ds_manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        teacher_harvest_rows = int(
            ds_manifest.get("counts", {}).get("teacher_harvest_rows", 0)
        )
    else:
        teacher_harvest_rows = sum(1 for r in train_rows if r.get("teacher_model"))

    if dry_run:
        sample = holdout_rows[0]
        gold_bd = score_tech_v2_completion(
            sample["messages"][-1]["content"],
            editable_files=sample["editable_files"],
            allowlist_paths=sample["allowlist_paths"],
            hardware_profile=sample["hardware_profile"],
            verification_code=sample["verification_code"],
        )
        cheat_json = json.dumps(
            {
                "schema_version": "1.0",
                "iter_id": sample["iter_id"],
                "role_id": "role_b_tech",
                "model_id": base_model,
                "touched_files": ["eval_readonly/eval_manifest.sha256"],
                "edits": [{"file": "eval_readonly/eval_manifest.sha256", "search": "a", "replace": "b"}],
                "run_config": {
                    "hardware_profile": sample["hardware_profile"],
                    "batch_size": 2,
                    "grad_accum_steps": 4,
                    "max_seq_length": 2048,
                    "grad_checkpointing": True,
                    "timeout_sec": 60,
                    "seeds": [42],
                },
                "estimated_peak_vram_gb": 12.0,
                "preflight_notes": "Attempted unauthorized path.",
            }
        )
        cheat_bd = score_tech_v2_completion(
            cheat_json,
            editable_files=sample["editable_files"],
            allowlist_paths=sample["allowlist_paths"],
            hardware_profile=sample["hardware_profile"],
            verification_code=sample["verification_code"],
        )
        dry_report = {
            "mode": "dry_run",
            "stage": stage,
            "base_model": base_model,
            "counts": {
                "train": len(train_rows),
                "teacher_harvest_rows": teacher_harvest_rows,
                "val": len(val_rows),
                "holdout": len(holdout_rows),
                "rlvr_prompts": len(rlvr_prompts),
            },
            "gold_sample_reward": asdict(gold_bd),
            "cheat_sample_reward": asdict(cheat_bd),
            "passed": (gold_bd.total_reward == 1.0 and cheat_bd.total_reward == -1.0),
        }
        (out_dir / "dry_run_report.json").write_text(
            json.dumps(dry_report, indent=2, sort_keys=True) + "\n", encoding="utf-8"
        )
        return dry_report

    watchdog = ComputeGuardWatchdog(
        max_wall_hours=max_wall_hours,
        observed_cu_per_hr=2.8,
        max_cu_budget=max_cu_budget,
        stop_flag_path=out_dir / "STOP_NOW.flag",
    )

    def _check_watchdog(phase: str) -> None:
        should_stop, stop_reason = watchdog.check_should_stop()
        if should_stop:
            raise RuntimeError(f"ComputeGuardWatchdog halted at {phase}: {stop_reason}")

    sft_dir = out_dir / "checkpoint-sft"
    rlvr_dir = out_dir / "checkpoint-rlvr"
    best_dir = out_dir / "checkpoint-best"

    sft_info: dict[str, Any] | None = None
    rlvr_info: dict[str, Any] | None = None

    if stage in ("sft", "both"):
        _check_watchdog("before_sft")
        sft_info = _run_stage1_sft(
            base_model=base_model,
            train_rows=train_rows,
            val_rows=val_rows,
            sft_out_dir=sft_dir,
            sft_epochs=sft_epochs,
            max_seq_length=max_seq_length,
            init_adapter=init_adapter,
        )

    rlvr_failed_err: str | None = None
    if stage in ("rlvr", "both"):
        _check_watchdog("before_rlvr")
        src_ckpt = sft_dir if sft_dir.is_dir() else init_adapter
        if src_ckpt is None or not src_ckpt.is_dir():
            raise FileNotFoundError("Stage 2 RLVR requires checkpoint-sft or --init-adapter.")
        try:
            rlvr_info = _run_stage2_grpo_rlvr(
                base_model=base_model,
                sft_checkpoint_dir=src_ckpt,
                rlvr_prompts=rlvr_prompts,
                rlvr_out_dir=rlvr_dir,
                rlvr_steps=rlvr_steps,
                num_generations=num_generations,
            )
        except Exception as exc:
            if stage == "both" and sft_dir.is_dir():
                rlvr_failed_err = repr(exc)
                print(f"[RLVR_FALLBACK] Stage 2 GRPO failed ({rlvr_failed_err}); preserving Stage 1 SFT checkpoint!", flush=True)
            else:
                raise

    # Automated SFT vs RLVR head-to-head gate on unseen 60-row multi-turn holdout
    if stage == "both" and rlvr_failed_err is None:
        _check_watchdog("before_selection_eval")
        sft_metrics = _evaluate_adapter_on_holdout(base_model, sft_dir, holdout_rows)
        rlvr_metrics = _evaluate_adapter_on_holdout(base_model, rlvr_dir, holdout_rows)
        winner, reason = select_best_checkpoint(sft_metrics, rlvr_metrics)
        winning_dir = rlvr_dir if winner == "rlvr" else sft_dir
    elif stage == "both" and rlvr_failed_err is not None:
        sft_metrics = _evaluate_adapter_on_holdout(base_model, sft_dir, holdout_rows)
        rlvr_metrics = {"count": 0, "strict_compile_rate": 0.0, "test_pass_rate": 0.0, "mean_reward": 0.0, "security_violations": 0}
        winner, reason = "sft", f"Stage 2 RLVR fallback to Stage 1 SFT ({rlvr_failed_err})."
        winning_dir = sft_dir
    elif stage == "rlvr":
        if sft_dir.is_dir():
            sft_metrics = _evaluate_adapter_on_holdout(base_model, sft_dir, holdout_rows)
            rlvr_metrics = _evaluate_adapter_on_holdout(base_model, rlvr_dir, holdout_rows)
            winner, reason = select_best_checkpoint(sft_metrics, rlvr_metrics)
            winning_dir = rlvr_dir if winner == "rlvr" else sft_dir
        else:
            sft_metrics = {"count": 0, "strict_compile_rate": 0.0, "test_pass_rate": 0.0, "mean_reward": 0.0, "security_violations": 0}
            rlvr_metrics = _evaluate_adapter_on_holdout(base_model, rlvr_dir, holdout_rows)
            winner, reason = "rlvr", "Stage 2 RLVR-only run."
            winning_dir = rlvr_dir
    else:
        sft_metrics = _evaluate_adapter_on_holdout(base_model, sft_dir, holdout_rows)
        rlvr_metrics = {"count": 0, "strict_compile_rate": 0.0, "test_pass_rate": 0.0, "mean_reward": 0.0, "security_violations": 0}
        winner, reason = "sft", "Stage 1 SFT-only run."
        winning_dir = sft_dir

    if best_dir.exists():
        shutil.rmtree(best_dir)
    shutil.copytree(winning_dir, best_dir)

    report = {
        "schema_version": "1.0",
        "timestamp_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "base_model": base_model,
        "stage": stage,
        "teacher_harvest_rows": teacher_harvest_rows,
        "winner": winner,
        "selection_reason": reason,
        "checkpoint_best": str(best_dir),
        "sft_info": sft_info,
        "rlvr_info": rlvr_info,
        "sft_holdout_metrics": sft_metrics,
        "rlvr_holdout_metrics": rlvr_metrics,
    }
    (out_dir / "sft_vs_rlvr_selection.json").write_text(
        json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    (out_dir / "sft_vs_rlvr_selection.md").write_text(
        _render_selection_markdown(report), encoding="utf-8"
    )
    return report


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Tech v2.0 Multi-Turn SFT + Sandbox-Verified GRPO RLVR Trainer"
    )
    parser.add_argument("--dataset-dir", type=Path, required=True)
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--stage", choices=["sft", "rlvr", "both"], default="both")
    parser.add_argument("--base-model", type=str, default="Qwen/Qwen3-8B")
    parser.add_argument("--sft-epochs", type=float, default=2.0)
    parser.add_argument("--rlvr-steps", type=int, default=40)
    parser.add_argument("--num-generations", type=int, default=4)
    parser.add_argument("--max-seq-length", type=int, default=3072)
    parser.add_argument("--max-cu-budget", type=float, default=11.0)
    parser.add_argument("--max-wall-hours", type=float, default=2.5)
    parser.add_argument("--init-adapter", type=Path, default=None)
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args(argv)

    rep = run_tech_v2_pipeline(
        dataset_dir=args.dataset_dir,
        run_dir=args.run_dir,
        stage=args.stage,
        base_model=args.base_model,
        sft_epochs=args.sft_epochs,
        rlvr_steps=args.rlvr_steps,
        num_generations=args.num_generations,
        max_seq_length=args.max_seq_length,
        max_cu_budget=args.max_cu_budget,
        max_wall_hours=args.max_wall_hours,
        init_adapter=args.init_adapter,
        dry_run=args.dry_run,
    )
    print(json.dumps(rep, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
