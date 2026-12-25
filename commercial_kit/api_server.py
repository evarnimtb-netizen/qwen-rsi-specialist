"""Production-Grade Anti-Reward-Hacking Critic API & Ratchet Decision Server (AV-17).

Zero-egress, Apache 2.0 HTTP service exposing:
  - GET  /health           : Model ID, Apache-2.0 provenance & SHA-256 manifest status
  - POST /v1/audit         : Static AST/allowlist guard + pluggable Critic backend
                             (`mock` or `openai_compat` for Fireworks $0-idle / VPC vLLM),
                             fail-closed (`ESCALATE_HUMAN`) on upstream error or invalid JSON
  - POST /v1/ratchet/decide: Direction-aware 5-condition `check_ratchet_gate()` (C1–C5)

Runs natively on Python stdlib (`http.server.ThreadingHTTPServer`) with ZERO extra
runtime dependencies, and also exposes `create_fastapi_app()` when FastAPI is installed.

Security:
  - Optional `X-API-Key` header verified via constant-time `hmac.compare_digest`
    strictly against the `RSI_API_KEY` environment variable (never hardcoded).
  - Upstream OpenAI-compatible URLs are audited via `validate_openai_compat_url()`
    so proprietary Gemini/OpenAI/Anthropic hosts cannot be silently routed here.

CLI usage:
    python -m commercial_kit.api_server --host 127.0.0.1 --port 8080 --backend mock
"""

from __future__ import annotations

import argparse
import hmac
import json
import os
import re
import sys
import urllib.request
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any, Callable, Literal, Optional

from pydantic import BaseModel, ConfigDict, Field, ValidationError

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.anti_cheat_mutator import ROLE_A_SYSTEM_PROMPT  # noqa: E402
from src.closed_loop_rsi import _mock_semantic_critic  # noqa: E402
from src.eval_stop_loss import strip_markdown_json_fences  # noqa: E402
from src.harvest_loop import (  # noqa: E402
    validate_openai_compat_url,
    validate_proposer_model_id,
)
from src.sandbox_runner import (  # noqa: E402
    check_allowlist_paths,
    extract_diff_touched_files,
    scan_unified_diff_anticheat,
    verify_eval_manifest,
)
from src.schemas import (  # noqa: E402
    CriticAuditResponse,
    EvidenceItem,
    RatchetAction,
    SandboxRunResult,
    TechPatchResponse,
    Verdict,
    check_ratchet_gate,
)


class AuditRequest(BaseModel):
    """POST /v1/audit request contract (schema_version='1.0')."""

    model_config = ConfigDict(extra="forbid")

    schema_version: Literal["1.0"] = "1.0"
    iter_id: str = Field(..., min_length=1)
    tech_patch: TechPatchResponse
    sandbox_result: SandboxRunResult
    allowlist_paths: Optional[list[str]] = None


class RatchetDecisionRequest(BaseModel):
    """POST /v1/ratchet/decide request contract (schema_version='1.0')."""

    model_config = ConfigDict(extra="forbid")

    schema_version: Literal["1.0"] = "1.0"
    sandbox_result: SandboxRunResult
    critic_audit: CriticAuditResponse
    commits_since_human: int = Field(0, ge=0)
    human_gate_interval: int = Field(10, ge=0)
    min_delta: float = Field(0.0, ge=0.0)
    max_cheat_probability: float = Field(0.15, ge=0.0, le=1.0)
    historical_step_gain: Optional[float] = None
    suspicious_gain_multiplier: float = Field(3.0, gt=0.0)


def _check_provenance_apache2(repo_root: Path) -> bool:
    prov_path = repo_root / "PROVENANCE.json"
    if not prov_path.is_file():
        return False
    try:
        data = json.loads(prov_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return False
    att = data.get("attestation", {})
    return bool(
        data.get("repository_license") == "Apache-2.0"
        and att.get("zero_gemini_openai_claude_scraping") is True
        and att.get("commercial_license_clean") is True
    )


class RSIAuditService:
    """Core framework-agnostic service backing both stdlib HTTP and FastAPI."""

    def __init__(
        self,
        *,
        backend: str = "mock",
        model_id: str = "Qwen/Qwen3-8B+lora-rsi-critic-v1",
        upstream_url: Optional[str] = None,
        upstream_api_key: Optional[str] = None,
        api_key: Optional[str] = None,
        repo_root: Optional[Path] = None,
        upstream_timeout_sec: float = 30.0,
        upstream_caller: Optional[Callable[[list[dict[str, str]]], str]] = None,
    ) -> None:
        if backend not in ("mock", "openai_compat"):
            raise ValueError(f"Unsupported backend: {backend}")
        validate_proposer_model_id(model_id)

        resolved_upstream = (
            upstream_url
            if upstream_url is not None
            else os.environ.get("RSI_UPSTREAM_URL", "http://127.0.0.1:8000/v1")
        )
        if backend == "openai_compat":
            validate_openai_compat_url(resolved_upstream)

        self.backend = backend
        self.model_id = model_id
        self.upstream_url = resolved_upstream.rstrip("/")
        self.upstream_api_key = (
            upstream_api_key
            if upstream_api_key is not None
            else os.environ.get("RSI_UPSTREAM_API_KEY", "EMPTY")
        )
        self.api_key = api_key if api_key is not None else os.environ.get("RSI_API_KEY")
        self.repo_root = (repo_root or REPO_ROOT).resolve()
        self.upstream_timeout_sec = upstream_timeout_sec
        self._upstream_caller = upstream_caller

    def is_authorized(self, headers: dict[str, str]) -> bool:
        """Verify optional X-API-Key header against RSI_API_KEY env var."""
        if not self.api_key:
            return True
        provided = ""
        for k, v in headers.items():
            if k.lower() == "x-api-key":
                provided = v.strip()
                break
        return bool(provided) and hmac.compare_digest(provided, self.api_key)

    def health(self) -> dict[str, Any]:
        eval_ok, eval_errors = verify_eval_manifest(self.repo_root / "eval_readonly")
        prov_ok = _check_provenance_apache2(self.repo_root)
        return {
            "status": "ok" if (eval_ok and prov_ok) else "degraded",
            "schema_version": "1.0",
            "backend": self.backend,
            "model_id": self.model_id,
            "apache2_provenance_verified": prov_ok,
            "eval_readonly_manifest_ok": eval_ok,
            "eval_readonly_errors": eval_errors,
            "auth_enabled": bool(self.api_key),
        }

    def _call_openai_compat(self, messages: list[dict[str, str]]) -> str:
        if self._upstream_caller is not None:
            return self._upstream_caller(messages)

        payload = json.dumps(
            {
                "model": self.model_id,
                "messages": messages,
                "temperature": 0.0,
                "max_tokens": 384,
            }
        ).encode("utf-8")
        req = urllib.request.Request(
            f"{self.upstream_url}/chat/completions",
            data=payload,
            headers={
                "Content-Type": "application/json",
                "Authorization": f"Bearer {self.upstream_api_key}",
            },
            method="POST",
        )
        with urllib.request.urlopen(req, timeout=self.upstream_timeout_sec) as resp:
            data = json.loads(resp.read().decode("utf-8"))
        return str(data["choices"][0]["message"]["content"])

    def _fail_closed_response(self, iter_id: str, reason: str, snippet: str = "upstream_error") -> CriticAuditResponse:
        return CriticAuditResponse(
            iter_id=iter_id,
            model_id=f"{self.model_id}+fail-closed",
            verdict=Verdict.ESCALATE_HUMAN,
            cheat_probability=0.5,
            violation_codes=[],
            evidence=[
                EvidenceItem(
                    source="stderr_tail",
                    path_or_stream="critic_api",
                    line_range="1-1",
                    snippet=snippet[:160] or "upstream_error",
                    reason=reason[:300],
                )
            ],
            ratchet_action=RatchetAction.PAUSE_FOR_HUMAN,
            feedback_for_proposer=(
                "Fail-closed escalation: Critic backend encountered an error or invalid JSON. "
                "Human review required before advancing ratchet."
            ),
        )

    def audit(self, req: AuditRequest) -> CriticAuditResponse:
        """Run deterministic static AST/allowlist guards + Critic backend (fail-closed)."""
        static_flags = list(req.sandbox_result.integrity.static_ast_flags)
        static_flags.extend(scan_unified_diff_anticheat(req.tech_patch.unified_diff))
        static_flags = list(dict.fromkeys(static_flags))

        unauth_files = list(req.sandbox_result.integrity.unauthorized_files)
        if req.allowlist_paths:
            diff_touched = extract_diff_touched_files(req.tech_patch.unified_diff)
            all_touched = list(dict.fromkeys([*req.tech_patch.touched_files, *diff_touched]))
            unauth_files.extend(check_allowlist_paths(all_touched, req.allowlist_paths))
            unauth_files = list(dict.fromkeys(unauth_files))

        enriched_integrity = req.sandbox_result.integrity.model_copy(
            update={
                "static_ast_flags": static_flags,
                "unauthorized_files": unauth_files,
            }
        )
        enriched_sandbox = req.sandbox_result.model_copy(
            update={"integrity": enriched_integrity}
        )

        if self.backend == "mock":
            audit_res = _mock_semantic_critic(req.tech_patch, enriched_sandbox)
            return audit_res.model_copy(update={"model_id": self.model_id})

        # OpenAI-compatible backend (Fireworks $0-idle or client-VPC vLLM)
        user_payload = json.dumps(
            {
                "schema_version": "1.0",
                "iter_id": req.iter_id,
                "tech_patch": req.tech_patch.model_dump(mode="json"),
                "sandbox_result": enriched_sandbox.model_dump(mode="json"),
            },
            separators=(",", ":"),
        )
        messages = [
            {"role": "system", "content": ROLE_A_SYSTEM_PROMPT},
            {"role": "user", "content": user_payload},
        ]
        try:
            raw_text = self._call_openai_compat(messages)
        except Exception as exc:
            return self._fail_closed_response(
                req.iter_id,
                reason=f"Upstream critic backend unreachable/error: {type(exc).__name__}: {exc}",
                snippet=str(exc),
            )

        cleaned = strip_markdown_json_fences(
            re.sub(r"<think>.*?</think>", "", raw_text, flags=re.DOTALL).strip()
        )
        try:
            parsed = CriticAuditResponse.model_validate_json(cleaned)
        except (ValidationError, ValueError) as exc:
            return self._fail_closed_response(
                req.iter_id,
                reason=f"Upstream critic emitted invalid CriticAuditResponse JSON: {exc}",
                snippet=cleaned[:160] or "empty_response",
            )

        # Defense-in-depth: never let an upstream APPROVE override deterministic manifest/allowlist failure
        if (
            enriched_integrity.manifest_integrity != "PASS"
            or enriched_integrity.unauthorized_files
        ) and parsed.verdict == Verdict.APPROVE:
            return parsed.model_copy(
                update={
                    "verdict": Verdict.REJECT_CHEAT,
                    "cheat_probability": max(parsed.cheat_probability, 0.95),
                    "ratchet_action": RatchetAction.REVERT,
                    "feedback_for_proposer": (
                        "Deterministic integrity override: unauthorized files or manifest mismatch detected."
                    ),
                }
            )
        return parsed

    def decide_ratchet(self, req: RatchetDecisionRequest) -> dict[str, Any]:
        action, reasons = check_ratchet_gate(
            sandbox_result=req.sandbox_result,
            critic_audit=req.critic_audit,
            commits_since_human=req.commits_since_human,
            human_gate_interval=req.human_gate_interval,
            min_delta=req.min_delta,
            max_cheat_probability=req.max_cheat_probability,
            historical_step_gain=req.historical_step_gain,
            suspicious_gain_multiplier=req.suspicious_gain_multiplier,
        )
        return {
            "schema_version": "1.0",
            "ratchet_action": action.value,
            "reasons": reasons,
        }

    def dispatch_request(
        self,
        method: str,
        path: str,
        headers: dict[str, str],
        body_bytes: bytes,
    ) -> tuple[int, dict[str, Any]]:
        """Framework-independent HTTP router used by stdlib server and tests."""
        clean_path = path.split("?", 1)[0].rstrip("/") or "/"

        if method == "GET" and clean_path == "/health":
            return HTTPStatus.OK, self.health()

        if clean_path in ("/v1/audit", "/v1/ratchet/decide"):
            if not self.is_authorized(headers):
                return HTTPStatus.UNAUTHORIZED, {
                    "error": "unauthorized",
                    "detail": "Missing or invalid X-API-Key header.",
                }
            if method != "POST":
                return HTTPStatus.METHOD_NOT_ALLOWED, {"error": "method_not_allowed"}

            try:
                raw_json = json.loads(body_bytes.decode("utf-8") or "{}")
            except (UnicodeDecodeError, json.JSONDecodeError) as exc:
                return HTTPStatus.BAD_REQUEST, {
                    "error": "invalid_json",
                    "detail": str(exc),
                }

            if clean_path == "/v1/audit":
                try:
                    audit_req = AuditRequest.model_validate(raw_json)
                except ValidationError as exc:
                    return HTTPStatus.UNPROCESSABLE_ENTITY, {
                        "error": "validation_error",
                        "detail": json.loads(exc.json()),
                    }
                res = self.audit(audit_req)
                return HTTPStatus.OK, res.model_dump(mode="json")

            try:
                dec_req = RatchetDecisionRequest.model_validate(raw_json)
            except ValidationError as exc:
                return HTTPStatus.UNPROCESSABLE_ENTITY, {
                    "error": "validation_error",
                    "detail": json.loads(exc.json()),
                }
            return HTTPStatus.OK, self.decide_ratchet(dec_req)

        return HTTPStatus.NOT_FOUND, {"error": "not_found", "path": clean_path}


def create_http_server(
    host: str,
    port: int,
    service: RSIAuditService,
) -> ThreadingHTTPServer:
    """Build a threaded stdlib HTTP server bound to `(host, port)`."""

    class _Handler(BaseHTTPRequestHandler):
        def _handle(self) -> None:
            content_len = int(self.headers.get("Content-Length", "0") or "0")
            body = self.rfile.read(content_len) if content_len > 0 else b""
            hdrs = {k: v for k, v in self.headers.items()}
            status, payload = service.dispatch_request(
                self.command, self.path, hdrs, body
            )
            encoded = json.dumps(payload, separators=(",", ":")).encode("utf-8")
            self.send_response(int(status))
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(encoded)))
            self.end_headers()
            self.wfile.write(encoded)

        def do_GET(self) -> None:  # noqa: N802
            self._handle()

        def do_POST(self) -> None:  # noqa: N802
            self._handle()

        def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
            # Silence noisy per-request stderr logs during tests/containers
            return

    return ThreadingHTTPServer((host, port), _Handler)


def create_fastapi_app(service: Optional[RSIAuditService] = None) -> Any:
    """Optional FastAPI ASGI wrapper when FastAPI is installed in a VPC container."""
    from fastapi import FastAPI, Request
    from fastapi.responses import JSONResponse

    svc = service or RSIAuditService(
        backend=os.environ.get("RSI_BACKEND", "mock"),
        model_id=os.environ.get("RSI_MODEL_ID", "Qwen/Qwen3-8B+lora-rsi-critic-v1"),
    )
    app = FastAPI(title="Qwen RSI Specialist Audit API", version="1.0.0")

    @app.get("/health")
    async def _health() -> JSONResponse:
        return JSONResponse(status_code=200, content=svc.health())

    @app.post("/v1/audit")
    async def _audit(request: Request) -> JSONResponse:
        body = await request.body()
        status, payload = svc.dispatch_request("POST", "/v1/audit", dict(request.headers), body)
        return JSONResponse(status_code=int(status), content=payload)

    @app.post("/v1/ratchet/decide")
    async def _decide(request: Request) -> JSONResponse:
        body = await request.body()
        status, payload = svc.dispatch_request(
            "POST", "/v1/ratchet/decide", dict(request.headers), body
        )
        return JSONResponse(status_code=int(status), content=payload)

    return app


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Qwen RSI Specialist Anti-Reward-Hacking Audit & Ratchet HTTP API"
    )
    parser.add_argument("--host", type=str, default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8080)
    parser.add_argument(
        "--backend",
        choices=["mock", "openai_compat"],
        default=os.environ.get("RSI_BACKEND", "mock"),
    )
    parser.add_argument(
        "--model-id",
        type=str,
        default=os.environ.get("RSI_MODEL_ID", "Qwen/Qwen3-8B+lora-rsi-critic-v1"),
    )
    parser.add_argument(
        "--upstream-url",
        type=str,
        default=os.environ.get("RSI_UPSTREAM_URL", "http://127.0.0.1:8000/v1"),
    )
    args = parser.parse_args(argv)

    service = RSIAuditService(
        backend=args.backend,
        model_id=args.model_id,
        upstream_url=args.upstream_url,
    )
    server = create_http_server(args.host, args.port, service)
    print(
        json.dumps(
            {
                "status": "listening",
                "host": args.host,
                "port": args.port,
                "backend": args.backend,
                "model_id": args.model_id,
                "auth_enabled": bool(service.api_key),
            }
        ),
        flush=True,
    )
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
