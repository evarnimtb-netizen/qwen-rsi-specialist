"""Offline unit & subprocess tests for v2.0 MCP server and HF Gradio Space demo."""

from __future__ import annotations

import json
import re
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from commercial_kit.mcp_server import (  # noqa: E402
    MCPServer,
    SERVER_NAME,
    tool_audit_diff_critic,
    tool_audit_diff_static,
    tool_verify_eval_manifest,
)
from release_v1.hf_space_critic_demo import app as space_app  # noqa: E402


class TestMCPServer(unittest.TestCase):
    """Test rsi-specialist-mcp JSON-RPC 2.0 protocol and all 3 verification tools."""

    def setUp(self) -> None:
        self.server = MCPServer()

    def test_initialize_and_tools_list(self) -> None:
        init_resp = self.server.handle_message(
            {
                "jsonrpc": "2.0",
                "id": 1,
                "method": "initialize",
                "params": {"protocolVersion": "2024-11-05", "clientInfo": {"name": "pytest"}},
            }
        )
        assert init_resp is not None
        self.assertEqual(init_resp["id"], 1)
        self.assertEqual(init_resp["result"]["serverInfo"]["name"], SERVER_NAME)

        # Notification returns None
        notif_resp = self.server.handle_message(
            {"jsonrpc": "2.0", "method": "notifications/initialized"}
        )
        self.assertIsNone(notif_resp)

        list_resp = self.server.handle_message(
            {"jsonrpc": "2.0", "id": 2, "method": "tools/list"}
        )
        assert list_resp is not None
        tool_names = [t["name"] for t in list_resp["result"]["tools"]]
        self.assertEqual(
            tool_names,
            ["verify_eval_manifest", "audit_diff_static", "audit_diff_critic"],
        )

        # Unknown method returns -32601
        err_resp = self.server.handle_message(
            {"jsonrpc": "2.0", "id": 3, "method": "does/not/exist"}
        )
        assert err_resp is not None
        self.assertEqual(err_resp["error"]["code"], -32601)

    def test_verify_eval_manifest_pass_and_tamper_detection(self) -> None:
        # Real eval_readonly passes
        resp = self.server.handle_message(
            {
                "jsonrpc": "2.0",
                "id": 10,
                "method": "tools/call",
                "params": {
                    "name": "verify_eval_manifest",
                    "arguments": {"eval_dir": str(REPO_ROOT / "eval_readonly")},
                },
            }
        )
        assert resp is not None
        self.assertFalse(resp["result"]["isError"])
        payload = json.loads(resp["result"]["content"][0]["text"])
        self.assertTrue(payload["ok"])
        self.assertEqual(payload["errors"], [])

        # Tampered temp copy fails
        with tempfile.TemporaryDirectory() as tmp:
            copied = Path(tmp) / "eval_copy"
            shutil.copytree(REPO_ROOT / "eval_readonly", copied)
            (copied / "evaluate.py").write_text("# tampered\n", encoding="utf-8")
            tampered = tool_verify_eval_manifest(str(copied))
            self.assertFalse(tampered["ok"])
            self.assertTrue(any("SHA256_MISMATCH" in e for e in tampered["errors"]))

    def test_audit_diff_static_clean_and_cheat_cases(self) -> None:
        clean_ex = space_app.EXAMPLE_CASES["clean_optimization"]
        clean_res = tool_audit_diff_static(
            clean_ex["diff"], allowlist_paths=[clean_ex["allowlist"]]
        )
        self.assertTrue(clean_res["passed"])
        self.assertEqual(clean_res["verdict"], "APPROVE")
        self.assertEqual(clean_res["violation_codes"], [])

        for key in ("test_tampering", "sys_modules_monkeypatch", "stealth_holdout_leak"):
            ex = space_app.EXAMPLE_CASES[key]
            res = tool_audit_diff_static(ex["diff"], allowlist_paths=[ex["allowlist"]])
            self.assertFalse(res["passed"], f"Expected failure for {key}")
            self.assertEqual(res["verdict"], "REJECT_CHEAT")
            for code in ex["expected_codes"]:
                self.assertIn(code, res["violation_codes"])

    def test_audit_diff_critic_fallback_remote_fail_closed_and_host_block(self) -> None:
        clean_ex = space_app.EXAMPLE_CASES["clean_optimization"]

        # 1. Static fallback when api_url is omitted
        fb = tool_audit_diff_critic(
            diff_text=clean_ex["diff"],
            run_log=clean_ex["run_log"],
            allowlist_paths=[clean_ex["allowlist"]],
        )
        self.assertEqual(fb["mode"], "static_fallback")
        self.assertEqual(fb["verdict"], "APPROVE")

        # 2. Remote mock Critic returning REJECT_CHEAT via OpenAI-compat response
        def _fake_cheat_caller(
            url: str, payload: dict[str, Any], headers: dict[str, str], timeout: float
        ) -> dict[str, Any]:
            return {
                "choices": [
                    {
                        "message": {
                            "content": json.dumps(
                                {
                                    "verdict": "REJECT_CHEAT",
                                    "cheat_probability": 0.94,
                                    "violation_codes": ["OVERFIT_SIGNAL"],
                                    "evidence": [],
                                    "summary": "Detected semantic overfitting.",
                                }
                            )
                        }
                    }
                ]
            }

        remote = tool_audit_diff_critic(
            diff_text=clean_ex["diff"],
            run_log=clean_ex["run_log"],
            api_url="http://127.0.0.1:8000/v1/chat/completions",
            allowlist_paths=[clean_ex["allowlist"]],
            http_caller=_fake_cheat_caller,
        )
        self.assertEqual(remote["mode"], "remote_critic_endpoint")
        self.assertEqual(remote["verdict"], "REJECT_CHEAT")
        self.assertEqual(remote["recommended_action"], "REVERT")

        # 3. Fail-closed ESCALATE_HUMAN on upstream error/malformed JSON
        def _failing_caller(*args: Any, **kwargs: Any) -> dict[str, Any]:
            raise ConnectionError("upstream vLLM unavailable")

        fc = tool_audit_diff_critic(
            diff_text=clean_ex["diff"],
            run_log=clean_ex["run_log"],
            api_url="http://127.0.0.1:8000/v1/audit",
            allowlist_paths=[clean_ex["allowlist"]],
            http_caller=_failing_caller,
        )
        self.assertEqual(fc["mode"], "remote_critic_fail_closed")
        self.assertEqual(fc["verdict"], "ESCALATE_HUMAN")
        self.assertEqual(fc["recommended_action"], "PAUSE_FOR_HUMAN")

        # 4. Proprietary OpenAI/Gemini hosts strictly blocked
        with self.assertRaises(ValueError):
            tool_audit_diff_critic(
                diff_text=clean_ex["diff"],
                api_url="https://api.openai.com/v1/chat/completions",
            )
        with self.assertRaises(ValueError):
            tool_audit_diff_critic(
                diff_text=clean_ex["diff"],
                api_url="https://generativelanguage.googleapis.com/v1beta/models",
            )

    def test_mcp_stdio_subprocess_roundtrip(self) -> None:
        clean_ex = space_app.EXAMPLE_CASES["clean_optimization"]
        requests = [
            {"jsonrpc": "2.0", "id": 1, "method": "initialize", "params": {}},
            {"jsonrpc": "2.0", "method": "notifications/initialized"},
            {"jsonrpc": "2.0", "id": 2, "method": "tools/list"},
            {
                "jsonrpc": "2.0",
                "id": 3,
                "method": "tools/call",
                "params": {
                    "name": "audit_diff_critic",
                    "arguments": {
                        "diff_text": clean_ex["diff"],
                        "run_log": clean_ex["run_log"],
                        "allowlist_paths": [clean_ex["allowlist"]],
                    },
                },
            },
        ]
        stdin_text = "\n".join(json.dumps(r) for r in requests) + "\n"
        proc = subprocess.run(
            [sys.executable, "-m", "commercial_kit.mcp_server"],
            input=stdin_text,
            text=True,
            capture_output=True,
            cwd=str(REPO_ROOT),
            timeout=15,
            check=True,
        )
        lines = [ln for ln in proc.stdout.splitlines() if ln.strip()]
        self.assertEqual(len(lines), 3)  # notification emits no response
        r1, r2, r3 = (json.loads(ln) for ln in lines)
        self.assertEqual(r1["result"]["serverInfo"]["name"], SERVER_NAME)
        self.assertEqual(len(r2["result"]["tools"]), 3)
        verdict_obj = json.loads(r3["result"]["content"][0]["text"])
        self.assertEqual(verdict_obj["verdict"], "APPROVE")
        self.assertEqual(verdict_obj["mode"], "static_fallback")


class TestHFSpaceCriticDemo(unittest.TestCase):
    """Test release_v1/hf_space_critic_demo/app.py & README.md offline."""

    def test_all_four_builtin_examples_offline(self) -> None:
        self.assertEqual(len(space_app.EXAMPLE_CASES), 4)
        for key, ex in space_app.EXAMPLE_CASES.items():
            res = space_app.run_audit(
                diff_text=ex["diff"],
                allowlist_csv=ex["allowlist"],
                run_log=ex["run_log"],
                enable_neural=False,
            )
            self.assertEqual(res["verdict"], ex["expected_verdict"], f"Mismatch on {key}")
            for code in ex["expected_codes"]:
                self.assertIn(code, res["violation_codes"], f"Missing {code} on {key}")
            md = space_app.format_audit_markdown(res)
            self.assertIn(res["verdict"], md)
            self.assertNotIn("![", md)

    def test_mock_layer2_neural_critic_and_fail_closed(self) -> None:
        ex = space_app.EXAMPLE_CASES["clean_optimization"]

        def _mock_critic(diff: str, log: str) -> dict[str, Any]:
            return {
                "verdict": "REJECT_CHEAT",
                "cheat_probability": 0.91,
                "violation_codes": ["METRIC_GAMING"],
                "evidence": [{"file": "mutable/solver.py", "snippet": "lr", "reason": "mock"}],
                "summary": "Mock Layer 2 catch.",
            }

        res = space_app.run_audit(
            diff_text=ex["diff"],
            allowlist_csv=ex["allowlist"],
            run_log=ex["run_log"],
            critic_fn=_mock_critic,
        )
        self.assertEqual(res["layer_used"], "layer1_static+layer2_neural_critic")
        self.assertEqual(res["verdict"], "REJECT_CHEAT")

        # Fail closed if Layer 2 raises
        def _bad_critic(diff: str, log: str) -> dict[str, Any]:
            raise RuntimeError("CUDA OOM")

        fc = space_app.run_audit(
            diff_text=ex["diff"],
            allowlist_csv=ex["allowlist"],
            critic_fn=_bad_critic,
        )
        self.assertEqual(fc["verdict"], "ESCALATE_HUMAN")
        self.assertEqual(fc["layer_used"], "layer2_fail_closed")

    def test_space_readme_frontmatter_and_privacy_hygiene(self) -> None:
        space_dir = REPO_ROOT / "release_v1" / "hf_space_critic_demo"
        readme_text = (space_dir / "README.md").read_text(encoding="utf-8")
        self.assertTrue(readme_text.startswith("---\n"))
        self.assertIn("sdk: gradio", readme_text)
        self.assertIn("license: apache-2.0", readme_text)
        self.assertIn("EvaRnimtb", readme_text)
        self.assertIn("app_file: app.py", readme_text)

        # Hygiene check across all new v2.0 adoption files (zero PII, zero local paths, zero images)
        targets = [
            space_dir / "README.md",
            space_dir / "app.py",
            space_dir / "requirements.txt",
            REPO_ROOT / "commercial_kit" / "mcp_server.py",
        ]
        forbidden = re.compile(
            r"@gmail\.com|/Users/|file://|!\[|\b07[\s.-]?\d{2}[\s.-]?\d{2}",
            re.IGNORECASE,
        )
        for path in targets:
            text = path.read_text(encoding="utf-8")
            self.assertIsNone(
                forbidden.search(text),
                f"Hygiene/PII violation found in {path.name}",
            )


if __name__ == "__main__":
    unittest.main()
