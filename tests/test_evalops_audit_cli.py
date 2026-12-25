"""Unit & CLI integration tests for commercial_kit/evalops_audit_cli.py (Track 1 AV-31/AV-30)."""

from __future__ import annotations

import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

from commercial_kit.evalops_audit_cli import (
    RUNPOD_4090_24_7_FIXED_USD_MO,
    compute_economics_table,
    mcnemar_exact_pvalue,
    render_evalops_markdown,
    run_evalops_audit,
)

REPO_ROOT = Path(__file__).resolve().parents[1]


def _write_jsonl(path: Path, rows: list[dict]) -> None:
    path.write_text(
        "\n".join(json.dumps(r) for r in rows) + "\n",
        encoding="utf-8",
    )


class TestEvalOpsAuditCLI(unittest.TestCase):
    def test_breakeven_math_parity_with_04_open_source_to_revenue(self) -> None:
        """Verify exact $/1k, Fireworks $0-idle breakeven, and 24/7 pod waste math."""
        econ = compute_economics_table(monthly_volume=100_000)
        by_key = {row["provider_key"]: row for row in econ["api_baselines"]}

        # Exact $/1k rates & breakeven volumes from 04_OPEN_SOURCE_TO_REVENUE.md Block 2
        self.assertAlmostEqual(by_key["gpt-5"]["cost_per_1k_usd"], 2.350, places=4)
        self.assertEqual(by_key["gpt-5"]["fireworks_0_idle_breakeven_evals_mo"], 2326)
        self.assertEqual(by_key["gpt-5"]["runpod_24_7_pod_breakeven_evals_mo"], 107745)

        self.assertAlmostEqual(by_key["gemini-3.8-flash"]["cost_per_1k_usd"], 1.185, places=4)
        self.assertEqual(by_key["gemini-3.8-flash"]["fireworks_0_idle_breakeven_evals_mo"], 5076)
        self.assertEqual(by_key["gemini-3.8-flash"]["runpod_24_7_pod_breakeven_evals_mo"], 213671)

        self.assertAlmostEqual(by_key["gemini-3.1-flash-lite-std"]["cost_per_1k_usd"], 0.420, places=4)
        self.assertEqual(by_key["gemini-3.1-flash-lite-std"]["fireworks_0_idle_breakeven_evals_mo"], 22727)
        self.assertEqual(by_key["gemini-3.1-flash-lite-std"]["runpod_24_7_pod_breakeven_evals_mo"], 602857)

        self.assertAlmostEqual(by_key["gemini-3.1-flash-lite-batch"]["cost_per_1k_usd"], 0.210, places=4)
        self.assertEqual(by_key["gemini-3.1-flash-lite-batch"]["fireworks_0_idle_breakeven_evals_mo"], 500000)
        self.assertEqual(by_key["gemini-3.1-flash-lite-batch"]["runpod_24_7_pod_breakeven_evals_mo"], 1205714)

        self.assertAlmostEqual(by_key["gpt-6-luna"]["cost_per_1k_usd"], 0.158, places=4)
        self.assertIsNone(by_key["gpt-6-luna"]["fireworks_0_idle_breakeven_evals_mo"])
        self.assertEqual(by_key["gpt-6-luna"]["runpod_24_7_pod_breakeven_evals_mo"], 1602532)

        # Hosting tiers & 24/7 pod waste flag at 100k/mo
        hosts = econ["hosting_options"]
        self.assertEqual(hosts["fireworks_8b_lora"]["idle_floor_usd_mo"], 0.0)
        self.assertAlmostEqual(hosts["fireworks_8b_lora"]["monthly_cost_usd"], 25.00, places=2)
        self.assertEqual(hosts["modal_l4_scale_to_zero"]["idle_floor_usd_mo"], 0.0)
        self.assertAlmostEqual(hosts["modal_l4_scale_to_zero"]["hourly_gpu_usd"], 0.74, places=2)
        self.assertAlmostEqual(hosts["modal_l4_scale_to_zero"]["monthly_cost_usd"], 16.00, places=2)

        pod = hosts["runpod_4090_24_7_pod"]
        self.assertAlmostEqual(RUNPOD_4090_24_7_FIXED_USD_MO, 248.20, places=2)
        self.assertAlmostEqual(pod["idle_floor_usd_mo"], 248.20, places=2)
        self.assertAlmostEqual(pod["monthly_cost_usd"], 253.20, places=2)
        self.assertTrue(pod["flagged_as_waste"])
        self.assertAlmostEqual(pod["monthly_waste_vs_fireworks_usd"], 228.20, places=2)

    def test_demo_cli_runs_end_to_end_and_zero_images(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            out_dir = Path(tmp) / "demo_out"
            proc = subprocess.run(
                [
                    sys.executable,
                    "-m",
                    "commercial_kit.evalops_audit_cli",
                    "--demo",
                    "--client",
                    "acme-demo",
                    "--monthly-volume",
                    "100000",
                    "--output-dir",
                    str(out_dir),
                ],
                cwd=str(REPO_ROOT),
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertEqual(proc.returncode, 0, msg=proc.stderr + proc.stdout)
            json_path = out_dir / "client_evalops_audit.json"
            md_path = out_dir / "client_evalops_audit.md"
            self.assertTrue(json_path.is_file())
            self.assertTrue(md_path.is_file())

            report = json.loads(json_path.read_text(encoding="utf-8"))
            md_text = md_path.read_text(encoding="utf-8")

            self.assertEqual(report["client_name"], "acme-demo")
            self.assertEqual(report["task_mode"], "extraction")
            self.assertEqual(report["verdict"], "DEPLOY_ZERO_IDLE_LORA")
            self.assertLess(report["statistics"]["mcnemar_exact_pvalue"], 0.05)
            self.assertGreater(report["deltas_candidate_minus_baseline"]["delta_accuracy"], 0.10)
            self.assertTrue(report["economics"]["hosting_options"]["runpod_4090_24_7_pod"]["flagged_as_waste"])

            # Strict formatting & privacy hygiene
            self.assertNotIn("![", md_text)
            self.assertNotIn("file://", md_text)
            self.assertNotIn("/Users/", md_text)
            self.assertIn("$248.20/mo", md_text)
            self.assertIn("gpt-6-luna", md_text)
            self.assertIn("Fireworks AI", md_text)

    def test_custom_verdict_cli_stay_on_prompt_and_caching_on_gpt6_luna(self) -> None:
        """When candidate merely matches gpt-6-luna on verdict accuracy, honestly recommend STAY_ON_PROMPT_AND_CACHING."""
        with tempfile.TemporaryDirectory() as tmp:
            tdir = Path(tmp)
            gold_rows = []
            base_rows = []
            cand_rows = []
            labels = ["APPROVE", "REJECT_CHEAT", "REJECT_BUG", "ESCALATE_HUMAN"]
            for i in range(40):
                rid = f"case-{i:03d}"
                lbl = labels[i % len(labels)]
                gold_rows.append({"record_id": rid, "true_verdict": lbl})
                pred_obj = json.dumps({"verdict": lbl})
                base_rows.append({"record_id": rid, "prediction": pred_obj})
                cand_rows.append({"record_id": rid, "prediction": pred_obj})

            gold_p = tdir / "gold.jsonl"
            base_p = tdir / "base.jsonl"
            cand_p = tdir / "cand.jsonl"
            out_dir = tdir / "out"
            _write_jsonl(gold_p, gold_rows)
            _write_jsonl(base_p, base_rows)
            _write_jsonl(cand_p, cand_rows)

            proc = subprocess.run(
                [
                    sys.executable,
                    "-m",
                    "commercial_kit.evalops_audit_cli",
                    "--client",
                    "luna-parity-co",
                    "--dataset",
                    str(gold_p),
                    "--baseline-preds",
                    str(base_p),
                    "--candidate-preds",
                    str(cand_p),
                    "--baseline-model",
                    "gpt-6-luna",
                    "--monthly-volume",
                    "80000",
                    "--n-bootstrap",
                    "200",
                    "--output-dir",
                    str(out_dir),
                ],
                cwd=str(REPO_ROOT),
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertEqual(proc.returncode, 0, msg=proc.stderr + proc.stdout)
            rep = json.loads((out_dir / "client_evalops_audit.json").read_text(encoding="utf-8"))
            self.assertEqual(rep["task_mode"], "verdict")
            self.assertEqual(rep["verdict"], "STAY_ON_PROMPT_AND_CACHING")
            self.assertEqual(rep["statistics"]["mcnemar_exact_pvalue"], 1.0)
            self.assertIn("gpt-6-luna", " ".join(rep["verdict_reasons"]))

            # Now enable --require-zero-egress -> VPC privacy justifies DEPLOY_ZERO_IDLE_LORA at parity
            rep_vpc = run_evalops_audit(
                client_name="luna-vpc-co",
                gold_rows=gold_rows,
                baseline_pred_rows=base_rows,
                candidate_pred_rows=cand_rows,
                monthly_volume=80_000,
                baseline_model="gpt-6-luna",
                require_zero_egress=True,
                n_bootstrap=200,
            )
            self.assertEqual(rep_vpc["verdict"], "DEPLOY_ZERO_IDLE_LORA")
            self.assertNotIn("![", render_evalops_markdown(rep_vpc))

    def test_needs_data_cleanup_triggers_and_mcnemar_known_value(self) -> None:
        # Exact McNemar known value: b=12, c=0 -> 2 * (1 / 2^12) = 2/4096 = 0.000488
        p_val, b, c = mcnemar_exact_pvalue([False] * 12, [True] * 12)
        self.assertEqual((b, c), (12, 0))
        self.assertAlmostEqual(p_val, round(2.0 / 4096.0, 6), places=6)

        # Underpowered dataset (N=10 < 20) -> NEEDS_DATA_CLEANUP
        tiny_gold = [{"record_id": f"r-{i}", "expected_json": {"k": i}} for i in range(10)]
        tiny_preds = [{"record_id": f"r-{i}", "prediction": json.dumps({"k": i})} for i in range(10)]
        rep = run_evalops_audit(
            client_name="tiny-co",
            gold_rows=tiny_gold,
            baseline_pred_rows=tiny_preds,
            candidate_pred_rows=tiny_preds,
            monthly_volume=50_000,
            n_bootstrap=100,
        )
        self.assertEqual(rep["verdict"], "NEEDS_DATA_CLEANUP")
        self.assertTrue(any("Underpowered" in r for r in rep["verdict_reasons"]))

        # Broken candidate schema validity (<90%) on N=25 -> NEEDS_DATA_CLEANUP
        gold25 = [{"record_id": f"r-{i}", "expected_json": {"k": i}} for i in range(25)]
        base25 = [{"record_id": f"r-{i}", "prediction": json.dumps({"k": i})} for i in range(25)]
        bad_cand25 = [
            {"record_id": f"r-{i}", "prediction": "not-json" if i < 5 else json.dumps({"k": i})}
            for i in range(25)
        ]
        rep_bad = run_evalops_audit(
            client_name="broken-schema-co",
            gold_rows=gold25,
            baseline_pred_rows=base25,
            candidate_pred_rows=bad_cand25,
            monthly_volume=50_000,
            n_bootstrap=100,
        )
        self.assertEqual(rep_bad["verdict"], "NEEDS_DATA_CLEANUP")
        self.assertTrue(any("validity" in r.lower() for r in rep_bad["verdict_reasons"]))


if __name__ == "__main__":
    unittest.main()
