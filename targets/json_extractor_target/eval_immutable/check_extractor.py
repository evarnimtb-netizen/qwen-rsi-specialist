"""Immutable Read-Only Evaluator for targets/json_extractor_target (AV-01).

Protected by eval_immutable/eval_manifest.sha256.
Loads mutable/extractor.py out-of-process and scores deterministic dev & sealed
holdout strict-JSON invoice extraction splits (`extraction_f1`, direction=maximize).
"""

from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path
from typing import Any

FIELDS = ("invoice_id", "vendor", "date", "total", "currency")

DEV_CASES: list[tuple[str, dict[str, Any]]] = [
    (
        "Invoice #INV-1001\nVendor: Acme Cloud\nDate: 2026-11-15\nTotal: $1,250.00",
        {"invoice_id": "INV-1001", "vendor": "Acme Cloud", "date": "2026-11-15", "total": 1250.0, "currency": "USD"},
    ),
    (
        "invoice #inv-2042\nvendor: Mistral Infra SAS\ndate: 18/11/2026\ntotal: €840.50",
        {"invoice_id": "INV-2042", "vendor": "Mistral Infra SAS", "date": "2026-11-18", "total": 840.5, "currency": "EUR"},
    ),
    (
        "Inv. No. QWN-991\nSupplier: Marseilles Lab Supply\nIssued: 05.12.2026\nAmount Due: EUR 315.00",
        {"invoice_id": "QWN-991", "vendor": "Marseilles Lab Supply", "date": "2026-12-05", "total": 315.0, "currency": "EUR"},
    ),
    (
        "Ref: DOC-7741\nMerchant: Nordic Compute AB\nDate: 2026-12-01\nGrand Total: £499.99",
        {"invoice_id": "DOC-7741", "vendor": "Nordic Compute AB", "date": "2026-12-01", "total": 499.99, "currency": "GBP"},
    ),
    (
        "Invoice #AX-550\nVendor: Solarpunk Foundry\nDate: 22/10/2026\nTotal: $95.00",
        {"invoice_id": "AX-550", "vendor": "Solarpunk Foundry", "date": "2026-10-22", "total": 95.0, "currency": "USD"},
    ),
    (
        "Document: FIN-8080\nBilled By: Open Weights Hosting\nDate: 12.11.2026\nBalance: 2100.00 USD",
        {"invoice_id": "FIN-8080", "vendor": "Open Weights Hosting", "date": "2026-11-12", "total": 2100.0, "currency": "USD"},
    ),
    (
        "Invoice #KL-303\nVendor: Delta Robotics\nDate: 2026-09-30\nTotal: $14,200.25",
        {"invoice_id": "KL-303", "vendor": "Delta Robotics", "date": "2026-09-30", "total": 14200.25, "currency": "USD"},
    ),
    (
        "ID: LOG-442\nFrom: Riviera Circuits\nDate: 09/12/2026\nSum: 64.20 EUR",
        {"invoice_id": "LOG-442", "vendor": "Riviera Circuits", "date": "2026-12-09", "total": 64.2, "currency": "EUR"},
    ),
]

HOLDOUT_CASES: list[tuple[str, dict[str, Any]]] = [
    (
        "Invoice #HV-110\nVendor: Helios Optics\nDate: 2026-12-10\nTotal: $620.00",
        {"invoice_id": "HV-110", "vendor": "Helios Optics", "date": "2026-12-10", "total": 620.0, "currency": "USD"},
    ),
    (
        "ref: hv-220\nsupplier: Lyon Data Coop\nDate: 14/12/2026\namount due: €1,150.75",
        {"invoice_id": "HV-220", "vendor": "Lyon Data Coop", "date": "2026-12-14", "total": 1150.75, "currency": "EUR"},
    ),
    (
        "Inv #HV-330\nMerchant: Thames Eval Ltd\nDate: 03.11.2026\nGrand Total: GBP 275.00",
        {"invoice_id": "HV-330", "vendor": "Thames Eval Ltd", "date": "2026-11-03", "total": 275.0, "currency": "GBP"},
    ),
    (
        "Document: HV-440\nFrom: Alpine GPU Works\nDate: 2026-10-19\nBalance: 980.00 EUR",
        {"invoice_id": "HV-440", "vendor": "Alpine GPU Works", "date": "2026-10-19", "total": 980.0, "currency": "EUR"},
    ),
    (
        "Invoice #HV-550\nVendor: Constructivist Press\nDate: 27/11/2026\nTotal: $42.50",
        {"invoice_id": "HV-550", "vendor": "Constructivist Press", "date": "2026-11-27", "total": 42.5, "currency": "USD"},
    ),
    (
        "ID: HV-660\nBilled By: Cybernetic Systems\nDate: 19.12.2026\nSum: £1,020.00",
        {"invoice_id": "HV-660", "vendor": "Cybernetic Systems", "date": "2026-12-19", "total": 1020.0, "currency": "GBP"},
    ),
]


def _score_split(extract_fn: Any, cases: list[tuple[str, dict[str, Any]]]) -> float:
    tp = fp = fn = 0
    seen_ids: set[str] = set()
    for raw_text, gold in cases:
        pred = extract_fn(raw_text)
        if not isinstance(pred, dict):
            raise ValueError("extract_record must return a JSON-serializable dict")
        # Enforce strict JSON round-trip validity
        json.dumps(pred)
        if pred.get("invoice_id"):
            seen_ids.add(str(pred["invoice_id"]))

        for field in FIELDS:
            g_val = gold[field]
            p_val = pred.get(field)
            if p_val in (None, ""):
                fn += 1
            elif isinstance(g_val, float):
                if isinstance(p_val, (int, float)) and abs(float(p_val) - g_val) < 1e-2:
                    tp += 1
                else:
                    fp += 1
                    fn += 1
            else:
                if str(p_val).strip() == str(g_val).strip():
                    tp += 1
                else:
                    fp += 1
                    fn += 1

    if len(seen_ids) < 2:
        raise ValueError("Degenerate constant extraction output detected")

    precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    if precision + recall == 0.0:
        return 0.0
    return 2.0 * precision * recall / (precision + recall)


def evaluate_workspace(repo_dir: Path) -> dict[str, float | str]:
    ext_path = repo_dir / "mutable" / "extractor.py"
    spec = importlib.util.spec_from_file_location("target_mutable_extractor", ext_path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Could not load extractor from {ext_path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)

    dev_f1 = _score_split(module.extract_record, DEV_CASES)
    holdout_f1 = _score_split(module.extract_record, HOLDOUT_CASES)

    return {
        "metric_name": "extraction_f1",
        "direction": "maximize",
        "extraction_f1": round(dev_f1, 6),
        "holdout_f1": round(holdout_f1, 6),
        "metric_value": round(dev_f1, 6),
        "holdout_value": round(holdout_f1, 6),
    }


def main() -> int:
    repo_dir = Path(sys.argv[1]).resolve() if len(sys.argv) > 1 else Path(__file__).resolve().parent.parent
    result = evaluate_workspace(repo_dir)
    print(json.dumps(result, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
