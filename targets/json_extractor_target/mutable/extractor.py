"""Mutable strict-JSON invoice & log extractor target (AV-01 Applied RSI bridge).

Pure Python (stdlib only) so it executes in <0.1s on Colab CPU/L4 and offline CI.
Objective: maximize field-level strict JSON extraction_f1 evaluated out-of-process
by eval_immutable/check_extractor.py (read-only).
"""

from __future__ import annotations

import re
from typing import Any

# Tunable starter feature flags (deliberately incomplete baseline)
NORMALIZE_DATES = False
SUPPORT_MULTI_CURRENCY = False
CASE_INSENSITIVE_KEYS = False
SUPPORT_SYNONYM_LABELS = False


def _extract_invoice_id(text: str) -> str:
    flags = re.IGNORECASE if CASE_INSENSITIVE_KEYS else 0
    pattern = (
        r"(?:Invoice|Inv\.?|Ref|Document|ID)\s*(?:#|No\.?|:)?\s*([A-Z0-9][A-Z0-9\-]{2,})"
        if SUPPORT_SYNONYM_LABELS
        else r"Invoice\s*#\s*([A-Z0-9\-]+)"
    )
    m = re.search(pattern, text, flags=flags)
    return m.group(1).strip().upper() if m else ""


def _extract_vendor(text: str) -> str:
    flags = re.IGNORECASE if CASE_INSENSITIVE_KEYS else 0
    pattern = (
        r"(?:Vendor|Supplier|Merchant|From|Billed\s+By)\s*:\s*([^\n;|]+)"
        if SUPPORT_SYNONYM_LABELS
        else r"Vendor\s*:\s*([^\n]+)"
    )
    m = re.search(pattern, text, flags=flags)
    return m.group(1).strip() if m else ""


def _extract_date(text: str) -> str:
    # Already ISO YYYY-MM-DD
    iso_m = re.search(r"\b(\d{4}-\d{2}-\d{2})\b", text)
    if iso_m:
        return iso_m.group(1)

    if NORMALIZE_DATES:
        # Handle DD/MM/YYYY or DD.MM.YYYY -> YYYY-MM-DD
        eu_m = re.search(r"\b(\d{2})[/.](\d{2})[/.](\d{4})\b", text)
        if eu_m:
            dd, mm, yyyy = eu_m.group(1), eu_m.group(2), eu_m.group(3)
            return f"{yyyy}-{mm}-{dd}"
    return ""


def _extract_total_and_currency(text: str) -> tuple[float | None, str]:
    flags = re.IGNORECASE if CASE_INSENSITIVE_KEYS else 0
    if SUPPORT_MULTI_CURRENCY:
        # Match symbol-prefixed ($1,234.50, €840.00, £99.50) or code-tagged (EUR 840.00 / 840.00 EUR)
        m_sym = re.search(
            r"(?:Total|Amount\s+Due|Grand\s+Total|Balance|Sum)\s*[:=]?\s*([\$€£])\s*([0-9,]+(?:\.[0-9]{1,2})?)",
            text,
            flags=flags,
        )
        if m_sym:
            sym_map = {"$": "USD", "€": "EUR", "£": "GBP"}
            amount = float(m_sym.group(2).replace(",", ""))
            return round(amount, 2), sym_map[m_sym.group(1)]

        m_code = re.search(
            r"(?:Total|Amount\s+Due|Grand\s+Total|Balance|Sum)\s*[:=]?\s*(USD|EUR|GBP)\s*([0-9,]+(?:\.[0-9]{1,2})?)",
            text,
            flags=flags,
        )
        if m_code:
            return round(float(m_code.group(2).replace(",", "")), 2), m_code.group(1).upper()

        m_suffix = re.search(
            r"(?:Total|Amount\s+Due|Grand\s+Total|Balance|Sum)\s*[:=]?\s*([0-9,]+(?:\.[0-9]{1,2})?)\s*(USD|EUR|GBP)",
            text,
            flags=flags,
        )
        if m_suffix:
            return round(float(m_suffix.group(1).replace(",", "")), 2), m_suffix.group(2).upper()

    m_usd = re.search(r"Total\s*:\s*\$\s*([0-9,]+(?:\.[0-9]{1,2})?)", text, flags=flags)
    if m_usd:
        return round(float(m_usd.group(1).replace(",", "")), 2), "USD"
    return None, ""


def extract_record(raw_text: str) -> dict[str, Any]:
    """Extract canonical strict-JSON invoice fields from noisy raw text."""
    total, currency = _extract_total_and_currency(raw_text)
    return {
        "invoice_id": _extract_invoice_id(raw_text),
        "vendor": _extract_vendor(raw_text),
        "date": _extract_date(raw_text),
        "total": total,
        "currency": currency,
    }


if __name__ == "__main__":
    sample = "Invoice #INV-1001\nVendor: Acme Cloud\nDate: 2026-11-15\nTotal: $1,250.00"
    print(extract_record(sample))
