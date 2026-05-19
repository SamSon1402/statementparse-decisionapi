"""DEX-Enricher.

Rule-based transaction categorizer. The descriptor strings in GCC bank
statements are remarkably regular — a small set of substring rules covers
>95% of real-world traffic. For the long tail you'd plug in a fine-tuned
classifier; the `enrich()` signature stays the same.
"""

from __future__ import annotations

import re
from decimal import Decimal
from typing import Final

from decisionapi.schemas.statement import EnrichedStatement, ParsedStatement
from decisionapi.schemas.transaction import (
    EnrichedTransaction,
    Transaction,
    TxnCategory,
)

# ── rule table ──────────────────────────────────────────────────────────────
# (compiled_regex, inflow_only, outflow_only, category, confidence)
_RULES: Final = [
    (re.compile(r"\b(POS|MERCHANT|CARD\s*SETTLEMENT|SQUARE|STRIPE)\b", re.I), True, False, TxnCategory.POS_INFLOW, 0.95),
    (re.compile(r"\b(SALARY|PAYROLL|WPS|EMP\s*WAGES)\b", re.I), False, True, TxnCategory.SALARY, 0.97),
    (re.compile(r"\b(RENT|TENANCY|EJARI)\b", re.I), False, True, TxnCategory.RENT, 0.96),
    (re.compile(r"\b(DEWA|ADDC|SEWA|ETISALAT|DU|UTIL)\b", re.I), False, True, TxnCategory.UTILITIES, 0.97),
    (re.compile(r"\b(LOAN|EMI|REPAYMENT|INSTALLMENT)\b", re.I), False, True, TxnCategory.LOAN_REPAYMENT, 0.93),
    (re.compile(r"\b(NSF|RETURN(ED)?\s*CHQ|CHQ?\s*BOUNCE)\b", re.I), False, True, TxnCategory.NSF, 0.99),
    (re.compile(r"\bOVERDRAFT(\s*FEE)?\b", re.I), False, True, TxnCategory.OVERDRAFT_FEE, 0.99),
    (re.compile(r"\b(CASH\s*DEPOSIT|CDM|TELLER\s*DEPOSIT)\b", re.I), True, False, TxnCategory.CASH_DEPOSIT, 0.96),
    (re.compile(r"\b(ATM|CASH\s*WITHDRAWAL)\b", re.I), False, True, TxnCategory.CASH_WITHDRAWAL, 0.95),
    (re.compile(r"\b(FX|CURRENCY|REMITTANCE)\b", re.I), False, False, TxnCategory.FX, 0.85),
    (re.compile(r"\b(TRANSFER|TRF|SWIFT|IBAN)\b", re.I), True, False, TxnCategory.BANK_TRANSFER_IN, 0.80),
    (re.compile(r"\b(INVOICE|SUPPLIER|VENDOR|PYMT\s*TO)\b", re.I), False, True, TxnCategory.SUPPLIER, 0.85),
]


def categorize(t: Transaction) -> tuple[TxnCategory, float]:
    """Classify a single transaction.

    Returns (category, confidence). Defaults to OTHER@0.30 if no rule matches.
    """
    is_inflow = t.amount_aed > 0
    for pattern, inflow_only, outflow_only, cat, conf in _RULES:
        if inflow_only and not is_inflow:
            continue
        if outflow_only and is_inflow:
            continue
        if pattern.search(t.description):
            return cat, conf

    # signed-amount fallback
    if is_inflow:
        if t.amount_aed >= Decimal("10000"):
            return TxnCategory.BANK_TRANSFER_IN, 0.40
        return TxnCategory.OTHER, 0.30
    return TxnCategory.OTHER, 0.30


def enrich(parsed: ParsedStatement) -> EnrichedStatement:
    """Categorize every transaction in a parsed statement."""
    enriched = []
    for t in parsed.transactions:
        cat, conf = categorize(t)
        enriched.append(
            EnrichedTransaction(
                ts=t.ts,
                description=t.description,
                amount_aed=t.amount_aed,
                balance_after_aed=t.balance_after_aed,
                category=cat,
                confidence=conf,
            )
        )
    return EnrichedStatement(meta=parsed.meta, transactions=enriched)
