"""Tests for the DEX-Enricher."""

from __future__ import annotations

from datetime import date
from decimal import Decimal

from decisionapi.pipeline.enricher import categorize, enrich
from decisionapi.schemas.statement import ParsedStatement, StatementMeta
from decisionapi.schemas.transaction import Transaction, TxnCategory


def _t(desc: str, amount: float, day: int = 5) -> Transaction:
    return Transaction(
        ts=date(2026, 1, day),
        description=desc,
        amount_aed=Decimal(str(amount)),
        balance_after_aed=Decimal("100"),
    )


def test_categorize_pos_inflow() -> None:
    cat, conf = categorize(_t("POS Settlement Square M0001", 1000))
    assert cat == TxnCategory.POS_INFLOW
    assert conf > 0.9


def test_categorize_salary_outflow() -> None:
    cat, _ = categorize(_t("Salary WPS Payroll", -5000))
    assert cat == TxnCategory.SALARY


def test_categorize_rent_outflow() -> None:
    cat, _ = categorize(_t("Rent Ejari Tenancy Contract", -8000))
    assert cat == TxnCategory.RENT


def test_categorize_nsf() -> None:
    cat, _ = categorize(_t("NSF Returned Cheque Fee", -200))
    assert cat == TxnCategory.NSF


def test_categorize_overdraft() -> None:
    cat, _ = categorize(_t("Overdraft Fee", -350))
    assert cat == TxnCategory.OVERDRAFT_FEE


def test_categorize_unknown_falls_back_to_other() -> None:
    cat, conf = categorize(_t("Mystery thing happened", -50))
    assert cat == TxnCategory.OTHER
    assert conf < 0.5


def test_categorize_inflow_only_rule_does_not_match_outflow() -> None:
    # POS_INFLOW is inflow-only — should not match a (rare) negative POS line
    cat, _ = categorize(_t("POS chargeback reversal", -100))
    assert cat != TxnCategory.POS_INFLOW


def test_enrich_preserves_meta_and_attaches_categories() -> None:
    parsed = ParsedStatement(
        meta=StatementMeta(
            account_number_masked="****1234",
            statement_from=date(2026, 1, 1),
            statement_to=date(2026, 1, 31),
            opening_balance_aed=Decimal("100"),
            closing_balance_aed=Decimal("200"),
        ),
        transactions=[
            _t("POS Settlement Square M0001", 1000),
            _t("Salary WPS Payroll", -5000),
            _t("Rent Ejari", -2000),
        ],
    )
    out = enrich(parsed)
    assert out.meta.statement_from == date(2026, 1, 1)
    cats = [t.category for t in out.transactions]
    assert cats == [TxnCategory.POS_INFLOW, TxnCategory.SALARY, TxnCategory.RENT]
