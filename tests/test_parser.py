"""Tests for the DEX-Parser."""

from __future__ import annotations

from datetime import date
from decimal import Decimal

import pytest

from decisionapi.pipeline.parser import (
    StatementParseError,
    _mask_account,
    _parse_amount,
    _parse_date,
    parse_text,
)

GOOD_STATEMENT = """\
Emirates NBD Business Account Statement

Account Number: AE0312345678901234
Account Holder: Al Madina Foods LLC                          Currency: AED
Statement Period: 01/01/2026 to 31/01/2026
Opening Balance: 12,500.00
Closing Balance: 18,742.50

Date         Description                                Amount       Balance
05/01/2026   POS Settlement Square M0001              4,250.00      16,750.00
07/01/2026   Salary WPS Payroll                      -8,500.00       8,250.00
12/01/2026   POS Settlement Square M0001              3,120.00      11,370.00
14/01/2026   Rent Ejari Tenancy                      -5,000.00       6,370.00
20/01/2026   POS Settlement Square M0001              7,250.00      13,620.00
28/01/2026   DEWA Utility Bill                         -877.50      12,742.50
31/01/2026   POS Settlement Square M0001              6,000.00      18,742.50
"""


def test_parse_date_supports_multiple_formats() -> None:
    assert _parse_date("12/03/2026") == date(2026, 3, 12)
    assert _parse_date("12-03-2026") == date(2026, 3, 12)
    assert _parse_date("2026-03-12") == date(2026, 3, 12)


def test_parse_date_rejects_garbage() -> None:
    with pytest.raises(ValueError):
        _parse_date("not-a-date")


def test_parse_amount_handles_commas() -> None:
    assert _parse_amount("1,250.50") == Decimal("1250.50")
    assert _parse_amount("-877.50") == Decimal("-877.50")


def test_mask_account() -> None:
    assert _mask_account("AE0312345678901234") == "**************1234"
    assert _mask_account("0042") == "0042"  # too short to mask


def test_parse_text_happy_path() -> None:
    parsed = parse_text(GOOD_STATEMENT)
    assert parsed.meta.account_number_masked.endswith("1234")
    assert parsed.meta.statement_from == date(2026, 1, 1)
    assert parsed.meta.statement_to == date(2026, 1, 31)
    assert parsed.meta.opening_balance_aed == Decimal("12500.00")
    assert parsed.meta.closing_balance_aed == Decimal("18742.50")
    assert len(parsed.transactions) == 7
    # signs preserved
    assert parsed.transactions[0].amount_aed > 0  # POS inflow
    assert parsed.transactions[1].amount_aed < 0  # Salary outflow


def test_parse_text_raises_on_missing_header() -> None:
    bad = "Some random PDF with no header info\nDate    Desc    Amount    Balance\n"
    with pytest.raises(StatementParseError):
        parse_text(bad)


def test_parse_text_raises_when_no_transactions() -> None:
    header_only = """\
Account Number: AE03000000001234
Statement Period: 01/01/2026 to 31/01/2026
Opening Balance: 100.00
Closing Balance: 100.00
"""
    with pytest.raises(StatementParseError):
        parse_text(header_only)
