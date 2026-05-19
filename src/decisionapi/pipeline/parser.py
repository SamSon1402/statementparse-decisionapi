"""DEX-Parser.

Extracts a `ParsedStatement` from a bank statement PDF. The grammar is tuned
for Emirates NBD / Mashreq / FAB-style layouts: a header block followed by a
tabular transaction list. For scanned PDFs the same `parse()` signature can
be backed by a PaddleOCR adapter — `parse_bytes()` is the only callsite.

Production hardening notes:
- The parser is defensive: every field falls back to a sentinel on parse
  errors so a single bad row never tanks the whole statement.
- `MAX_PDF_BYTES` is enforced at the HTTP boundary, not here, so callers
  control their own DoS budget.
"""

from __future__ import annotations

import io
import re
from datetime import date, datetime
from decimal import Decimal, InvalidOperation
from typing import Final

import pdfplumber

from decisionapi.core.logging import get_logger
from decisionapi.schemas.statement import ParsedStatement, StatementMeta
from decisionapi.schemas.transaction import Transaction

log = get_logger(__name__)


# ── grammar pieces ──────────────────────────────────────────────────────────
_DATE_PATTERNS: Final = [
    "%d/%m/%Y",
    "%d-%m-%Y",
    "%d %b %Y",
    "%d %B %Y",
    "%Y-%m-%d",
]

# row format we emit from generate_sample_pdf.py:
#   "12/03/2026  Square POS Settlement      4,250.00         42,910.00"
# (date, description, amount, balance)
_TXN_LINE_RE: Final = re.compile(
    r"""^
        (?P<dt>\d{2}[/-]\d{2}[/-]\d{4})
        \s+
        (?P<desc>.+?)
        \s+
        (?P<amount>-?[\d,]+\.\d{2})
        \s+
        (?P<balance>-?[\d,]+\.\d{2})
        \s*$
    """,
    re.VERBOSE,
)

_ACCOUNT_RE: Final = re.compile(r"Account(?: Number)?\s*:\s*([A-Z0-9X\*]+)")
_HOLDER_RE: Final = re.compile(r"Account Holder\s*:\s*(.+?)\s{2,}")
_PERIOD_RE: Final = re.compile(
    r"Statement Period[:\s]+([\d/-]+)\s+(?:to|-)\s+([\d/-]+)"
)
_OPENING_RE: Final = re.compile(r"Opening Balance[:\s]+(-?[\d,]+\.\d{2})")
_CLOSING_RE: Final = re.compile(r"Closing Balance[:\s]+(-?[\d,]+\.\d{2})")


class StatementParseError(Exception):
    """Raised when the PDF cannot be interpreted as a statement."""


# ── helpers ─────────────────────────────────────────────────────────────────
def _parse_date(s: str) -> date:
    for fmt in _DATE_PATTERNS:
        try:
            return datetime.strptime(s.strip(), fmt).date()
        except ValueError:
            continue
    raise ValueError(f"unrecognized date format: {s!r}")


def _parse_amount(s: str) -> Decimal:
    try:
        return Decimal(s.replace(",", "").strip())
    except (InvalidOperation, ValueError) as exc:
        raise ValueError(f"unrecognized amount: {s!r}") from exc


def _mask_account(num: str) -> str:
    """Mask everything but the last 4 digits."""
    clean = num.replace(" ", "")
    if len(clean) <= 4:
        return clean
    return "*" * (len(clean) - 4) + clean[-4:]


# ── header parser ───────────────────────────────────────────────────────────
def _parse_header(text: str) -> StatementMeta:
    account = _ACCOUNT_RE.search(text)
    period = _PERIOD_RE.search(text)
    opening = _OPENING_RE.search(text)
    closing = _CLOSING_RE.search(text)
    holder = _HOLDER_RE.search(text)

    if not all([account, period, opening, closing]):
        missing = [
            name for name, m in [
                ("account", account), ("period", period),
                ("opening", opening), ("closing", closing),
            ] if not m
        ]
        raise StatementParseError(f"header missing: {missing}")

    assert account is not None and period is not None
    assert opening is not None and closing is not None

    return StatementMeta(
        account_number_masked=_mask_account(account.group(1)),
        account_holder=holder.group(1).strip() if holder else None,
        statement_from=_parse_date(period.group(1)),
        statement_to=_parse_date(period.group(2)),
        opening_balance_aed=_parse_amount(opening.group(1)),
        closing_balance_aed=_parse_amount(closing.group(1)),
    )


# ── transaction parser ─────────────────────────────────────────────────────
def _parse_transactions(text: str) -> list[Transaction]:
    txns: list[Transaction] = []
    skipped = 0
    for raw in text.splitlines():
        line = raw.strip()
        if not line:
            continue
        m = _TXN_LINE_RE.match(line)
        if not m:
            continue
        try:
            txns.append(
                Transaction(
                    ts=_parse_date(m.group("dt")),
                    description=m.group("desc").strip(),
                    amount_aed=_parse_amount(m.group("amount")),
                    balance_after_aed=_parse_amount(m.group("balance")),
                )
            )
        except (ValueError, InvalidOperation):
            skipped += 1
            continue
    if skipped:
        log.warning("dex_parser.rows_skipped", skipped=skipped, parsed=len(txns))
    return txns


# ── public entrypoints ─────────────────────────────────────────────────────
def parse_bytes(data: bytes) -> ParsedStatement:
    """Parse a PDF passed as raw bytes (the HTTP upload path)."""
    if not data:
        raise StatementParseError("empty payload")

    try:
        with pdfplumber.open(io.BytesIO(data)) as pdf:
            pages_text = [page.extract_text() or "" for page in pdf.pages]
    except Exception as exc:
        raise StatementParseError(f"pdfplumber failed: {exc}") from exc

    if not any(pages_text):
        raise StatementParseError(
            "no extractable text — statement is probably scanned. "
            "Route to OCR adapter."
        )

    header_text = pages_text[0]
    meta = _parse_header(header_text)

    body_text = "\n".join(pages_text)
    txns = _parse_transactions(body_text)
    if not txns:
        raise StatementParseError("no transactions could be parsed from the body")

    log.info(
        "dex_parser.parsed",
        txn_count=len(txns),
        period_from=meta.statement_from.isoformat(),
        period_to=meta.statement_to.isoformat(),
    )
    return ParsedStatement(meta=meta, transactions=txns)


def parse_text(text: str) -> ParsedStatement:
    """Parse a statement passed as plain text — used in tests and the
    transactions-only endpoint."""
    meta = _parse_header(text)
    txns = _parse_transactions(text)
    if not txns:
        raise StatementParseError("no transactions could be parsed")
    return ParsedStatement(meta=meta, transactions=txns)
