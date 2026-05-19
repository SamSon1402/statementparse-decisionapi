"""Statement-level schemas (DEX-Parser output)."""

from __future__ import annotations

from datetime import date
from decimal import Decimal

from pydantic import BaseModel, ConfigDict, Field

from decisionapi.schemas.transaction import EnrichedTransaction, Transaction


class StatementMeta(BaseModel):
    """Header info extracted from the statement first page."""

    account_number_masked: str
    account_holder: str | None = None
    statement_from: date
    statement_to: date
    opening_balance_aed: Decimal
    closing_balance_aed: Decimal


class ParsedStatement(BaseModel):
    """DEX-Parser output."""

    meta: StatementMeta
    transactions: list[Transaction]


class EnrichedStatement(BaseModel):
    """DEX-Enricher output."""

    model_config = ConfigDict(frozen=False)

    meta: StatementMeta
    transactions: list[EnrichedTransaction]


class ScoreRequest(BaseModel):
    """Direct-JSON entrypoint to the CASE scorer (no PDF parsing)."""

    transactions: list[Transaction] = Field(..., min_length=1)
    requested_amount_aed: Decimal = Field(..., gt=0)
    tenor_months: int = Field(..., gt=0, le=120)
    opening_balance_aed: Decimal | None = None
