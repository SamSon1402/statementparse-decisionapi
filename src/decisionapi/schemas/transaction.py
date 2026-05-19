"""Transaction-level schemas.

A `Transaction` is what the DEX-Parser produces. The DEX-Enricher annotates
it with a `category` (rule-based) and writes it out as `EnrichedTransaction`.
"""

from __future__ import annotations

import enum
from datetime import date
from decimal import Decimal

from pydantic import BaseModel, ConfigDict, Field


class TxnCategory(str, enum.Enum):
    """Categorization scheme. Aligns with what a bank-feed normalizer would emit."""

    POS_INFLOW = "POS_INFLOW"               # card-machine settlements
    BANK_TRANSFER_IN = "BANK_TRANSFER_IN"   # B2B receipts
    CASH_DEPOSIT = "CASH_DEPOSIT"
    SALARY = "SALARY"                       # outgoing payroll
    RENT = "RENT"
    SUPPLIER = "SUPPLIER"
    UTILITIES = "UTILITIES"
    LOAN_REPAYMENT = "LOAN_REPAYMENT"
    NSF = "NSF"                             # non-sufficient funds
    OVERDRAFT_FEE = "OVERDRAFT_FEE"
    CASH_WITHDRAWAL = "CASH_WITHDRAWAL"
    FX = "FX"
    OTHER = "OTHER"


class Transaction(BaseModel):
    """Raw parsed transaction — output of the DEX-Parser stage."""

    model_config = ConfigDict(frozen=True)

    ts: date
    description: str
    amount_aed: Decimal       # positive=inflow, negative=outflow
    balance_after_aed: Decimal | None = None


class EnrichedTransaction(Transaction):
    """Transaction with a category attached — output of DEX-Enricher."""

    model_config = ConfigDict(frozen=True)

    category: TxnCategory = Field(default=TxnCategory.OTHER)
    confidence: float = Field(default=1.0, ge=0.0, le=1.0)
