"""Decision response schemas."""

from __future__ import annotations

import enum
from decimal import Decimal

from pydantic import BaseModel, Field


class Decision(str, enum.Enum):
    APPROVE = "APPROVE"
    CONDITIONAL = "CONDITIONAL"
    DECLINE = "DECLINE"


class ReasonType(str, enum.Enum):
    POSITIVE = "POSITIVE"
    NEGATIVE = "NEGATIVE"
    HARD_FAIL = "HARD_FAIL"
    CAP = "CAP"


class ReasonCode(BaseModel):
    """Human-readable reason for a decision."""

    code: str
    weight: float
    type: ReasonType


class ShapAttribution(BaseModel):
    """Per-feature SHAP value (TARS output)."""

    feature: str
    value: float
    shap: float


class RuleFired(BaseModel):
    rule: str
    action: str


class StageLatencyMs(BaseModel):
    dex_parser: int = 0
    dex_enricher: int = 0
    case_scorer: int = 0
    tars_explainer: int = 0
    total: int = 0


class DecisionResponse(BaseModel):
    """Top-level response from POST /v1/decisions/*."""

    decision: Decision
    pd_score: float = Field(..., ge=0.0, le=1.0)
    approval_probability: float = Field(..., ge=0.0, le=1.0)
    requested_amount_aed: Decimal
    max_approved_amount_aed: Decimal
    reasons: list[ReasonCode]
    shap_attributions: list[ShapAttribution]
    rules_fired: list[RuleFired]
    trace_id: str
    model_version: str
    pipeline_latency_ms: StageLatencyMs
