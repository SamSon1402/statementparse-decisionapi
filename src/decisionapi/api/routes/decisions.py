"""POST /v1/decisions/{pdf,score} + POST /v1/parse.

Orchestrates the four-stage pipeline. Times each stage individually and feeds
the numbers into Prometheus + the response payload so callers can diagnose
slow runs at the stage level.
"""

from __future__ import annotations

import time
from decimal import Decimal

from fastapi import APIRouter, File, Form, HTTPException, UploadFile, status
from ulid import ULID

from decisionapi.api.deps import ExplainerDep, ScorerDep
from decisionapi.config import get_settings
from decisionapi.core.logging import get_logger
from decisionapi.core.metrics import (
    approved_amount_aed,
    decisions_total,
    declined_amount_aed,
    end_to_end_latency_seconds,
    parse_errors_total,
    stage_latency_seconds,
)
from decisionapi.pipeline import enricher, parser, rules
from decisionapi.pipeline.features import build_features
from decisionapi.pipeline.rules import RuleContext, apply_outcomes_to_decision
from decisionapi.schemas.decision import (
    Decision,
    DecisionResponse,
    ReasonCode,
    ReasonType,
    StageLatencyMs,
)
from decisionapi.schemas.statement import (
    EnrichedStatement,
    ParsedStatement,
    ScoreRequest,
)

router = APIRouter(prefix="/v1", tags=["decisions"])
log = get_logger(__name__)


# ── shared engine ──────────────────────────────────────────────────────────
def _decide(
    enriched: EnrichedStatement,
    requested_amount_aed: Decimal,
    tenor_months: int,
    scorer,
    explainer,
    stage_ms: dict[str, int],
) -> DecisionResponse:
    settings = get_settings()

    t0 = time.perf_counter()
    features = build_features(enriched.transactions)
    stage_ms["dex_enricher"] += int((time.perf_counter() - t0) * 1000)

    t0 = time.perf_counter()
    pd = scorer.score(features)
    stage_ms["case_scorer"] += int((time.perf_counter() - t0) * 1000)
    stage_latency_seconds.labels(stage="case_scorer").observe(time.perf_counter() - t0)

    # base decision from PD
    if pd < settings.pd_approve_below:
        base_decision = Decision.APPROVE
    elif pd > settings.pd_decline_above:
        base_decision = Decision.DECLINE
    else:
        base_decision = Decision.CONDITIONAL

    # rules
    ctx = RuleContext(
        features=features,
        requested_amount_aed=requested_amount_aed,
        tenor_months=tenor_months,
        pd_score=pd,
        settings=settings,
    )
    outcomes = rules.evaluate(ctx)
    final_decision, max_approved, fired, rule_reasons = apply_outcomes_to_decision(
        base_decision, requested_amount_aed, outcomes
    )

    # SHAP attributions
    t0 = time.perf_counter()
    shap_attrs = explainer.explain(features, top_n=8)
    stage_ms["tars_explainer"] += int((time.perf_counter() - t0) * 1000)
    stage_latency_seconds.labels(stage="tars_explainer").observe(time.perf_counter() - t0)

    # reasons = top SHAP signals + business-rule reasons, dedup'd
    model_reasons: list[ReasonCode] = []
    for a in shap_attrs[:4]:
        r_type = ReasonType.POSITIVE if a.shap > 0 else ReasonType.NEGATIVE
        model_reasons.append(
            ReasonCode(code=_humanize(a.feature, a.shap), weight=round(a.shap, 3), type=r_type)
        )
    all_reasons = model_reasons + rule_reasons

    # update Prometheus counters
    decisions_total.labels(decision=final_decision.value).inc()
    if final_decision == Decision.APPROVE:
        approved_amount_aed.inc(float(max_approved))
    elif final_decision == Decision.DECLINE:
        declined_amount_aed.inc(float(requested_amount_aed))

    total_ms = sum(stage_ms.values())
    stage_ms["total"] = total_ms

    response = DecisionResponse(
        decision=final_decision,
        pd_score=round(pd, 4),
        approval_probability=round(1 - pd, 4),
        requested_amount_aed=requested_amount_aed,
        max_approved_amount_aed=max_approved if final_decision != Decision.DECLINE else Decimal("0"),
        reasons=all_reasons,
        shap_attributions=shap_attrs,
        rules_fired=fired,
        trace_id=str(ULID()),
        model_version=settings.model_version,
        pipeline_latency_ms=StageLatencyMs(**stage_ms),
    )
    log.info(
        "decision.emitted",
        decision=final_decision.value,
        pd=pd,
        ask=str(requested_amount_aed),
        approved=str(response.max_approved_amount_aed),
        trace_id=response.trace_id,
    )
    return response


def _humanize(feature: str, shap_value: float) -> str:
    """Map raw feature name to a short reason code."""
    direction = "STRONG" if shap_value > 0 else "WEAK"
    table = {
        "avg_monthly_inflow_aed": f"{direction}_MONTHLY_INFLOW",
        "pos_inflow_share": f"{direction}_POS_REVENUE_SHARE",
        "inflow_volatility_cv": "VOLATILE_CASHFLOW" if shap_value < 0 else "STABLE_CASHFLOW",
        "nsf_count_3mo": "RECENT_NSF" if shap_value < 0 else "NO_NSF",
        "overdraft_count_3mo": "OVERDRAFT_HISTORY" if shap_value < 0 else "NO_OVERDRAFT",
        "salary_paying_indicator": "PAYS_SALARIES" if shap_value > 0 else "NO_PAYROLL",
        "rent_paying_indicator": "PAYS_RENT" if shap_value > 0 else "NO_RENT_PAYMENT",
        "balance_trend_slope": "BALANCE_TRENDING_UP" if shap_value > 0 else "BALANCE_TRENDING_DOWN",
        "min_balance": f"{direction}_MIN_BALANCE",
        "avg_end_of_month_balance": f"{direction}_EOM_BALANCE",
        "months_of_statement_history": "MATURE_RELATIONSHIP" if shap_value > 0 else "SHORT_HISTORY",
        "cash_deposit_share": "CASH_HEAVY" if shap_value < 0 else "LOW_CASH_RELIANCE",
        "unique_counterparty_count": "DIVERSE_COUNTERPARTIES" if shap_value > 0 else "CONCENTRATED_COUNTERPARTIES",
        "top_counterparty_share": "COUNTERPARTY_CONCENTRATION" if shap_value < 0 else "DIVERSIFIED_REVENUE",
        "large_inflow_count": "LARGE_RECEIPTS" if shap_value > 0 else "NO_LARGE_RECEIPTS",
        "transactions_per_month": "ACTIVE_ACCOUNT" if shap_value > 0 else "QUIET_ACCOUNT",
        "weekend_activity_ratio": "WEEKEND_ACTIVITY",
        "avg_monthly_outflow_aed": f"{direction}_MONTHLY_OUTFLOW",
    }
    return table.get(feature, feature.upper())


# ── endpoints ──────────────────────────────────────────────────────────────
@router.post(
    "/decisions/pdf",
    response_model=DecisionResponse,
    summary="PDF in → decision out (the full pipeline).",
)
async def decide_from_pdf(
    scorer: ScorerDep,
    explainer: ExplainerDep,
    statement: UploadFile = File(..., description="Bank statement PDF"),
    requested_amount_aed: Decimal = Form(..., gt=0),
    tenor_months: int = Form(..., gt=0, le=120),
) -> DecisionResponse:
    settings = get_settings()
    raw = await statement.read()
    if len(raw) > settings.max_pdf_bytes:
        parse_errors_total.labels(reason="too_large").inc()
        raise HTTPException(
            status_code=status.HTTP_413_REQUEST_ENTITY_TOO_LARGE,
            detail=f"PDF exceeds {settings.max_pdf_bytes} bytes",
        )

    stage_ms = {"dex_parser": 0, "dex_enricher": 0, "case_scorer": 0, "tars_explainer": 0}

    e2e_t0 = time.perf_counter()

    t0 = time.perf_counter()
    try:
        parsed: ParsedStatement = parser.parse_bytes(raw)
    except parser.StatementParseError as exc:
        parse_errors_total.labels(reason="parse_error").inc()
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
            detail=f"DEX-Parser failed: {exc}",
        ) from exc
    stage_ms["dex_parser"] = int((time.perf_counter() - t0) * 1000)
    stage_latency_seconds.labels(stage="dex_parser").observe(time.perf_counter() - t0)

    t0 = time.perf_counter()
    enriched = enricher.enrich(parsed)
    stage_ms["dex_enricher"] = int((time.perf_counter() - t0) * 1000)
    stage_latency_seconds.labels(stage="dex_enricher").observe(time.perf_counter() - t0)

    result = _decide(enriched, requested_amount_aed, tenor_months, scorer, explainer, stage_ms)
    end_to_end_latency_seconds.observe(time.perf_counter() - e2e_t0)
    return result


@router.post(
    "/decisions/score",
    response_model=DecisionResponse,
    summary="Score a pre-parsed transaction list (no PDF).",
)
async def decide_from_json(
    payload: ScoreRequest,
    scorer: ScorerDep,
    explainer: ExplainerDep,
) -> DecisionResponse:
    """Used for batch backfills, regression tests, and direct API integration."""
    from decisionapi.schemas.statement import StatementMeta

    if not payload.transactions:
        raise HTTPException(status_code=400, detail="transactions list is empty")

    # synthesize a minimal meta block so the rest of the pipeline is reusable
    dates = [t.ts for t in payload.transactions]
    meta = StatementMeta(
        account_number_masked="****0000",
        statement_from=min(dates),
        statement_to=max(dates),
        opening_balance_aed=payload.opening_balance_aed or Decimal("0"),
        closing_balance_aed=payload.transactions[-1].balance_after_aed or Decimal("0"),
    )
    parsed = ParsedStatement(meta=meta, transactions=payload.transactions)
    enriched = enricher.enrich(parsed)

    stage_ms = {"dex_parser": 0, "dex_enricher": 0, "case_scorer": 0, "tars_explainer": 0}
    e2e_t0 = time.perf_counter()
    result = _decide(
        enriched, payload.requested_amount_aed, payload.tenor_months,
        scorer, explainer, stage_ms,
    )
    end_to_end_latency_seconds.observe(time.perf_counter() - e2e_t0)
    return result


@router.post("/parse", response_model=EnrichedStatement, summary="DEX-only: parse + enrich.")
async def parse_only(statement: UploadFile = File(...)) -> EnrichedStatement:
    """Returns the parsed + categorized statement without running CASE/TARS.
    Useful for the ops team to debug parsing issues without burning model calls.
    """
    raw = await statement.read()
    try:
        parsed = parser.parse_bytes(raw)
    except parser.StatementParseError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    return enricher.enrich(parsed)
