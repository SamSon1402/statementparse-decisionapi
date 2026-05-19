"""End-to-end API tests via httpx ASGIClient."""

from __future__ import annotations

from datetime import date

import pytest
from httpx import AsyncClient


@pytest.mark.asyncio
async def test_health(client: AsyncClient) -> None:
    r = await client.get("/health")
    assert r.status_code == 200
    assert r.json() == {"status": "ok"}


@pytest.mark.asyncio
async def test_ready_reports_loaded_components(client: AsyncClient) -> None:
    r = await client.get("/ready")
    assert r.status_code == 200
    body = r.json()
    assert body["ready"] is True
    assert body["checks"]["case_scorer"] == "ok"
    assert body["checks"]["tars_explainer"] == "ok"


@pytest.mark.asyncio
async def test_metrics_endpoint(client: AsyncClient) -> None:
    r = await client.get("/metrics")
    assert r.status_code == 200
    body = r.text
    assert "decisionapi_decisions_total" in body
    assert "decisionapi_stage_latency_seconds" in body


@pytest.mark.asyncio
async def test_decisions_score_endpoint_returns_decision(client: AsyncClient) -> None:
    """Hit /v1/decisions/score with a synthetic transaction history."""
    txns = [
        {
            "ts": date(2026, 1, d).isoformat(),
            "description": "POS Settlement Square M0001",
            "amount_aed": "1500.00",
            "balance_after_aed": str(1000 + 1500 * d),
        }
        for d in range(1, 21)
    ] + [
        {
            "ts": date(2026, 1, 26).isoformat(),
            "description": "Salary WPS Payroll",
            "amount_aed": "-8000.00",
            "balance_after_aed": str(1000 + 1500 * 20 - 8000),
        },
        {
            "ts": date(2026, 1, 28).isoformat(),
            "description": "Rent Ejari Tenancy",
            "amount_aed": "-5000.00",
            "balance_after_aed": str(1000 + 1500 * 20 - 8000 - 5000),
        },
    ]
    payload = {
        "transactions": txns,
        "requested_amount_aed": "80000",
        "tenor_months": 12,
        "opening_balance_aed": "1000",
    }
    r = await client.post("/v1/decisions/score", json=payload)
    assert r.status_code == 200, r.text
    body = r.json()
    assert body["decision"] in {"APPROVE", "CONDITIONAL", "DECLINE"}
    assert 0.0 <= body["pd_score"] <= 1.0
    assert body["model_version"]
    assert isinstance(body["shap_attributions"], list) and len(body["shap_attributions"]) > 0
    assert body["pipeline_latency_ms"]["total"] >= 0


@pytest.mark.asyncio
async def test_decisions_score_rejects_empty_transactions(client: AsyncClient) -> None:
    payload = {
        "transactions": [],
        "requested_amount_aed": "10000",
        "tenor_months": 12,
    }
    r = await client.post("/v1/decisions/score", json=payload)
    # Pydantic should reject min_length=1 before the handler even runs
    assert r.status_code == 422
