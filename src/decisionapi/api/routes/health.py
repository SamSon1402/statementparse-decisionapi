"""Liveness + readiness probes."""

from __future__ import annotations

from fastapi import APIRouter, Response, status

from decisionapi.api.deps import ExplainerDep, ScorerDep

router = APIRouter(tags=["health"])


@router.get("/health", summary="Liveness probe")
async def health() -> dict[str, str]:
    return {"status": "ok"}


@router.get("/ready", summary="Readiness probe")
async def ready(response: Response, scorer: ScorerDep, explainer: ExplainerDep) -> dict[str, object]:
    is_ready = scorer is not None and explainer is not None
    if not is_ready:
        response.status_code = status.HTTP_503_SERVICE_UNAVAILABLE
    return {
        "ready": is_ready,
        "checks": {
            "case_scorer": "ok" if scorer is not None else "not_loaded",
            "tars_explainer": "ok" if explainer is not None else "not_loaded",
        },
    }
