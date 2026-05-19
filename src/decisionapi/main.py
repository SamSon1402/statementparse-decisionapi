"""FastAPI application factory + lifespan.

Loads the CASE scorer (ONNX) and TARS explainer (SHAP) once at startup.
"""

from __future__ import annotations

from collections.abc import AsyncIterator
from contextlib import asynccontextmanager

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import Response
from prometheus_client import generate_latest

from decisionapi.api.routes import decisions, health
from decisionapi.config import get_settings
from decisionapi.core.logging import configure_logging, get_logger
from decisionapi.core.metrics import model_loaded_info, registry
from decisionapi.pipeline.explainer import Explainer
from decisionapi.pipeline.scorer import Scorer

log = get_logger(__name__)


@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncIterator[None]:
    settings = get_settings()
    configure_logging(settings.log_level, settings.log_json)
    log.info("app.starting", env=settings.env, model_version=settings.model_version)

    app.state.scorer = Scorer(model_path=settings.model_path)
    app.state.explainer = Explainer(
        sklearn_path=settings.sklearn_path,
        background_path=settings.background_path,
    )
    model_loaded_info.labels(version=settings.model_version).set(1)

    log.info("app.started")
    try:
        yield
    finally:
        log.info("app.stopping")


def create_app() -> FastAPI:
    settings = get_settings()

    app = FastAPI(
        title="StatementParse → DecisionAPI",
        description="DEX → CASE → TARS credit decisioning pipeline.",
        version="0.4.0",
        lifespan=lifespan,
        docs_url="/docs",
        redoc_url="/redoc",
    )

    app.add_middleware(
        CORSMiddleware,
        allow_origins=settings.cors_origins,
        allow_methods=["*"],
        allow_headers=["*"],
        allow_credentials=True,
    )

    app.include_router(health.router)
    app.include_router(decisions.router)

    if settings.metrics_enabled:
        @app.get("/metrics", include_in_schema=False)
        async def metrics() -> Response:
            return Response(
                content=generate_latest(registry),
                media_type="text/plain; version=0.0.4; charset=utf-8",
            )

    return app


app = create_app()


def cli() -> None:
    """`decisionapi` console-script entrypoint."""
    import uvicorn

    settings = get_settings()
    uvicorn.run(
        "decisionapi.main:app",
        host="0.0.0.0",
        port=8000,
        log_level=settings.log_level.lower(),
        reload=not settings.is_production,
    )
