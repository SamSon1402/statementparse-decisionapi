"""FastAPI dependencies — singletons resolved from app.state."""

from __future__ import annotations

from typing import Annotated

from fastapi import Depends, Request

from decisionapi.pipeline.explainer import Explainer
from decisionapi.pipeline.scorer import Scorer


def get_scorer(request: Request) -> Scorer:
    return request.app.state.scorer  # type: ignore[no-any-return]


def get_explainer(request: Request) -> Explainer:
    return request.app.state.explainer  # type: ignore[no-any-return]


ScorerDep = Annotated[Scorer, Depends(get_scorer)]
ExplainerDep = Annotated[Explainer, Depends(get_explainer)]
