"""Pytest fixtures.

We train a tiny GradientBoostingClassifier in-memory once per test session
and export ONNX + sklearn pickle + SHAP background to a temp directory, so
tests don't depend on `make bootstrap` having run beforehand.
"""

from __future__ import annotations

import pickle
from collections.abc import AsyncIterator, Iterator
from pathlib import Path

import numpy as np
import pytest
import pytest_asyncio
from httpx import ASGITransport, AsyncClient
from skl2onnx import to_onnx
from skl2onnx.common.data_types import FloatTensorType
from sklearn.ensemble import GradientBoostingClassifier

from decisionapi.pipeline.features import FEATURE_ORDER


@pytest.fixture(scope="session")
def tiny_artifacts(tmp_path_factory: pytest.TempPathFactory) -> dict[str, Path]:
    """Fit a tiny GBM and write all three artifacts to a temp dir."""
    rng = np.random.default_rng(0)
    X = rng.standard_normal((400, len(FEATURE_ORDER))).astype(np.float32)
    # Synthetic label: positive class when feature[8] (nsf_count_3mo) is high.
    y = (X[:, 8] > 0.3).astype(np.int64)

    clf = GradientBoostingClassifier(n_estimators=30, max_depth=3, random_state=0)
    clf.fit(X, y)

    onnx = to_onnx(
        clf,
        initial_types=[("X", FloatTensorType([None, len(FEATURE_ORDER)]))],
        target_opset={"": 17, "ai.onnx.ml": 3},
        options={id(clf): {"zipmap": False}},
    )

    out_dir = tmp_path_factory.mktemp("models")
    onnx_path = out_dir / "case.onnx"
    onnx_path.write_bytes(onnx.SerializeToString())

    pkl_path = out_dir / "case.pkl"
    with pkl_path.open("wb") as f:
        pickle.dump(clf, f)

    bg_path = out_dir / "shap_background.npy"
    np.save(bg_path, X[:50])

    return {"onnx": onnx_path, "pkl": pkl_path, "bg": bg_path}


@pytest.fixture(autouse=True)
def _env(tiny_artifacts: dict[str, Path], monkeypatch: pytest.MonkeyPatch) -> Iterator[None]:
    monkeypatch.setenv("DECISIONAPI_MODEL_PATH", str(tiny_artifacts["onnx"]))
    monkeypatch.setenv("DECISIONAPI_SKLEARN_PATH", str(tiny_artifacts["pkl"]))
    monkeypatch.setenv("DECISIONAPI_BACKGROUND_PATH", str(tiny_artifacts["bg"]))
    monkeypatch.setenv("DECISIONAPI_LOG_LEVEL", "WARNING")
    # Don't HARD_DECLINE on short history in tests (we feed 1-month statements)
    monkeypatch.setenv("DECISIONAPI_MIN_STATEMENT_MONTHS", "1")

    from decisionapi import config as _config
    _config.get_settings.cache_clear()
    yield
    _config.get_settings.cache_clear()


@pytest_asyncio.fixture
async def client() -> AsyncIterator[AsyncClient]:
    from decisionapi.main import create_app

    app = create_app()
    transport = ASGITransport(app=app)
    async with AsyncClient(transport=transport, base_url="http://test") as c:
        async with app.router.lifespan_context(app):
            yield c
