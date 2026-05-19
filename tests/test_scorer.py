"""Tests for CASE-Scorer and TARS-Explainer."""

from __future__ import annotations

from datetime import date
from decimal import Decimal
from pathlib import Path

import numpy as np
import pytest

from decisionapi.pipeline.explainer import Explainer
from decisionapi.pipeline.features import FEATURE_ORDER, FeatureVector, build_features
from decisionapi.pipeline.scorer import Scorer
from decisionapi.schemas.transaction import EnrichedTransaction, TxnCategory


def test_feature_order_length() -> None:
    assert len(FEATURE_ORDER) == 18


def test_feature_vector_shape_validation() -> None:
    with pytest.raises(ValueError, match="shape"):
        FeatureVector(values=np.zeros(5, dtype=np.float32))


def test_build_features_empty() -> None:
    fv = build_features([])
    assert fv.values.shape == (len(FEATURE_ORDER),)
    assert (fv.values == 0).all()


def test_build_features_populates_pos_inflow_share() -> None:
    txns = [
        EnrichedTransaction(
            ts=date(2026, 1, day),
            description="POS Settlement Square",
            amount_aed=Decimal("1000"),
            balance_after_aed=Decimal("1000") * day,
            category=TxnCategory.POS_INFLOW,
            confidence=0.95,
        )
        for day in range(1, 11)
    ]
    fv = build_features(txns)
    d = fv.as_dict()
    assert d["pos_inflow_share"] == pytest.approx(1.0)
    assert d["transactions_per_month"] == 10


def test_scorer_loads_and_scores(tiny_artifacts: dict[str, Path]) -> None:
    sc = Scorer(tiny_artifacts["onnx"])
    fv = FeatureVector(values=np.zeros(len(FEATURE_ORDER), dtype=np.float32))
    pd = sc.score(fv)
    assert 0.0 <= pd <= 1.0


def test_scorer_raises_on_missing_model(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError):
        Scorer(tmp_path / "no.onnx")


def test_scorer_rejects_wrong_shape(tiny_artifacts: dict[str, Path]) -> None:
    sc = Scorer(tiny_artifacts["onnx"])
    with pytest.raises(ValueError, match="expected shape"):
        sc.score_batch(np.zeros((1, 5), dtype=np.float32))


def test_explainer_returns_top_n(tiny_artifacts: dict[str, Path]) -> None:
    ex = Explainer(tiny_artifacts["pkl"], tiny_artifacts["bg"])
    fv = FeatureVector(values=np.zeros(len(FEATURE_ORDER), dtype=np.float32))
    attrs = ex.explain(fv, top_n=5)
    assert len(attrs) == 5
    for a in attrs:
        assert a.feature in FEATURE_ORDER
        assert isinstance(a.shap, float)


def test_explainer_sorts_by_magnitude(tiny_artifacts: dict[str, Path]) -> None:
    ex = Explainer(tiny_artifacts["pkl"], tiny_artifacts["bg"])
    v = np.zeros(len(FEATURE_ORDER), dtype=np.float32)
    v[8] = 1.5  # nsf_count_3mo — the one we trained the synthetic label on
    fv = FeatureVector(values=v)
    attrs = ex.explain(fv, top_n=8)
    # |shap| should be monotonically non-increasing
    magnitudes = [abs(a.shap) for a in attrs]
    assert magnitudes == sorted(magnitudes, reverse=True)
