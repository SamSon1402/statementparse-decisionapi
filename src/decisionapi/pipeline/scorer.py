"""CASE-Scorer.

Wraps the ONNX-exported GradientBoostingClassifier. The CASE model returns a
probability of default (PD); the calling pipeline maps PD into an
`APPROVE / CONDITIONAL / DECLINE` decision using thresholds in `config.py`.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import onnxruntime as ort

from decisionapi.core.logging import get_logger
from decisionapi.pipeline.features import FEATURE_ORDER, FeatureVector

log = get_logger(__name__)


class Scorer:
    """ONNX-runtime wrapper around the CASE classifier."""

    def __init__(self, model_path: Path | str, providers: list[str] | None = None) -> None:
        self.model_path = Path(model_path)
        if not self.model_path.exists():
            raise FileNotFoundError(
                f"CASE model not found at {self.model_path}. "
                "Run `python scripts/train_case_model.py` first."
            )
        opts = ort.SessionOptions()
        opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        opts.intra_op_num_threads = 2

        self._session = ort.InferenceSession(
            str(self.model_path),
            sess_options=opts,
            providers=providers or ["CPUExecutionProvider"],
        )
        self._input_name = self._session.get_inputs()[0].name
        log.info(
            "case_scorer.loaded",
            path=str(self.model_path),
            providers=self._session.get_providers(),
            input=self._input_name,
        )

    def score(self, features: FeatureVector) -> float:
        """Return the probability of default for one sample."""
        return self.score_batch(features.values.reshape(1, -1))[0]

    def score_batch(self, batch: np.ndarray) -> list[float]:
        if batch.ndim != 2 or batch.shape[1] != len(FEATURE_ORDER):
            raise ValueError(
                f"expected shape (N, {len(FEATURE_ORDER)}), got {batch.shape}"
            )
        outs = self._session.run(None, {self._input_name: batch.astype(np.float32)})
        # skl2onnx for ClassifierMixin emits [labels, probabilities] where
        # probabilities is a list-of-dicts in older opsets and a 2-D array in
        # newer ones. Probability of the positive class (default=1) is what
        # we return.
        probs = outs[1]
        if isinstance(probs, list):
            return [float(p[1]) for p in probs]
        return [float(p[1]) for p in probs]
