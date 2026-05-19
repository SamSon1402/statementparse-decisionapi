"""TARS-Explain.

SHAP-based feature attribution. We deliberately keep the sklearn pickle
alongside the ONNX artifact because SHAP TreeExplainer works directly on the
sklearn estimator and is dramatically faster than a generic KernelExplainer
over ONNX. Inference still flows through ONNX; SHAP is only used for the
TARS stage.

Returns a list of `ShapAttribution` sorted by |shap| descending, plus the
top-N most influential features used to construct the human-readable reasons.
"""

from __future__ import annotations

import pickle
from pathlib import Path

import numpy as np
import shap

from decisionapi.core.logging import get_logger
from decisionapi.pipeline.features import FEATURE_ORDER, FeatureVector
from decisionapi.schemas.decision import ShapAttribution

log = get_logger(__name__)


class Explainer:
    """SHAP TreeExplainer wrapper. Loaded once at process startup."""

    def __init__(self, sklearn_path: Path | str, background_path: Path | str) -> None:
        self.sklearn_path = Path(sklearn_path)
        if not self.sklearn_path.exists():
            raise FileNotFoundError(
                f"sklearn pickle not found at {self.sklearn_path}"
            )
        with self.sklearn_path.open("rb") as f:
            self._model = pickle.load(f)

        bg_path = Path(background_path)
        if bg_path.exists():
            background = np.load(bg_path)
            self._explainer = shap.TreeExplainer(self._model, data=background, feature_perturbation="interventional")
        else:
            # TreeExplainer can run without a background but values become
            # less stable. Log and continue — train_case_model.py writes one.
            log.warning("tars_explainer.no_background", path=str(bg_path))
            self._explainer = shap.TreeExplainer(self._model)

        log.info("tars_explainer.loaded", model=str(self.sklearn_path))

    def explain(self, features: FeatureVector, top_n: int = 8) -> list[ShapAttribution]:
        x = features.values.reshape(1, -1).astype(np.float64)
        raw = self._explainer.shap_values(x, check_additivity=False)

        # SHAP layout depends on sklearn version and class count.
        # GradientBoostingClassifier(binary) typically returns shape (1, F) for
        # the positive-class margin. Newer versions may return (1, F, n_classes).
        arr = np.asarray(raw)
        if arr.ndim == 3:           # (samples, features, classes)
            shap_vec = arr[0, :, 1]
        elif arr.ndim == 2:         # (samples, features)
            shap_vec = arr[0]
        else:                       # something exotic
            shap_vec = np.array(arr).flatten()[: len(FEATURE_ORDER)]

        # NB. positive SHAP value here = pushes PD up = NEGATIVE for the applicant
        # We sign-flip so positive shap = positive for applicant, to match the
        # human reading in the response payload.
        applicant_shap = -shap_vec
        order = np.argsort(np.abs(applicant_shap))[::-1][:top_n]
        return [
            ShapAttribution(
                feature=FEATURE_ORDER[i],
                value=float(features.values[i]),
                shap=float(round(applicant_shap[i], 4)),
            )
            for i in order
        ]
