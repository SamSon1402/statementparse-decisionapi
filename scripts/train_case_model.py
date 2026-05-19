"""Train the CASE classifier, export to ONNX, and save SHAP background data.

The CASE model is a GradientBoostingClassifier on the 18-feature vector. It
outputs a calibrated PD ∈ [0, 1]. We ship three artifacts:

- `models/case.onnx`  — fast inference at serving time (via onnxruntime)
- `models/case.pkl`   — same model in sklearn form, used by SHAP TreeExplainer
- `models/shap_background.npy` — 100-sample background for stable SHAP values

`train_case_model.py` also runs a parity check between sklearn and ONNX
predictions, then prints classification metrics (AUC, precision/recall at the
configured threshold).
"""

from __future__ import annotations

import pickle
import sys
from pathlib import Path

import numpy as np
import onnxruntime as ort
import pandas as pd
from skl2onnx import to_onnx
from skl2onnx.common.data_types import FloatTensorType
from sklearn.ensemble import GradientBoostingClassifier
from sklearn.metrics import classification_report, roc_auc_score
from sklearn.model_selection import train_test_split

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))
from decisionapi.pipeline.features import FEATURE_ORDER  # noqa: E402


def main(
    data_dir: Path = Path("data/synthetic"),
    out_dir: Path = Path("models"),
) -> None:
    df = pd.read_parquet(data_dir / "features.parquet")
    print(f"[train] loaded {len(df):,} rows, label rate = {df['defaulted'].mean():.3f}")

    X = df[list(FEATURE_ORDER)].astype("float32").values
    y = df["defaulted"].astype("int64").values

    X_tr, X_te, y_tr, y_te = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )
    print(f"[train] train={X_tr.shape}  test={X_te.shape}")

    clf = GradientBoostingClassifier(
        n_estimators=200,
        max_depth=4,
        learning_rate=0.05,
        random_state=42,
        subsample=0.85,
    )
    clf.fit(X_tr, y_tr)

    proba_te = clf.predict_proba(X_te)[:, 1]
    auc = roc_auc_score(y_te, proba_te)
    print(f"[train] held-out AUC: {auc:.4f}")
    preds_te = (proba_te >= 0.5).astype(int)
    print(classification_report(y_te, preds_te, digits=3))

    out_dir.mkdir(parents=True, exist_ok=True)

    # ── ONNX export
    onnx_model = to_onnx(
        clf,
        initial_types=[("X", FloatTensorType([None, len(FEATURE_ORDER)]))],
        target_opset={"": 17, "ai.onnx.ml": 3},
        options={id(clf): {"zipmap": False}},  # output array, not list-of-dicts
    )
    onnx_path = out_dir / "case.onnx"
    onnx_path.write_bytes(onnx_model.SerializeToString())
    print(f"[train] wrote {onnx_path} ({onnx_path.stat().st_size / 1024:.1f} KB)")

    # ── parity check
    sess = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])
    onnx_probs = sess.run(None, {"X": X_te[:64].astype(np.float32)})[1]
    onnx_probs = np.asarray(onnx_probs)[:, 1]
    max_diff = float(np.max(np.abs(proba_te[:64] - onnx_probs)))
    print(f"[train] sklearn↔ONNX max-abs-diff (PD on 64 samples): {max_diff:.6f}")
    assert max_diff < 1e-4, f"ONNX parity drift too large: {max_diff}"

    # ── sklearn pickle for SHAP
    pkl_path = out_dir / "case.pkl"
    with pkl_path.open("wb") as f:
        pickle.dump(clf, f)
    print(f"[train] wrote {pkl_path}")

    # ── SHAP background — sample 100 from the training set
    rng = np.random.default_rng(42)
    bg_idx = rng.choice(len(X_tr), size=min(100, len(X_tr)), replace=False)
    bg = X_tr[bg_idx]
    bg_path = out_dir / "shap_background.npy"
    np.save(bg_path, bg)
    print(f"[train] wrote {bg_path} (shape={bg.shape})")

    print("[train] ✅ done")


if __name__ == "__main__":
    main()
