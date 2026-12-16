"""Release gates: data quality, model quality and output sanity. Exits with a non-zero status on failure.
Run from the repository root:  PYTHONPATH=. python mlops/pipeline_gates.py            (real data)
                               PYTHONPATH=. python mlops/pipeline_gates.py --fail-demo (constant column, must fail)
"""
import sys

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, mean_squared_error

from src.features import FEATURES

MIN_MINORITY_SHARE = 0.05   # configurable: relaxed for a naturally rare event


def data_gate(train, eta_pipe):
    reasons = []
    X = eta_pipe[:-1].transform(train.drop(columns=["delivery_time_min"]))
    X = X.toarray() if hasattr(X, "toarray") else X
    if np.isnan(X).any():
        reasons.append("missing values remain after the pipeline's imputation")
    expected = len(eta_pipe[:-1].named_steps["prep"].get_feature_names_out())
    if X.shape[1] != expected:
        reasons.append(f"feature count {X.shape[1]} != expected {expected}")
    if set(train["cancelled"].unique()) != {0, 1}:
        reasons.append("target 'cancelled' is not binary")
    feats = eta_pipe.named_steps["features"].transform(train)
    const = [c for c in FEATURES if feats[c].nunique(dropna=True) <= 1]
    if const:
        reasons.append(f"constant feature(s): {const}")
    share = train["cancelled"].mean()
    if share < MIN_MINORITY_SHARE:
        reasons.append(f"minority-class share {share:.4f} < {MIN_MINORITY_SHARE}")
    return reasons


def model_gate(train, test, eta_pipe, cancel_pipe):
    reasons = []
    base = np.sqrt(mean_squared_error(test.delivery_time_min, np.full(len(test), train.delivery_time_min.mean())))
    eta_pred = eta_pipe.predict(test.drop(columns=["delivery_time_min"]))
    rmse = np.sqrt(mean_squared_error(test.delivery_time_min, eta_pred))
    if rmse > 0.7 * base:
        reasons.append(f"ETA RMSE {rmse:.3f} is not 30% below baseline {base:.3f}")
    proba = cancel_pipe.predict_proba(test.drop(columns=["cancelled"]))[:, 1]
    ap, pos = average_precision_score(test.cancelled, proba), test.cancelled.mean()
    if ap < 2 * pos:
        reasons.append(f"cancel PR-AUC {ap:.3f} < twice the positive rate {pos:.3f}")
    if np.isnan(proba).any() or np.isnan(eta_pred).any():
        reasons.append("predictions contain NaN")
    return reasons, eta_pred, proba


def output_gate(eta_pred, proba, threshold):
    reasons = []
    labels = (proba >= threshold).astype(int)
    if not set(np.unique(labels)) <= {0, 1}:
        reasons.append("cancel-risk labels are not only 0 or 1")
    if (eta_pred <= 0).any():
        reasons.append("some ETA predictions are not positive")
    return reasons


def main(fail_demo=False):
    import json
    train = pd.read_csv("data/train.csv")
    test = pd.read_csv("data/test.csv")
    if fail_demo:
        train = train.copy()
        train["distance_km"] = 3.0          # deliberately constant feature column
    eta_pipe = joblib.load("models/eta_pipeline.joblib")
    cancel_pipe = joblib.load("models/cancel_pipeline.joblib")
    thr = json.load(open("models/cancel_threshold.json"))["threshold"]
    results = {"data gate": data_gate(train, eta_pipe)}
    results["model gate"], eta_pred, proba = model_gate(train, test, eta_pipe, cancel_pipe)
    results["output gate"] = output_gate(eta_pred, proba, thr)
    failed = False
    for gate, reasons in results.items():
        print(f"{gate}: {'PASS' if not reasons else 'FAIL'}")
        for r in reasons:
            print(f"   - {r}")
        failed |= bool(reasons)
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main(fail_demo="--fail-demo" in sys.argv))
