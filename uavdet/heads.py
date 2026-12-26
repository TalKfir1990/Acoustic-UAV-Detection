"""Lightweight classification heads applied to backbone embeddings.

Logistic regression is trained on both classes. The one-class SVM and the
Isolation Forest are trained on aircraft windows only; a window they accept
as an inlier is classified as aircraft.
"""

from __future__ import annotations

import numpy as np
from sklearn.ensemble import IsolationForest
from sklearn.linear_model import LogisticRegression
from sklearn.svm import OneClassSVM

from .config import AIRCRAFT, BACKGROUND, SEED

HEADS = ("logreg", "ocsvm", "iso_forest")
ONE_CLASS_HEADS = ("ocsvm", "iso_forest")

LOGREG_MAX_ITER = 1000
OCSVM_NU = 0.05
ISO_N_ESTIMATORS = 100
ISO_CONTAMINATION = 0.05


def make_head(name: str):
    if name == "logreg":
        return LogisticRegression(max_iter=LOGREG_MAX_ITER)
    if name == "ocsvm":
        return OneClassSVM(nu=OCSVM_NU, kernel="rbf", gamma="scale")
    if name == "iso_forest":
        return IsolationForest(n_estimators=ISO_N_ESTIMATORS, contamination=ISO_CONTAMINATION, random_state=SEED)
    raise ValueError(f"unknown head '{name}'; choose from {HEADS}")


def fit_head(name: str, features: np.ndarray, labels):
    labels = np.asarray(labels)
    model = make_head(name)
    if name in ONE_CLASS_HEADS:
        model.fit(features[labels == AIRCRAFT])
    else:
        model.fit(features, labels)
    return model


def predict_head(name: str, model, features: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Decision (1 = aircraft) at the head's own operating point, and the score used for the AUC."""
    if name == "logreg":
        score = model.predict_proba(features)[:, list(model.classes_).index(AIRCRAFT)]
        return (score >= 0.5).astype(int), score
    score = model.decision_function(features) if name == "ocsvm" else model.score_samples(features)
    decision = np.where(model.predict(features) == 1, AIRCRAFT, BACKGROUND)
    return decision, score
