"""Model construction, metric computation, and threshold gating.

The gate in :func:`check_thresholds` is what makes the CI training job
meaningful: a run that trains successfully but scores below the configured
floor should still fail the pipeline.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    balanced_accuracy_score,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeClassifier

MODEL_REGISTRY = {
    "logistic_regression": LogisticRegression,
    "random_forest": RandomForestClassifier,
    "gradient_boosting": GradientBoostingClassifier,
    "decision_tree": DecisionTreeClassifier,
}

METRIC_NAMES = (
    "roc_auc",
    "average_precision",
    "f1",
    "precision",
    "recall",
    "accuracy",
    "balanced_accuracy",
)


def build_model(
    model_type: str,
    params: dict[str, Any] | None = None,
    scale_numeric: bool = True,
    random_state: int = 42,
) -> Pipeline:
    """Return an unfitted estimator wrapped in a Pipeline.

    Scaling lives inside the pipeline rather than being applied to the data
    beforehand, so the fitted scaler travels with the model artifact.
    """
    if model_type not in MODEL_REGISTRY:
        raise ValueError(
            f"Unknown model type '{model_type}'. "
            f"Expected one of {sorted(MODEL_REGISTRY)}"
        )

    params = dict(params or {})
    estimator_class = MODEL_REGISTRY[model_type]
    if "random_state" in estimator_class().get_params():
        params.setdefault("random_state", random_state)

    steps: list[tuple[str, Any]] = []
    if scale_numeric:
        steps.append(("scaler", StandardScaler()))
    steps.append(("model", estimator_class(**params)))
    return Pipeline(steps)


def predict_proba_positive(model: Any, X: pd.DataFrame) -> np.ndarray:
    """Get scores for the positive class, falling back to decision_function."""
    if hasattr(model, "predict_proba"):
        return np.asarray(model.predict_proba(X))[:, 1]
    if hasattr(model, "decision_function"):
        return np.asarray(model.decision_function(X))
    raise AttributeError("Estimator exposes neither predict_proba nor decision_function")


def compute_metrics(
    y_true: Any, y_pred: Any, y_score: Any | None = None
) -> dict[str, float]:
    """Compute the full metric set for a binary classification run."""
    y_true = np.asarray(y_true)
    y_pred = np.asarray(y_pred)

    if y_true.shape[0] != y_pred.shape[0]:
        raise ValueError(
            f"Length mismatch: y_true has {y_true.shape[0]} rows, "
            f"y_pred has {y_pred.shape[0]}"
        )
    if y_true.shape[0] == 0:
        raise ValueError("Cannot compute metrics on an empty array")

    metrics = {
        "f1": f1_score(y_true, y_pred, zero_division=0),
        "precision": precision_score(y_true, y_pred, zero_division=0),
        "recall": recall_score(y_true, y_pred, zero_division=0),
        "accuracy": accuracy_score(y_true, y_pred),
        "balanced_accuracy": balanced_accuracy_score(y_true, y_pred),
    }

    if y_score is not None and len(np.unique(y_true)) > 1:
        y_score = np.asarray(y_score)
        metrics["roc_auc"] = roc_auc_score(y_true, y_score)
        metrics["average_precision"] = average_precision_score(y_true, y_score)

    return {name: float(value) for name, value in metrics.items()}


def check_thresholds(
    metrics: dict[str, float], thresholds: dict[str, float]
) -> tuple[bool, list[str]]:
    """Compare metrics against minimum thresholds.

    Returns ``(passed, failure_messages)``. A threshold naming a metric that was
    not computed counts as a failure rather than being silently skipped.
    """
    failures: list[str] = []
    for name, minimum in (thresholds or {}).items():
        if name not in metrics:
            failures.append(f"{name}: not computed, cannot verify >= {minimum}")
            continue
        if metrics[name] < minimum:
            failures.append(f"{name}: {metrics[name]:.4f} < required {minimum}")
    return len(failures) == 0, failures


def format_metrics(metrics: dict[str, float]) -> str:
    width = max((len(name) for name in metrics), default=0)
    return "\n".join(
        f"  {name:<{width}}  {value:.4f}" for name, value in sorted(metrics.items())
    )
