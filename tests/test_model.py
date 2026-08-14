"""Model validation tests.

Two questions are being asked here. First, does the model honour its contract:
right shape, right dtype, probabilities in [0, 1]? Second, does it actually
learn — on synthetic data with known signal, and on a sample of the real
dataset against a floor that random guessing could not clear.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
from sklearn.model_selection import train_test_split

from src.evaluate import (
    build_model,
    check_thresholds,
    compute_metrics,
    predict_proba_positive,
)
from src.preprocessing import (
    align_columns,
    apply_imputation,
    compute_imputation_values,
    encode_categoricals,
    prepare_dataset,
)

RANDOM_STATE = 42


def _fit_on_frame(X_train, X_test, y_train, model_type="logistic_regression", params=None):
    """Run the same preprocess-then-fit path that src/train.py uses."""
    values = compute_imputation_values(X_train)
    X_train = encode_categoricals(apply_imputation(X_train, values))
    X_test = align_columns(
        encode_categoricals(apply_imputation(X_test, values)), list(X_train.columns)
    )

    model = build_model(
        model_type,
        params or {"max_iter": 1000, "class_weight": "balanced"},
        random_state=RANDOM_STATE,
    )
    model.fit(X_train, y_train)
    return model, X_test


class TestPredictionContract:
    def test_predictions_have_the_correct_shape_and_dtype(self, separable_data):
        X, y = separable_data
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=0.25, random_state=RANDOM_STATE, stratify=y
        )
        model, X_test_encoded = _fit_on_frame(X_train, X_test, y_train)

        predictions = model.predict(X_test_encoded)

        assert isinstance(predictions, np.ndarray)
        assert predictions.shape == (len(X_test),)
        assert predictions.ndim == 1
        assert np.issubdtype(predictions.dtype, np.integer)
        assert set(np.unique(predictions)) <= {0, 1}

    def test_probabilities_are_valid(self, separable_data):
        """Scores must be genuine probabilities, one per row, inside [0, 1]."""
        X, y = separable_data
        X_train, X_test, y_train, _ = train_test_split(
            X, y, test_size=0.25, random_state=RANDOM_STATE, stratify=y
        )
        model, X_test_encoded = _fit_on_frame(X_train, X_test, y_train)

        scores = predict_proba_positive(model, X_test_encoded)

        assert scores.shape == (len(X_test),)
        assert np.all(scores >= 0.0) and np.all(scores <= 1.0)
        assert not np.isnan(scores).any()

    def test_predictions_are_deterministic(self, separable_data):
        """Two identical calls must return identical results."""
        X, y = separable_data
        X_train, X_test, y_train, _ = train_test_split(
            X, y, test_size=0.25, random_state=RANDOM_STATE, stratify=y
        )
        model, X_test_encoded = _fit_on_frame(X_train, X_test, y_train)

        first = model.predict(X_test_encoded)
        second = model.predict(X_test_encoded)
        np.testing.assert_array_equal(first, second)


class TestPerformanceFloor:
    def test_model_learns_a_known_signal(self, separable_data):
        """On data with planted signal, accuracy must be far above chance."""
        X, y = separable_data
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=0.25, random_state=RANDOM_STATE, stratify=y
        )
        model, X_test_encoded = _fit_on_frame(X_train, X_test, y_train)

        metrics = compute_metrics(
            y_test,
            model.predict(X_test_encoded),
            predict_proba_positive(model, X_test_encoded),
        )
        assert metrics["accuracy"] >= 0.85
        assert metrics["roc_auc"] >= 0.90

    def test_model_beats_the_baseline_on_real_data(self, raw_data, config):
        """A conservative floor on the real dataset: clearly better than chance.

        The floor is 0.65 ROC AUC while the tuned pipeline reaches roughly 0.78,
        so this fails on a genuine regression rather than on sampling noise.
        """
        X, y = prepare_dataset(
            raw_data,
            target=config.get("data.target"),
            drop_columns=config.get("data.drop_columns", []),
            positive_label=config.get("data.positive_label", "Yes"),
        )
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=0.25, random_state=RANDOM_STATE, stratify=y
        )
        model, X_test_encoded = _fit_on_frame(X_train, X_test, y_train)

        metrics = compute_metrics(
            y_test,
            model.predict(X_test_encoded),
            predict_proba_positive(model, X_test_encoded),
        )
        assert metrics["roc_auc"] >= 0.65, f"ROC AUC fell to {metrics['roc_auc']:.3f}"
        assert metrics["recall"] >= 0.30, f"Recall fell to {metrics['recall']:.3f}"

    def test_model_handles_missing_values_end_to_end(self, raw_data, config):
        """Rows with NaNs must flow through the pipeline without an exception."""
        X, y = prepare_dataset(
            raw_data,
            target=config.get("data.target"),
            drop_columns=config.get("data.drop_columns", []),
            positive_label=config.get("data.positive_label", "Yes"),
        )
        assert X.isna().sum().sum() > 0, "Expected missing values in the raw features"

        X_train, X_test, y_train, _ = train_test_split(
            X, y, test_size=0.25, random_state=RANDOM_STATE, stratify=y
        )
        model, X_test_encoded = _fit_on_frame(X_train, X_test, y_train)
        predictions = model.predict(X_test_encoded)
        assert len(predictions) == len(X_test)


class TestModelFactoryAndGating:
    @pytest.mark.parametrize(
        "model_type", ["logistic_regression", "random_forest", "decision_tree"]
    )
    def test_every_registered_model_type_can_be_built_and_fitted(
        self, separable_data, model_type
    ):
        X, y = separable_data
        X_encoded = encode_categoricals(X)
        model = build_model(model_type, params={}, random_state=RANDOM_STATE)
        model.fit(X_encoded, y)
        assert len(model.predict(X_encoded)) == len(y)

    def test_unknown_model_type_raises(self):
        with pytest.raises(ValueError, match="Unknown model type"):
            build_model("neural_vibes", params={})

    def test_threshold_gate_fails_a_weak_model(self):
        """The gate that CI relies on must actually reject bad metrics."""
        passed, failures = check_thresholds(
            {"roc_auc": 0.51, "f1": 0.10}, {"roc_auc": 0.70, "f1": 0.30}
        )
        assert passed is False
        assert len(failures) == 2

    def test_threshold_gate_passes_a_good_model(self):
        passed, failures = check_thresholds(
            {"roc_auc": 0.79, "f1": 0.47}, {"roc_auc": 0.70, "f1": 0.30}
        )
        assert passed is True
        assert failures == []

    def test_missing_metric_counts_as_a_failure(self):
        """A threshold on an uncomputed metric must not silently pass."""
        passed, failures = check_thresholds({"f1": 0.9}, {"roc_auc": 0.70})
        assert passed is False
        assert "not computed" in failures[0]

    def test_compute_metrics_rejects_mismatched_lengths(self):
        with pytest.raises(ValueError, match="Length mismatch"):
            compute_metrics([0, 1, 1], [0, 1])
