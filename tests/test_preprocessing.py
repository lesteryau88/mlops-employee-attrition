"""Unit tests for src/preprocessing.py.

These cover the four properties that matter most for a preprocessing layer:
missing values are filled correctly, categoricals are encoded correctly, the
input frame is never mutated, and bad input fails loudly instead of quietly
producing a wrong model.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from src.preprocessing import (
    align_columns,
    apply_imputation,
    compute_imputation_values,
    drop_unused_columns,
    encode_categoricals,
    encode_target,
    impute_missing,
    prepare_dataset,
    select_features,
    split_feature_types,
)


# ---------------------------------------------------------------------------
# Missing value handling
# ---------------------------------------------------------------------------


class TestMissingValues:
    def test_impute_missing_fills_every_gap(self, toy_frame):
        """After imputation no NaN should remain anywhere in the frame."""
        result = impute_missing(toy_frame)
        assert result.isna().sum().sum() == 0
        assert result.shape == toy_frame.shape

    def test_median_imputation_uses_the_correct_value(self, toy_frame):
        """The numeric gap must be filled with the median of the observed values."""
        # age observed values: 25, 35, 45, 55 -> median 40.0
        result = impute_missing(toy_frame, numeric_strategy="median")
        assert result.loc[2, "age"] == pytest.approx(40.0)

        # income observed values: 1000, 2000, 3000, 5000 -> mean 2750.0
        result_mean = impute_missing(toy_frame, numeric_strategy="mean")
        assert result_mean.loc[3, "income"] == pytest.approx(2750.0)

    def test_categorical_imputation_strategies(self, toy_frame):
        """most_frequent picks the mode; constant uses the supplied fill value."""
        mode_filled = impute_missing(toy_frame, categorical_strategy="most_frequent")
        assert mode_filled.loc[3, "department"] == "Sales"  # Sales appears twice

        constant_filled = impute_missing(
            toy_frame, categorical_strategy="constant", fill_value="Unknown"
        )
        assert constant_filled.loc[3, "department"] == "Unknown"

    def test_imputation_values_are_learned_once_and_reused(self, toy_frame):
        """Fit on one frame, transform another: the fill value must not change.

        This is the property that prevents test-set leakage. If the fill value
        were recomputed on the second frame it would be 100.0, not 40.0.
        """
        values = compute_imputation_values(toy_frame, numeric_strategy="median")
        assert values["age"] == pytest.approx(40.0)

        incoming = pd.DataFrame(
            {
                "age": [np.nan, 100.0, 200.0],
                "income": [1.0, 2.0, 3.0],
                "department": ["HR", "HR", "HR"],
                "overtime": ["No", "No", "No"],
                "attrition": ["No", "No", "No"],
            }
        )
        transformed = apply_imputation(incoming, values)
        assert transformed.loc[0, "age"] == pytest.approx(40.0)

    def test_all_nan_column_falls_back_to_zero(self):
        """A column with no observed values has no median; it must not stay NaN."""
        frame = pd.DataFrame({"empty": [np.nan, np.nan], "other": [1.0, 2.0]})
        result = impute_missing(frame)
        assert result["empty"].tolist() == [0.0, 0.0]


# ---------------------------------------------------------------------------
# Categorical encoding
# ---------------------------------------------------------------------------


class TestCategoricalEncoding:
    def test_encode_categoricals_creates_one_column_per_level(self, toy_frame):
        """One-hot encoding must expand each category into its own indicator."""
        frame = toy_frame.drop(columns=["attrition"]).dropna()
        result = encode_categoricals(frame, columns=["overtime"])

        assert "overtime" not in result.columns
        assert "overtime_Yes" in result.columns
        assert "overtime_No" in result.columns
        # Indicators must be mutually exclusive and sum to exactly one per row.
        assert (result[["overtime_Yes", "overtime_No"]].sum(axis=1) == 1).all()
        assert result[["overtime_Yes", "overtime_No"]].dtypes.eq(np.int64).all()

    def test_drop_first_removes_one_level(self, toy_frame):
        """drop_first avoids the dummy-variable trap for linear models."""
        frame = toy_frame.dropna()
        full = encode_categoricals(frame, columns=["overtime"], drop_first=False)
        reduced = encode_categoricals(frame, columns=["overtime"], drop_first=True)
        assert full.shape[1] - reduced.shape[1] == 1

    def test_encode_categoricals_defaults_to_all_object_columns(self, toy_frame):
        """With no explicit column list, every non-numeric column is encoded."""
        frame = toy_frame.dropna()
        result = encode_categoricals(frame)
        remaining_objects = result.select_dtypes(include="object").columns.tolist()
        assert remaining_objects == []

    def test_align_columns_matches_the_training_matrix(self):
        """A split missing a rare category must still produce the same columns."""
        train_columns = ["age", "role_Manager", "role_Engineer", "role_Intern"]
        incoming = pd.DataFrame(
            {"age": [30], "role_Manager": [1], "role_Engineer": [0], "extra": [9]}
        )
        aligned = align_columns(incoming, train_columns)

        assert list(aligned.columns) == train_columns
        assert aligned.loc[0, "role_Intern"] == 0  # absent level filled with zero
        assert "extra" not in aligned.columns  # unseen column dropped


# ---------------------------------------------------------------------------
# Immutability
# ---------------------------------------------------------------------------


class TestImmutability:
    @pytest.mark.parametrize(
        "operation",
        [
            lambda df: impute_missing(df),
            lambda df: encode_categoricals(df, columns=["overtime"]),
            lambda df: drop_unused_columns(df, ["income"]),
            lambda df: encode_target(df, "attrition", "Yes"),
            lambda df: select_features(df, "attrition", ["age", "department"]),
        ],
    )
    def test_operations_do_not_modify_the_input(self, toy_frame, operation):
        """Every preprocessing function must leave its argument untouched."""
        before = toy_frame.copy(deep=True)
        operation(toy_frame)
        pd.testing.assert_frame_equal(toy_frame, before)

    def test_returned_frame_is_a_distinct_object(self, toy_frame):
        """Writing to the result must not reach back into the original."""
        result = impute_missing(toy_frame)
        result.loc[0, "age"] = -999
        assert toy_frame.loc[0, "age"] == 25


# ---------------------------------------------------------------------------
# Error handling
# ---------------------------------------------------------------------------


class TestErrorHandling:
    def test_unknown_numeric_strategy_raises(self, toy_frame):
        with pytest.raises(ValueError, match="Unknown numeric_strategy"):
            impute_missing(toy_frame, numeric_strategy="teleport")

    def test_unknown_categorical_strategy_raises(self, toy_frame):
        with pytest.raises(ValueError, match="Unknown categorical_strategy"):
            impute_missing(toy_frame, categorical_strategy="vibes")

    def test_missing_target_column_raises(self, toy_frame):
        with pytest.raises(ValueError, match="not found"):
            encode_target(toy_frame, target="does_not_exist")

    def test_encoding_an_absent_column_raises(self, toy_frame):
        with pytest.raises(ValueError, match="absent"):
            encode_categoricals(toy_frame, columns=["nonexistent"])

    def test_non_dataframe_input_raises(self):
        with pytest.raises(TypeError, match="DataFrame"):
            impute_missing({"age": [1, 2, 3]})

    def test_empty_dataframe_raises(self):
        with pytest.raises(ValueError, match="no columns"):
            impute_missing(pd.DataFrame())

    def test_unknown_feature_subset_raises(self, toy_frame):
        with pytest.raises(ValueError, match="unknown columns"):
            select_features(toy_frame, "attrition", ["age", "salary_in_doubloons"])

    def test_positive_label_that_matches_nothing_raises(self, toy_frame):
        """A typo in positive_label would silently produce an all-zero target."""
        with pytest.raises(ValueError, match="single class"):
            encode_target(toy_frame, "attrition", positive_label="YES_PLEASE")


# ---------------------------------------------------------------------------
# Target encoding and end-to-end preparation
# ---------------------------------------------------------------------------


class TestTargetAndPreparation:
    def test_encode_target_maps_positive_label_to_one(self, toy_frame):
        result = encode_target(toy_frame, "attrition", positive_label="Yes")
        assert result["attrition"].tolist() == [1, 0, 0, 1, 0]
        assert pd.api.types.is_integer_dtype(result["attrition"])

    def test_encode_target_is_idempotent(self, toy_frame):
        """Running it twice must not flip an already-encoded target."""
        once = encode_target(toy_frame, "attrition", "Yes")
        twice = encode_target(once, "attrition", "Yes")
        assert twice["attrition"].tolist() == once["attrition"].tolist()

    def test_split_feature_types_separates_by_dtype(self, toy_frame):
        numeric, categorical = split_feature_types(toy_frame, exclude=["attrition"])
        assert set(numeric) == {"age", "income"}
        assert set(categorical) == {"department", "overtime"}

    def test_prepare_dataset_returns_aligned_features_and_target(self, toy_frame):
        X, y = prepare_dataset(
            toy_frame, target="attrition", drop_columns=["income"], positive_label="Yes"
        )
        assert "attrition" not in X.columns
        assert "income" not in X.columns
        assert len(X) == len(y) == len(toy_frame)
        assert set(y.unique()) <= {0, 1}

    def test_prepare_dataset_rejects_dropping_every_feature(self, toy_frame):
        with pytest.raises(ValueError, match="No feature columns"):
            prepare_dataset(
                toy_frame,
                target="attrition",
                drop_columns=["age", "income", "department", "overtime"],
            )
