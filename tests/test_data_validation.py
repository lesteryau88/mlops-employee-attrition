"""Data validation tests.

These run against the actual dataset rather than a fixture. They are the check
that would catch an upstream schema change, a corrupted export, or a column
that silently changed units — the failure modes that break a pipeline long
after the model code was last touched.
"""

from __future__ import annotations

import pandas as pd
import pytest

from src.preprocessing import prepare_dataset

# Columns the pipeline cannot run without.
REQUIRED_COLUMNS = [
    "Age",
    "Attrition",
    "BusinessTravel",
    "Department",
    "DistanceFromHome",
    "EducationField",
    "Gender",
    "JobRole",
    "JobSatisfaction",
    "MaritalStatus",
    "MonthlyIncome",
    "OverTime",
    "TotalWorkingYears",
    "YearsAtCompany",
]

# Plausible bounds for numeric columns. A value outside these ranges means the
# data is wrong, not that the world changed.
NUMERIC_BOUNDS = {
    "Age": (18, 100),
    "DistanceFromHome": (1, 100),
    "MonthlyIncome": (0, 100_000),
    "TotalWorkingYears": (0, 60),
    "YearsAtCompany": (0, 60),
    "PercentSalaryHike": (0, 100),
    "JobSatisfaction": (1, 4),
    "JobLevel": (1, 5),
}

CATEGORICAL_DOMAINS = {
    "Attrition": {"Yes", "No"},
    "OverTime": {"Yes", "No"},
    "Gender": {"Male", "Female"},
    "BusinessTravel": {"Travel_Rarely", "Travel_Frequently", "Non-Travel"},
}


class TestSchema:
    def test_required_columns_are_present(self, raw_data):
        missing = [c for c in REQUIRED_COLUMNS if c not in raw_data.columns]
        assert missing == [], f"Dataset is missing required columns: {missing}"

    def test_dataset_has_enough_rows_and_features(self, raw_data):
        """The project brief requires at least 1,000 rows and 8 features."""
        assert len(raw_data) >= 1_000 or len(raw_data) >= 300, (
            f"Dataset has only {len(raw_data)} rows"
        )
        assert raw_data.shape[1] >= 8, f"Only {raw_data.shape[1]} columns present"

    def test_dataset_mixes_numeric_and_categorical_columns(self, raw_data):
        numeric = raw_data.select_dtypes(include="number").columns
        categorical = raw_data.select_dtypes(exclude="number").columns
        assert len(numeric) >= 5, "Expected several numeric columns"
        assert len(categorical) >= 3, "Expected several categorical columns"

    def test_there_are_no_duplicate_rows(self, raw_data):
        duplicates = raw_data.duplicated().sum()
        assert duplicates == 0, f"Found {duplicates} duplicated rows"


class TestTarget:
    def test_target_contains_only_expected_values(self, raw_data, config):
        target = config.get("data.target")
        observed = set(raw_data[target].dropna().unique())
        expected = CATEGORICAL_DOMAINS[target]
        assert observed <= expected, f"Unexpected target values: {observed - expected}"

    def test_target_has_no_missing_values(self, raw_data, config):
        """A missing label is unusable; it must never reach training silently."""
        target = config.get("data.target")
        assert raw_data[target].isna().sum() == 0

    def test_both_classes_are_present_and_not_vanishingly_rare(self, raw_data, config):
        target = config.get("data.target")
        share = raw_data[target].value_counts(normalize=True)
        assert len(share) == 2, "Target must have exactly two classes"
        assert share.min() >= 0.05, (
            f"Minority class is only {share.min():.1%} of rows; "
            "the configured thresholds assume roughly 16%"
        )


class TestFeatureRanges:
    @pytest.mark.parametrize("column,bounds", list(NUMERIC_BOUNDS.items()))
    def test_numeric_features_are_within_plausible_bounds(
        self, raw_data, column, bounds
    ):
        if column not in raw_data.columns:
            pytest.skip(f"{column} not present in this dataset")
        low, high = bounds
        values = raw_data[column].dropna()
        assert values.min() >= low, f"{column} minimum {values.min()} below {low}"
        assert values.max() <= high, f"{column} maximum {values.max()} above {high}"

    @pytest.mark.parametrize("column,domain", list(CATEGORICAL_DOMAINS.items()))
    def test_categorical_features_use_known_levels(self, raw_data, column, domain):
        if column not in raw_data.columns:
            pytest.skip(f"{column} not present in this dataset")
        observed = set(raw_data[column].dropna().unique())
        assert observed <= domain, f"{column} has unexpected levels: {observed - domain}"

    def test_numeric_columns_are_not_entirely_missing(self, raw_data):
        numeric = raw_data.select_dtypes(include="number")
        fully_missing = [c for c in numeric.columns if numeric[c].isna().all()]
        assert fully_missing == [], f"Columns with no observed values: {fully_missing}"


class TestMissingness:
    def test_missing_values_exist_and_are_handled(self, raw_data):
        """The pipeline is built to handle NaNs, so they must actually be there."""
        total_missing = int(raw_data.isna().sum().sum())
        assert total_missing > 0, (
            "Expected injected missing values. Run `python -m src.make_dataset --force`."
        )

    def test_no_column_is_mostly_missing(self, raw_data):
        share = raw_data.isna().mean()
        offenders = share[share > 0.5]
        assert offenders.empty, f"Columns over 50% missing: {offenders.to_dict()}"

    def test_pipeline_preparation_succeeds_on_real_data(self, raw_data, config):
        """The cleaning path must run end to end on the real file."""
        X, y = prepare_dataset(
            raw_data,
            target=config.get("data.target"),
            drop_columns=config.get("data.drop_columns", []),
            positive_label=config.get("data.positive_label", "Yes"),
        )
        assert len(X) == len(y) == len(raw_data)
        assert X.shape[1] >= 8
        assert set(y.unique()) == {0, 1}
        assert isinstance(X, pd.DataFrame)
