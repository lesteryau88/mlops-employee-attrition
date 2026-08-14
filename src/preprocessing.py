"""Data preprocessing.

Design rule for this module: every public function is *pure*. It takes a
DataFrame, returns a new DataFrame, and never mutates its input. That property
is what makes the unit tests in ``tests/test_preprocessing.py`` meaningful, and
it is what keeps training and inference from quietly diverging.

Imputation is split into a fit step (:func:`compute_imputation_values`) and a
transform step (:func:`apply_imputation`) so that statistics are learned on the
training split only and then reused verbatim on the test split. Doing it any
other way leaks information from the test set into training.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Iterable, Sequence

import numpy as np
import pandas as pd

NUMERIC_STRATEGIES = ("median", "mean", "zero")
CATEGORICAL_STRATEGIES = ("most_frequent", "constant")


# ---------------------------------------------------------------------------
# Loading
# ---------------------------------------------------------------------------


def load_dataset(path: str | Path) -> pd.DataFrame:
    """Read a CSV from disk with a clear error when it is missing."""
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(
            f"Dataset not found at {path}. Run `dvc pull` or "
            f"`python -m src.make_dataset` to create it."
        )
    frame = pd.read_csv(path)
    if frame.empty:
        raise ValueError(f"Dataset at {path} contains no rows")
    return frame


# ---------------------------------------------------------------------------
# Column handling
# ---------------------------------------------------------------------------


def drop_unused_columns(df: pd.DataFrame, columns: Iterable[str]) -> pd.DataFrame:
    """Return a copy of ``df`` without ``columns``; unknown names are ignored."""
    _require_dataframe(df)
    present = [column for column in columns if column in df.columns]
    return df.drop(columns=present).copy()


def split_feature_types(
    df: pd.DataFrame, exclude: Sequence[str] = ()
) -> tuple[list[str], list[str]]:
    """Split columns into ``(numeric, categorical)``, skipping ``exclude``."""
    _require_dataframe(df)
    features = [column for column in df.columns if column not in set(exclude)]
    numeric = [c for c in features if pd.api.types.is_numeric_dtype(df[c])]
    categorical = [c for c in features if c not in numeric]
    return numeric, categorical


def encode_target(
    df: pd.DataFrame, target: str, positive_label: Any = "Yes"
) -> pd.DataFrame:
    """Map the target column to integers, with ``positive_label`` becoming 1.

    Already-binary numeric targets are passed through untouched, which keeps
    the function idempotent — a handy property when it is called twice by
    mistake in a notebook.
    """
    _require_dataframe(df)
    if target not in df.columns:
        raise ValueError(
            f"Target column '{target}' not found. Available: {list(df.columns)}"
        )

    result = df.copy()
    column = result[target]

    if pd.api.types.is_numeric_dtype(column):
        unique = set(pd.unique(column.dropna()))
        if not unique.issubset({0, 1}):
            raise ValueError(
                f"Numeric target '{target}' must be binary 0/1, found {sorted(unique)}"
            )
        result[target] = column.astype(int)
        return result

    result[target] = (column == positive_label).astype(int)
    if result[target].nunique() < 2:
        raise ValueError(
            f"Encoding target '{target}' with positive_label='{positive_label}' "
            "produced a single class; check the label spelling."
        )
    return result


# ---------------------------------------------------------------------------
# Missing values
# ---------------------------------------------------------------------------


def compute_imputation_values(
    df: pd.DataFrame,
    numeric_strategy: str = "median",
    categorical_strategy: str = "most_frequent",
    fill_value: str = "Unknown",
) -> dict[str, Any]:
    """Learn a per-column fill value. This is the *fit* half of imputation."""
    _require_dataframe(df)
    _validate_strategy(numeric_strategy, NUMERIC_STRATEGIES, "numeric_strategy")
    _validate_strategy(
        categorical_strategy, CATEGORICAL_STRATEGIES, "categorical_strategy"
    )

    numeric, categorical = split_feature_types(df)
    values: dict[str, Any] = {}

    for column in numeric:
        if df[column].notna().sum() == 0:
            # No observed values to summarise; fall back to zero rather than
            # letting NaN propagate into the model matrix.
            values[column] = 0.0
            continue
        if numeric_strategy == "median":
            value = df[column].median()
        elif numeric_strategy == "mean":
            value = df[column].mean()
        else:
            value = 0.0
        # An all-NaN column has no median; fall back to zero rather than
        # propagating NaN into the model matrix.
        values[column] = 0.0 if pd.isna(value) else float(value)

    for column in categorical:
        if categorical_strategy == "constant":
            values[column] = fill_value
        else:
            modes = df[column].mode(dropna=True)
            values[column] = fill_value if modes.empty else modes.iloc[0]

    return values


def apply_imputation(df: pd.DataFrame, values: dict[str, Any]) -> pd.DataFrame:
    """Fill missing values using a mapping from :func:`compute_imputation_values`."""
    _require_dataframe(df)
    if not isinstance(values, dict):
        raise TypeError("values must be a dict of column -> fill value")

    result = df.copy()
    for column, fill in values.items():
        if column not in result.columns:
            continue
        if isinstance(result[column].dtype, pd.CategoricalDtype):
            result[column] = result[column].cat.add_categories([fill])
        result[column] = result[column].fillna(fill)
    return result


def impute_missing(
    df: pd.DataFrame,
    numeric_strategy: str = "median",
    categorical_strategy: str = "most_frequent",
    fill_value: str = "Unknown",
) -> pd.DataFrame:
    """Fit and apply imputation in one call, for single-frame use cases."""
    values = compute_imputation_values(
        df, numeric_strategy, categorical_strategy, fill_value
    )
    return apply_imputation(df, values)


# ---------------------------------------------------------------------------
# Categorical encoding
# ---------------------------------------------------------------------------


def encode_categoricals(
    df: pd.DataFrame,
    columns: Sequence[str] | None = None,
    drop_first: bool = False,
) -> pd.DataFrame:
    """One-hot encode ``columns`` (default: every non-numeric column)."""
    _require_dataframe(df)

    if columns is None:
        _, columns = split_feature_types(df)
    else:
        missing = [c for c in columns if c not in df.columns]
        if missing:
            raise ValueError(f"Cannot encode columns that are absent: {missing}")

    if not list(columns):
        return df.copy()

    encoded = pd.get_dummies(
        df, columns=list(columns), drop_first=drop_first, dtype=np.int64
    )
    return encoded


def align_columns(df: pd.DataFrame, reference_columns: Sequence[str]) -> pd.DataFrame:
    """Force ``df`` to have exactly ``reference_columns``, in that order.

    One-hot encoding a test split independently can produce a different column
    set than the training split (a rare category may be absent). This function
    adds the missing indicator columns as zeros and drops unseen ones, so the
    model always receives the matrix shape it was fitted on.
    """
    _require_dataframe(df)
    result = df.copy()
    for column in reference_columns:
        if column not in result.columns:
            result[column] = 0
    return result[list(reference_columns)]


# ---------------------------------------------------------------------------
# End-to-end preparation
# ---------------------------------------------------------------------------


def select_features(
    df: pd.DataFrame, target: str, feature_subset: Sequence[str] | None = None
) -> pd.DataFrame:
    """Keep ``feature_subset`` plus the target; an empty subset keeps everything."""
    _require_dataframe(df)
    if not feature_subset:
        return df.copy()

    missing = [c for c in feature_subset if c not in df.columns]
    if missing:
        raise ValueError(f"feature_subset references unknown columns: {missing}")

    keep = list(feature_subset)
    if target in df.columns and target not in keep:
        keep.append(target)
    return df[keep].copy()


def prepare_dataset(
    df: pd.DataFrame,
    target: str,
    drop_columns: Sequence[str] = (),
    positive_label: Any = "Yes",
    feature_subset: Sequence[str] | None = None,
) -> tuple[pd.DataFrame, pd.Series]:
    """Run the cleaning steps that happen *before* the train/test split.

    Only operations that cannot leak information are done here: dropping dead
    columns, restricting the feature set, and encoding the target. Imputation
    and one-hot encoding happen after the split, in ``src/train.py``.
    """
    cleaned = drop_unused_columns(df, drop_columns)
    cleaned = select_features(cleaned, target, feature_subset)
    cleaned = encode_target(cleaned, target, positive_label)

    y = cleaned[target].copy()
    X = cleaned.drop(columns=[target]).copy()
    if X.empty or X.shape[1] == 0:
        raise ValueError("No feature columns remain after preprocessing")
    return X, y


# ---------------------------------------------------------------------------
# Internal helpers
# ---------------------------------------------------------------------------


def _require_dataframe(df: Any) -> None:
    if not isinstance(df, pd.DataFrame):
        raise TypeError(f"Expected a pandas DataFrame, got {type(df).__name__}")
    if df.shape[1] == 0:
        raise ValueError("DataFrame has no columns")


def _validate_strategy(value: str, allowed: Sequence[str], name: str) -> None:
    if value not in allowed:
        raise ValueError(f"Unknown {name}: '{value}'. Expected one of {list(allowed)}")
