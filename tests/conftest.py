"""Shared pytest fixtures.

The data-validation and model tests need real data. They prefer the full
DVC-tracked dataset, and fall back to the small committed sample so the suite
still runs for someone who has just cloned the repo and not yet run
``dvc pull``.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.config import load_config  # noqa: E402


@pytest.fixture(scope="session")
def config():
    """The baseline project configuration."""
    return load_config(PROJECT_ROOT / "configs" / "config.yaml")


@pytest.fixture(scope="session")
def dataset_path(config) -> Path:
    """Path to the best available copy of the dataset."""
    full = config.path("data.raw_path")
    if full.exists():
        return full

    sample = config.path("data.sample_path")
    if sample.exists():
        return sample

    pytest.skip(
        "No dataset available. Run `dvc pull` or `python -m src.make_dataset`."
    )


@pytest.fixture(scope="session")
def raw_data(dataset_path) -> pd.DataFrame:
    """The dataset as loaded from disk, before any preprocessing."""
    return pd.read_csv(dataset_path)


@pytest.fixture
def toy_frame() -> pd.DataFrame:
    """A small hand-built frame with known missing values and known dtypes.

    Written by hand rather than sampled, so every assertion in the unit tests
    can name the exact value it expects.
    """
    return pd.DataFrame(
        {
            "age": [25, 35, np.nan, 45, 55],
            "income": [1000.0, 2000.0, 3000.0, np.nan, 5000.0],
            "department": ["Sales", "R&D", "Sales", None, "HR"],
            "overtime": ["Yes", "No", "No", "Yes", "No"],
            "attrition": ["Yes", "No", "No", "Yes", "No"],
        }
    )


@pytest.fixture
def separable_data() -> tuple[pd.DataFrame, pd.Series]:
    """A synthetic dataset a competent classifier must be able to learn.

    Two informative numeric features plus one categorical column, with enough
    signal that failing to reach the accuracy floor in the model tests points
    at a real bug rather than at an unlucky split.
    """
    rng = np.random.default_rng(0)
    n = 400
    label = rng.integers(0, 2, size=n)
    frame = pd.DataFrame(
        {
            "feature_a": label * 3.0 + rng.normal(0, 1.0, size=n),
            "feature_b": label * -2.0 + rng.normal(0, 1.0, size=n),
            "noise": rng.normal(0, 1.0, size=n),
            "group": np.where(label == 1, "high", "low"),
        }
    )
    return frame, pd.Series(label, name="target")
