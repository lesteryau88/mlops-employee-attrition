"""Build the raw dataset that DVC tracks.

The source file (IBM HR Analytics Employee Attrition) is fully clean, so this
script injects missing values into a handful of columns. The injection is
seeded, so re-running it reproduces the same file byte for byte and therefore
the same DVC hash.

Usage:
    python -m src.make_dataset
    python -m src.make_dataset --config configs/config.yaml --force
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from src.config import Config, load_config


def download_source(url: str) -> pd.DataFrame:
    print(f"Downloading source data from {url}")
    frame = pd.read_csv(url)
    print(f"  received {frame.shape[0]} rows x {frame.shape[1]} columns")
    return frame


def inject_missing_values(
    df: pd.DataFrame, columns: list[str], fraction: float, seed: int
) -> pd.DataFrame:
    """Blank out ``fraction`` of the values in each of ``columns``.

    Returns a new DataFrame; the input is left untouched.
    """
    if not 0.0 <= fraction < 1.0:
        raise ValueError(f"fraction must be in [0, 1), got {fraction}")

    rng = np.random.default_rng(seed)
    result = df.copy()

    for column in columns:
        if column not in result.columns:
            print(f"  warning: column '{column}' not present, skipping")
            continue
        n_missing = int(round(len(result) * fraction))
        if n_missing == 0:
            continue
        # replace=False guarantees exactly n_missing distinct positions.
        positions = rng.choice(len(result), size=n_missing, replace=False)
        result.iloc[positions, result.columns.get_loc(column)] = np.nan
        print(f"  {column}: {n_missing} values set to NaN")

    return result


def write_sample(df: pd.DataFrame, path: Path, n_rows: int, seed: int) -> None:
    """Write a small committed sample so the test suite runs without `dvc pull`."""
    n_rows = min(n_rows, len(df))
    sample = df.sample(n=n_rows, random_state=seed).sort_index()
    path.parent.mkdir(parents=True, exist_ok=True)
    sample.to_csv(path, index=False)
    print(f"Wrote {len(sample)}-row sample to {path}")


def build(config: Config, force: bool = False) -> Path:
    raw_path = config.path("data.raw_path")

    if raw_path.exists() and not force:
        print(f"{raw_path} already exists. Use --force to rebuild.")
        return raw_path

    frame = download_source(config.get("data.source_url"))

    drop_columns = config.get("data.drop_columns", [])
    constant = [c for c in frame.columns if frame[c].nunique(dropna=False) <= 1]
    if constant:
        print(f"Constant columns detected in source: {constant}")

    injection = config.get("data.missing_value_injection", {})
    if injection.get("enabled", False):
        print("Injecting missing values")
        frame = inject_missing_values(
            frame,
            columns=injection.get("columns", []),
            fraction=float(injection.get("fraction", 0.05)),
            seed=int(injection.get("seed", 42)),
        )

    raw_path.parent.mkdir(parents=True, exist_ok=True)
    frame.to_csv(raw_path, index=False)
    print(f"Wrote {frame.shape[0]} rows x {frame.shape[1]} columns to {raw_path}")
    print(f"Total missing cells: {int(frame.isna().sum().sum())}")
    print(f"Columns dropped downstream by config: {drop_columns}")

    write_sample(
        frame,
        config.path("data.sample_path"),
        int(config.get("data.sample_rows", 400)),
        int(config.get("run.random_state", 42)),
    )
    return raw_path


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Build the raw dataset.")
    parser.add_argument("--config", default=None, help="Path to a YAML config file")
    parser.add_argument(
        "--force", action="store_true", help="Rebuild even if the file exists"
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    config = load_config(args.config)
    build(config, force=args.force)
    return 0


if __name__ == "__main__":
    sys.exit(main())
