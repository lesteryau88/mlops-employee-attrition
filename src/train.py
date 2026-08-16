"""Train a model, log the run to MLflow, and gate on performance thresholds.

Usage:
    python -m src.train
    python -m src.train --config configs/experiments/03_random_forest.yaml
    python -m src.train --no-gate      # train without failing on low scores

Exit codes:
    0  training succeeded and every configured threshold was met
    1  a threshold was not met (this is what makes the CI job fail loudly)
"""

from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import joblib
import mlflow
import mlflow.sklearn
import pandas as pd
from mlflow.models.signature import infer_signature
from sklearn.model_selection import train_test_split

from src.config import PROJECT_ROOT, Config, load_config, resolve_tracking_uri
from src.evaluate import (
    build_model,
    check_thresholds,
    compute_metrics,
    format_metrics,
    predict_proba_positive,
)
from src.preprocessing import (
    align_columns,
    apply_imputation,
    compute_imputation_values,
    encode_categoricals,
    load_dataset,
    prepare_dataset,
    split_feature_types,
)


# ---------------------------------------------------------------------------
# Provenance helpers
# ---------------------------------------------------------------------------


def get_data_version(data_path: Path) -> dict[str, str]:
    """Describe which version of the data this run used.

    Prefers the hash recorded in the ``.dvc`` pointer file, because that is the
    identifier a teammate would use to retrieve the exact same file. Falls back
    to hashing the file directly when DVC has not been set up yet.
    """
    info: dict[str, str] = {"data_path": str(data_path.relative_to(PROJECT_ROOT))}

    pointer = data_path.with_suffix(data_path.suffix + ".dvc")
    if pointer.exists():
        import yaml

        with pointer.open("r", encoding="utf-8") as handle:
            pointer_data = yaml.safe_load(handle) or {}
        outs = pointer_data.get("outs") or [{}]
        info["data_version"] = str(outs[0].get("md5", "unknown"))
        info["data_version_source"] = "dvc"
        info["data_size_bytes"] = str(outs[0].get("size", "unknown"))
        return info

    digest = hashlib.md5()
    with data_path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    info["data_version"] = digest.hexdigest()
    info["data_version_source"] = "file_md5"
    info["data_size_bytes"] = str(data_path.stat().st_size)
    return info


def get_git_commit() -> str:
    try:
        result = subprocess.run(
            ["git", "rev-parse", "--short", "HEAD"],
            cwd=PROJECT_ROOT,
            capture_output=True,
            text=True,
            timeout=10,
            check=True,
        )
        return result.stdout.strip()
    except (subprocess.SubprocessError, FileNotFoundError, OSError):
        return "unknown"


# ---------------------------------------------------------------------------
# Training
# ---------------------------------------------------------------------------


def build_feature_matrices(
    X_train: pd.DataFrame,
    X_test: pd.DataFrame,
    config: Config,
) -> tuple[pd.DataFrame, pd.DataFrame, dict[str, Any]]:
    """Impute and one-hot encode, fitting only on the training split."""
    imputation_values = compute_imputation_values(
        X_train,
        numeric_strategy=config.get("preprocessing.numeric_impute_strategy"),
        categorical_strategy=config.get("preprocessing.categorical_impute_strategy"),
        fill_value=config.get("preprocessing.categorical_fill_value", "Unknown"),
    )

    X_train = apply_imputation(X_train, imputation_values)
    X_test = apply_imputation(X_test, imputation_values)

    drop_first = bool(config.get("preprocessing.drop_first_dummy", False))
    X_train = encode_categoricals(X_train, drop_first=drop_first)
    X_test = encode_categoricals(X_test, drop_first=drop_first)

    # The test split may be missing a rare category; force identical columns.
    feature_columns = list(X_train.columns)
    X_test = align_columns(X_test, feature_columns)

    artefacts = {
        "imputation_values": imputation_values,
        "feature_columns": feature_columns,
    }
    return X_train, X_test, artefacts


def train(config: Config, gate: bool = True) -> dict[str, Any]:
    random_state = int(config.get("run.random_state", 42))
    target = config.get("data.target")
    data_path = config.path("data.raw_path")

    print("=" * 70)
    print(f"Run: {config.get('run.name')}")
    print(f"Config: {config.source}")
    print("=" * 70)

    raw = load_dataset(data_path)
    print(f"Loaded {raw.shape[0]} rows x {raw.shape[1]} columns from {data_path.name}")
    print(f"Missing cells before preprocessing: {int(raw.isna().sum().sum())}")

    X, y = prepare_dataset(
        raw,
        target=target,
        drop_columns=config.get("data.drop_columns", []),
        positive_label=config.get("data.positive_label", "Yes"),
        feature_subset=config.get("preprocessing.feature_subset", []),
    )
    numeric_cols, categorical_cols = split_feature_types(X)
    print(f"Features: {len(numeric_cols)} numeric, {len(categorical_cols)} categorical")
    print(f"Target balance: {y.value_counts(normalize=True).round(3).to_dict()}")

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=float(config.get("data.test_size", 0.2)),
        random_state=random_state,
        stratify=y if config.get("data.stratify", True) else None,
    )

    X_train, X_test, artefacts = build_feature_matrices(X_train, X_test, config)
    print(f"Design matrix: {X_train.shape[1]} columns after encoding")

    model = build_model(
        model_type=config.get("model.type"),
        params=config.get("model.params", {}),
        scale_numeric=bool(config.get("preprocessing.scale_numeric", True)),
        random_state=random_state,
    )

    model.fit(X_train, y_train)

    y_pred = model.predict(X_test)
    y_score = predict_proba_positive(model, X_test)
    metrics = compute_metrics(y_test, y_pred, y_score)

    train_score = predict_proba_positive(model, X_train)
    train_metrics = compute_metrics(y_train, model.predict(X_train), train_score)
    metrics["train_roc_auc"] = train_metrics.get("roc_auc", float("nan"))

    print("\nTest metrics:")
    print(format_metrics(metrics))

    # -- persistence --------------------------------------------------------

    model_dir = config.path("output.model_dir")
    model_dir.mkdir(parents=True, exist_ok=True)
    model_path = model_dir / config.get("output.model_filename", "model.joblib")

    bundle = {
        "model": model,
        "feature_columns": artefacts["feature_columns"],
        "imputation_values": artefacts["imputation_values"],
        "target": target,
        "config": config.as_dict(),
        "trained_at": datetime.now(timezone.utc).isoformat(),
    }
    joblib.dump(bundle, model_path)
    print(f"\nSaved model bundle to {model_path}")

    metrics_path = config.path("output.metrics_path")
    metrics_path.parent.mkdir(parents=True, exist_ok=True)
    metrics_payload = {
        "run_name": config.get("run.name"),
        "model_type": config.get("model.type"),
        "metrics": metrics,
        "timestamp": bundle["trained_at"],
    }
    metrics_path.write_text(json.dumps(metrics_payload, indent=2), encoding="utf-8")
    print(f"Saved metrics to {metrics_path}")

    # -- MLflow -------------------------------------------------------------

    data_info = get_data_version(data_path)
    _log_to_mlflow(config, model, metrics, data_info, X_train, numeric_cols,
                   categorical_cols, model_path)

    # -- gate ---------------------------------------------------------------

    thresholds = config.get("evaluation.thresholds", {})
    passed, failures = check_thresholds(metrics, thresholds)

    print("\n" + "-" * 70)
    if passed:
        print("PASS: all performance thresholds met.")
    else:
        print("FAIL: performance thresholds not met:")
        for failure in failures:
            print(f"  - {failure}")
    print("-" * 70)

    return {
        "metrics": metrics,
        "passed": passed,
        "failures": failures,
        "model_path": model_path,
        "gate_enforced": gate,
    }


def setup_mlflow(config: Config) -> str:
    """Point MLflow at the project's tracking store and experiment.

    Shared by ``train.py`` and ``compare_experiments.py`` so both always read
    and write the same store, regardless of the directory they run from.
    """
    tracking_uri = resolve_tracking_uri(
        config.get("mlflow.tracking_uri", "file:./mlruns")
    )
    mlflow.set_tracking_uri(tracking_uri)
    mlflow.set_experiment(config.get("mlflow.experiment_name", "default"))
    return tracking_uri


def _log_to_mlflow(
    config: Config,
    model: Any,
    metrics: dict[str, float],
    data_info: dict[str, str],
    X_train: pd.DataFrame,
    numeric_cols: list[str],
    categorical_cols: list[str],
    model_path: Path,
) -> None:
    setup_mlflow(config)

    with mlflow.start_run(run_name=config.get("run.name")) as run:
        # Every setting from the YAML file, flattened to dotted keys.
        params = {
            key: value
            for key, value in config.flatten().items()
            if not key.startswith(("mlflow.", "output."))
        }
        mlflow.log_params(params)

        # Data provenance: which exact file version produced these numbers.
        mlflow.log_params(data_info)
        mlflow.set_tags(
            {
                "git_commit": get_git_commit(),
                "config_file": Path(config.source).name if config.source else "inline",
                "model_type": config.get("model.type"),
                "data_version": data_info["data_version"],
                "n_features": X_train.shape[1],
            }
        )

        mlflow.log_metrics(metrics)
        mlflow.log_metric("n_numeric_features", len(numeric_cols))
        mlflow.log_metric("n_categorical_features", len(categorical_cols))

        # The signature is built explicitly from a float64 view of the training
        # matrix. One-hot encoding produces integer columns, and an integer
        # column in a model signature cannot represent NaN, so MLflow would
        # reject otherwise-valid inference payloads containing missing values.
        example = X_train.head(3).astype("float64")
        signature = infer_signature(example, model.predict(X_train.head(3)))
        mlflow.sklearn.log_model(
            sk_model=model,
            artifact_path="model",
            input_example=example,
            signature=signature,
        )
        if config.source:
            mlflow.log_artifact(str(config.source), artifact_path="config")

        print(f"\nMLflow run logged: {run.info.run_id}")
        print(f"  experiment: {config.get('mlflow.experiment_name')}")
        print(f"  data version: {data_info['data_version']} "
              f"({data_info['data_version_source']})")


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train the attrition model.")
    parser.add_argument("--config", default=None, help="Path to a YAML config file")
    parser.add_argument(
        "--no-gate",
        action="store_true",
        help="Report threshold failures but still exit 0",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    config = load_config(args.config)
    result = train(config, gate=not args.no_gate)

    if not result["passed"] and not args.no_gate:
        print("Exiting with status 1 so the CI pipeline fails.")
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
