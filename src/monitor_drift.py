"""Detect data drift between a reference window and simulated production data.

The reference distribution is the slice of the dataset the model was trained
on. The "production" slice stands in for records arriving after deployment; a
scenario is applied to it so drift is present and explainable rather than
accidental.

Usage:
    python -m src.monitor_drift
    python -m src.monitor_drift --scenario severe
    python -m src.monitor_drift --scenario none        # expected: no drift
    python -m src.monitor_drift --threshold 0.5 --no-fail

Exit codes:
    0  the share of drifted features is at or below the threshold
    1  the threshold was exceeded (or Evidently could not produce a report)
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from evidently import Report
from evidently.presets import DataDriftPreset

from src.config import PROJECT_ROOT, Config, load_config
from src.preprocessing import drop_unused_columns, load_dataset

SCENARIOS = ("none", "realistic", "severe")


# ---------------------------------------------------------------------------
# Building the production slice
# ---------------------------------------------------------------------------


def split_reference_current(
    df: pd.DataFrame, reference_fraction: float, seed: int
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Split into a reference window and a later "production" window."""
    if not 0.0 < reference_fraction < 1.0:
        raise ValueError(
            f"reference_fraction must be strictly between 0 and 1, got {reference_fraction}"
        )
    shuffled = df.sample(frac=1.0, random_state=seed).reset_index(drop=True)
    cut = int(len(shuffled) * reference_fraction)
    return shuffled.iloc[:cut].copy(), shuffled.iloc[cut:].copy()


def apply_drift_scenario(
    df: pd.DataFrame, scenario: str, seed: int, intensity: float = 1.0
) -> pd.DataFrame:
    """Return a copy of ``df`` with a named drift pattern applied.

    Each shift below corresponds to a business event you could actually name in
    a postmortem, which is what makes the drift report interpretable:

    - ``MonthlyIncome``  : a compensation band adjustment
    - ``DistanceFromHome``: a return-to-office policy widening the commute
    - ``OverTime``       : a hiring freeze pushing more staff into overtime
    - ``Age``            : a shift in the hiring mix toward experienced staff
    - ``BusinessTravel`` : travel budget cuts
    """
    if scenario not in SCENARIOS:
        raise ValueError(f"Unknown scenario '{scenario}'. Expected one of {list(SCENARIOS)}")

    result = df.copy()
    if scenario == "none":
        return result

    rng = np.random.default_rng(seed)
    factor = intensity if scenario == "realistic" else intensity * 2.2

    if "MonthlyIncome" in result.columns:
        multiplier = 1.0 + 0.18 * factor
        noise = rng.normal(1.0, 0.05, size=len(result))
        result["MonthlyIncome"] = (result["MonthlyIncome"] * multiplier * noise).round()

    if "DistanceFromHome" in result.columns:
        added = rng.poisson(lam=4.0 * factor, size=len(result))
        result["DistanceFromHome"] = np.clip(result["DistanceFromHome"] + added, 1, 60)

    if "Age" in result.columns:
        shift = rng.normal(3.5 * factor, 2.0, size=len(result))
        result["Age"] = np.clip((result["Age"] + shift).round(), 18, 65).astype(int)

    if "OverTime" in result.columns:
        share = min(0.35 * factor, 0.9)
        is_no = result["OverTime"] == "No"
        flip = is_no & (rng.random(len(result)) < share)
        result.loc[flip, "OverTime"] = "Yes"

    if "BusinessTravel" in result.columns:
        share = min(0.4 * factor, 0.9)
        travels = result["BusinessTravel"] == "Travel_Frequently"
        flip = travels & (rng.random(len(result)) < share)
        result.loc[flip, "BusinessTravel"] = "Travel_Rarely"

    if scenario == "severe" and "YearsAtCompany" in result.columns:
        result["YearsAtCompany"] = np.clip(
            result["YearsAtCompany"] - rng.poisson(2.5, size=len(result)), 0, None
        )

    return result


# ---------------------------------------------------------------------------
# Running Evidently
# ---------------------------------------------------------------------------


def run_drift_report(
    reference: pd.DataFrame, current: pd.DataFrame, drift_share: float
) -> tuple[Any, dict[str, Any]]:
    """Run Evidently's data-drift preset and flatten the result.

    Returns the Evidently snapshot (needed to save HTML) alongside a plain dict
    of per-column outcomes that is easy to assert on and to serialise.
    """
    report = Report(metrics=[DataDriftPreset(drift_share=drift_share)], include_tests=True)
    snapshot = report.run(current_data=current, reference_data=reference)
    payload = snapshot.dict()

    # The metrics list carries the drift score and the statistical test used;
    # the tests list carries the pass/fail verdict per column. Join on column.
    scores: dict[str, dict[str, Any]] = {}
    overall = {"drifted_count": 0, "drift_share": 0.0}

    for metric in payload.get("metrics", []):
        config = metric.get("config", {})
        column = config.get("column")
        if column is None:
            value = metric.get("value")
            if isinstance(value, dict):
                overall["drifted_count"] = int(value.get("count", 0))
                overall["drift_share"] = float(value.get("share", 0.0))
            continue
        scores[column] = {
            "column": column,
            "method": config.get("method", "unknown"),
            "score": float(metric.get("value", float("nan"))),
            "threshold": config.get("threshold"),
            "drifted": False,
        }

    for test in payload.get("tests", []):
        column = test.get("metric_config", {}).get("params", {}).get("column")
        if column is None or column not in scores:
            continue
        # Evidently marks a per-column drift test as FAIL when drift is found.
        scores[column]["drifted"] = "FAIL" in str(test.get("status", ""))

    summary = {
        "n_columns": len(scores),
        "drifted_count": overall["drifted_count"],
        "drift_share": overall["drift_share"],
        "columns": sorted(scores.values(), key=lambda item: item["score"]),
    }
    return snapshot, summary


def print_summary(summary: dict[str, Any], threshold: float) -> None:
    drifted = [c for c in summary["columns"] if c["drifted"]]
    stable = [c for c in summary["columns"] if not c["drifted"]]

    print("=" * 78)
    print("DRIFT SUMMARY")
    print("=" * 78)
    print(f"Columns analysed : {summary['n_columns']}")
    print(f"Columns drifted  : {summary['drifted_count']}")
    print(f"Drift share      : {summary['drift_share']:.3f} (threshold {threshold:.3f})")
    print()

    if drifted:
        print(f"Drifted features ({len(drifted)}):")
        width = max(len(c["column"]) for c in drifted)
        for column in drifted:
            print(
                f"  {column['column']:<{width}}  score={column['score']:.2e}  "
                f"test={column['method']}"
            )
    else:
        print("No features drifted.")

    print()
    print(f"Stable features  : {len(stable)}")
    if stable:
        print("  " + ", ".join(c["column"] for c in stable))
    print()


# ---------------------------------------------------------------------------
# Does the drift actually matter?
# ---------------------------------------------------------------------------


def measure_performance_impact(
    model_path: Path,
    reference: pd.DataFrame,
    current: pd.DataFrame,
    target: str,
    positive_label: str,
) -> dict[str, float] | None:
    """Score the deployed model on both windows and report the gap.

    Drift detection answers "did the inputs change?". This answers the question
    that actually drives the retrain decision: "did the change cost us
    anything?". Returns ``None`` when no trained model is on disk.
    """
    if not model_path.exists():
        return None

    import joblib

    from src.evaluate import compute_metrics, predict_proba_positive
    from src.preprocessing import (
        align_columns,
        apply_imputation,
        encode_categoricals,
        encode_target,
    )

    bundle = joblib.load(model_path)
    model = bundle["model"]
    feature_columns = bundle["feature_columns"]
    imputation_values = bundle["imputation_values"]

    def score(frame: pd.DataFrame) -> dict[str, float]:
        labelled = encode_target(frame, target, positive_label)
        y = labelled[target]
        X = labelled.drop(columns=[target])
        X = align_columns(
            encode_categoricals(apply_imputation(X, imputation_values)), feature_columns
        )
        return compute_metrics(y, model.predict(X), predict_proba_positive(model, X))

    reference_metrics = score(reference)
    current_metrics = score(current)

    return {
        "reference_roc_auc": reference_metrics["roc_auc"],
        "current_roc_auc": current_metrics["roc_auc"],
        "roc_auc_delta": current_metrics["roc_auc"] - reference_metrics["roc_auc"],
        "reference_f1": reference_metrics["f1"],
        "current_f1": current_metrics["f1"],
        "f1_delta": current_metrics["f1"] - reference_metrics["f1"],
        "reference_recall": reference_metrics["recall"],
        "current_recall": current_metrics["recall"],
        "recall_delta": current_metrics["recall"] - reference_metrics["recall"],
        "reference_precision": reference_metrics["precision"],
        "current_precision": current_metrics["precision"],
        "precision_delta": current_metrics["precision"] - reference_metrics["precision"],
    }


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Monitor feature drift.")
    parser.add_argument("--config", default=None, help="Path to a YAML config file")
    parser.add_argument("--scenario", choices=SCENARIOS, default=None)
    parser.add_argument("--threshold", type=float, default=None, help="Max drift share")
    parser.add_argument(
        "--no-fail",
        action="store_true",
        help="Report drift but always exit 0 (used by the CI monitoring job)",
    )
    parser.add_argument(
        "--skip-impact",
        action="store_true",
        help="Skip scoring the saved model on both windows",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    config = load_config(args.config)

    scenario = args.scenario or config.get("drift.scenario", "realistic")
    threshold = (
        args.threshold
        if args.threshold is not None
        else float(config.get("drift.drift_share_threshold", 0.3))
    )
    seed = int(config.get("drift.seed", 7))
    target = config.get("data.target")

    raw = load_dataset(config.path("data.raw_path"))
    # The target stays in the frame so the model-impact check can use it, but it
    # is excluded from drift detection: this monitors feature drift, and in
    # production the label would not be available yet anyway.
    frame = drop_unused_columns(raw, config.get("data.drop_columns", []))

    reference, current = split_reference_current(
        frame, float(config.get("drift.reference_fraction", 0.6)), seed
    )
    current = apply_drift_scenario(current, scenario, seed)

    print(f"Scenario         : {scenario}")
    print(f"Reference rows   : {len(reference)}")
    print(f"Production rows  : {len(current)}")
    print()

    snapshot, summary = run_drift_report(
        reference.drop(columns=[target]),
        current.drop(columns=[target]),
        drift_share=threshold,
    )
    summary["scenario"] = scenario
    summary["threshold"] = threshold
    summary["reference_rows"] = len(reference)
    summary["current_rows"] = len(current)

    print_summary(summary, threshold)

    if not args.skip_impact:
        model_path = config.path("output.model_dir") / config.get(
            "output.model_filename", "model.joblib"
        )
        impact = measure_performance_impact(
            model_path,
            reference,
            current,
            target,
            config.get("data.positive_label", "Yes"),
        )
        if impact is None:
            print("No trained model found; skipping the performance-impact check.")
            print("Run `python -m src.train` first to enable it.\n")
        else:
            summary["performance_impact"] = impact
            print("PERFORMANCE IMPACT (deployed model scored on both windows)")
            print(
                f"  ROC AUC : {impact['reference_roc_auc']:.4f} -> "
                f"{impact['current_roc_auc']:.4f}  ({impact['roc_auc_delta']:+.4f})"
            )
            print(
                f"  F1      : {impact['reference_f1']:.4f} -> "
                f"{impact['current_f1']:.4f}  ({impact['f1_delta']:+.4f})"
            )
            print(
                f"  Recall  : {impact['reference_recall']:.4f} -> "
                f"{impact['current_recall']:.4f}  ({impact['recall_delta']:+.4f})"
            )
            print(
                f"  Precision: {impact['reference_precision']:.4f} -> "
                f"{impact['current_precision']:.4f}  ({impact['precision_delta']:+.4f})"
            )
            print()
            print(
                "  Note: the reference window overlaps the model's training rows,\n"
                "  so its absolute scores are optimistic. The deltas are the signal."
            )
            print()

    report_path = config.path("drift.report_path")
    report_path.parent.mkdir(parents=True, exist_ok=True)
    snapshot.save_html(str(report_path))
    print(f"HTML report saved to {report_path.relative_to(PROJECT_ROOT)}")

    summary_path = config.path("drift.summary_path")
    summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"JSON summary saved to {summary_path.relative_to(PROJECT_ROOT)}")

    exceeded = summary["drift_share"] > threshold
    print()
    if exceeded:
        print(
            f"ALERT: drift share {summary['drift_share']:.3f} exceeds the "
            f"threshold of {threshold:.3f}."
        )
        if args.no_fail:
            print("--no-fail set, exiting 0 anyway.")
            return 0
        return 1

    print(f"OK: drift share {summary['drift_share']:.3f} is within threshold.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
