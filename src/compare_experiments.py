"""Query the MLflow tracking store and identify the best run.

This is the script that turns a pile of runs into a decision. It uses
``mlflow.search_runs()`` rather than the UI, so the same logic can run in CI or
feed a promotion step later.

Usage:
    python -m src.compare_experiments
    python -m src.compare_experiments --metric f1 --top 3
    python -m src.compare_experiments --export reports/experiment_comparison.csv
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import mlflow
import pandas as pd

from src.config import Config, load_config, resolve_tracking_uri

# Columns that make the comparison table readable; anything else is noise.
DISPLAY_METRICS = ["roc_auc", "average_precision", "f1", "precision", "recall", "accuracy"]
DISPLAY_PARAMS = ["model.type", "run.name"]


def fetch_runs(config: Config) -> pd.DataFrame:
    """Return every finished run in the configured experiment."""
    # Only the tracking URI is set here, not the experiment: set_experiment()
    # would create a missing experiment, hiding the "you have not run any
    # experiments yet" error below behind an empty result set.
    mlflow.set_tracking_uri(
        resolve_tracking_uri(config.get("mlflow.tracking_uri", "file:./mlruns"))
    )
    experiment_name = config.get("mlflow.experiment_name", "default")
    experiment = mlflow.get_experiment_by_name(experiment_name)

    if experiment is None:
        raise RuntimeError(
            f"No MLflow experiment named '{experiment_name}'. "
            "Run `bash run_experiments.sh` first."
        )

    runs = mlflow.search_runs(
        experiment_ids=[experiment.experiment_id],
        filter_string="attributes.status = 'FINISHED'",
        order_by=["attributes.start_time DESC"],
    )
    return runs


def build_comparison_table(runs: pd.DataFrame, metric: str) -> pd.DataFrame:
    """Reduce the raw search_runs frame to a tidy, sorted comparison table."""
    metric_column = f"metrics.{metric}"
    if metric_column not in runs.columns:
        available = sorted(
            c.removeprefix("metrics.") for c in runs.columns if c.startswith("metrics.")
        )
        raise KeyError(f"Metric '{metric}' was not logged. Available: {available}")

    columns = {"run_id": "run_id"}
    for param in DISPLAY_PARAMS:
        if f"params.{param}" in runs.columns:
            columns[f"params.{param}"] = param.split(".")[-1]
    for name in DISPLAY_METRICS:
        if f"metrics.{name}" in runs.columns:
            columns[f"metrics.{name}"] = name
    if "params.data_version" in runs.columns:
        columns["params.data_version"] = "data_version"

    table = runs[list(columns)].rename(columns=columns).copy()
    table["run_id"] = table["run_id"].str.slice(0, 8)
    if "data_version" in table.columns:
        table["data_version"] = table["data_version"].astype(str).str.slice(0, 8)

    return table.sort_values(metric, ascending=False).reset_index(drop=True)


def summarise(table: pd.DataFrame, metric: str, top: int) -> str:
    lines: list[str] = []
    numeric = table.select_dtypes("number").columns
    formatted = table.copy()
    for column in numeric:
        formatted[column] = formatted[column].map(lambda v: f"{v:.4f}")

    lines.append(f"All runs, ranked by {metric} (n={len(table)}):")
    lines.append(formatted.head(top).to_string(index=False))

    best = table.iloc[0]
    lines.append("")
    lines.append(f"Best run: {best.get('name', best['run_id'])}")
    lines.append(f"  run_id       : {best['run_id']}")
    lines.append(f"  model type   : {best.get('type', 'n/a')}")
    lines.append(f"  {metric:<13}: {best[metric]:.4f}")

    if len(table) > 1:
        runner_up = table.iloc[1]
        delta = best[metric] - runner_up[metric]
        lines.append(
            f"  margin over runner-up ({runner_up.get('name', runner_up['run_id'])}): "
            f"{delta:+.4f}"
        )

    spread = table[metric].max() - table[metric].min()
    lines.append(f"  spread across all runs: {spread:.4f}")
    return "\n".join(lines)


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Compare MLflow runs.")
    parser.add_argument("--config", default=None, help="Path to a YAML config file")
    parser.add_argument("--metric", default=None, help="Metric to rank by")
    parser.add_argument("--top", type=int, default=10, help="Rows to display")
    parser.add_argument(
        "--export",
        default="reports/experiment_comparison.csv",
        help="Where to write the comparison table (use 'none' to skip)",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    config = load_config(args.config)
    metric = args.metric or config.get("evaluation.primary_metric", "roc_auc")

    runs = fetch_runs(config)
    if runs.empty:
        print("No finished runs found. Run `bash run_experiments.sh` first.")
        return 1

    table = build_comparison_table(runs, metric)

    print("=" * 78)
    print(f"MLflow experiment: {config.get('mlflow.experiment_name')}")
    print("=" * 78)
    print(summarise(table, metric, args.top))

    if args.export and args.export.lower() != "none":
        export_path = Path(args.export)
        if not export_path.is_absolute():
            from src.config import PROJECT_ROOT

            export_path = PROJECT_ROOT / export_path
        export_path.parent.mkdir(parents=True, exist_ok=True)
        table.to_csv(export_path, index=False)

        markdown_path = export_path.with_suffix(".md")
        markdown_path.write_text(
            f"# Experiment comparison\n\nRanked by `{metric}`. "
            f"Generated by `src/compare_experiments.py`.\n\n"
            + table.to_markdown(index=False)
            + "\n",
            encoding="utf-8",
        )
        print(f"\nWrote {export_path}")
        print(f"Wrote {markdown_path}")

    return 0


if __name__ == "__main__":
    sys.exit(main())
