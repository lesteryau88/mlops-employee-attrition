#!/usr/bin/env bash
# Run every experiment config plus the baseline, then rank the results.
#
#   bash run_experiments.sh
#
# Roughly one minute end to end. Afterwards, browse the runs with:
#   mlflow ui

set -euo pipefail

cd "$(dirname "$0")"

if [ ! -f data/raw/employee_attrition.csv ]; then
  echo "Raw data not found. Building it..."
  python -m src.make_dataset
fi

# The baseline is deliberately last, so that when the sweep finishes
# models/model.joblib corresponds to configs/config.yaml -- which is the model
# MONITORING.md's performance-impact figures were produced against.
CONFIGS=(
  "configs/experiments/01_logreg_weak_regularisation.yaml"
  "configs/experiments/02_logreg_strong_regularisation.yaml"
  "configs/experiments/03_random_forest.yaml"
  "configs/experiments/04_gradient_boosting.yaml"
  "configs/experiments/05_reduced_feature_set.yaml"
  "configs/config.yaml"
)

for config in "${CONFIGS[@]}"; do
  echo ""
  echo "########################################################################"
  echo "# $config"
  echo "########################################################################"
  # --no-gate so one weak experiment cannot abort the whole sweep; the gate is
  # enforced in CI against the baseline config instead.
  python -m src.train --config "$config" --no-gate
done

echo ""
echo "########################################################################"
echo "# Comparing runs"
echo "########################################################################"
python -m src.compare_experiments
