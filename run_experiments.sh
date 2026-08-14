#!/usr/bin/env bash
# Run the baseline plus every experiment config, then rank the results.
#
#   bash run_experiments.sh
#
# Roughly one minute end to end. Afterwards, browse the runs with:
#   mlflow ui --backend-store-uri sqlite:///mlflow.db

set -euo pipefail

cd "$(dirname "$0")"

if [ ! -f data/raw/employee_attrition.csv ]; then
  echo "Raw data not found. Building it..."
  python -m src.make_dataset
fi

CONFIGS=(
  "configs/config.yaml"
  "configs/experiments/01_logreg_weak_regularisation.yaml"
  "configs/experiments/02_logreg_strong_regularisation.yaml"
  "configs/experiments/03_random_forest.yaml"
  "configs/experiments/04_gradient_boosting.yaml"
  "configs/experiments/05_reduced_feature_set.yaml"
)

for config in "${CONFIGS[@]}"; do
  echo ""
  echo "########################################################################"
  echo "# $config"
  echo "########################################################################"
  # --no-gate so one weak experiment does not abort the whole sweep; the gate
  # is enforced in CI against the baseline config instead.
  python -m src.train --config "$config" --no-gate
done

echo ""
echo "########################################################################"
echo "# Comparing runs"
echo "########################################################################"
python -m src.compare_experiments

# Retrain the baseline last so models/model.joblib matches configs/config.yaml,
# which is what MONITORING.md's performance-impact figures were produced with.
echo ""
echo "Restoring the baseline model as models/model.joblib"
python -m src.train --config configs/config.yaml --no-gate > /dev/null
