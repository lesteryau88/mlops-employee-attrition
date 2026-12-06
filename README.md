# Employee Attrition — End-to-End MLOps Pipeline

A production-shaped MLOps pipeline built around a deliberately simple model. The
classifier predicts whether an employee will leave the company; the point of the
project is everything around it — data versioning, experiment tracking, testing,
CI/CD, and drift monitoring.

[![MLOps Pipeline](https://github.com/lesteryau88/mlops-employee-attrition/actions/workflows/ci.yml/badge.svg)](https://github.com/lesteryau88/mlops-employee-attrition/actions/workflows/ci.yml)

---

## The dataset

**IBM HR Analytics Employee Attrition** — a synthetic HR dataset created by IBM
data scientists, retrieved from IBM's own public repository
([`IBM/employee-attrition-aif360`](https://github.com/IBM/employee-attrition-aif360)).

| Property       | Value                                             |
| -------------- | ------------------------------------------------- |
| Rows           | 1,470                                             |
| Columns        | 35 (26 numeric, 9 categorical)                    |
| Task           | Binary classification                             |
| Target         | `Attrition` (Yes / No)                            |
| Class balance  | 16.1% positive                                    |
| Missing values | 590 cells across 5 columns (injected — see below) |

**Prediction task:** given an employee's role, tenure, compensation, satisfaction
scores, and commute, predict whether they will leave. The business use is
producing a ranked retention-risk list for HR.

**On the missing values.** The source file is completely clean, which would let
the pipeline dodge a problem every real feed has. `src/make_dataset.py` therefore
blanks 8% of the values in `TotalWorkingYears`, `NumCompaniesWorked`,
`EnvironmentSatisfaction`, `BusinessTravel`, and `MaritalStatus` — a mix of
numeric and categorical columns so both imputation paths are exercised. The
injection is seeded, so rebuilding the file reproduces it byte for byte and the
DVC hash stays stable.

Four columns (`EmployeeCount`, `Over18`, `StandardHours`, `EmployeeNumber`) are
constant or pure identifiers and are dropped via config, leaving 30 features.

---

## Quick start

```bash
git clone https://github.com/lesteryau88/mlops-employee-attrition.git
cd mlops-employee-attrition

python -m venv .venv && source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -r requirements.txt

dvc pull            # fetch the dataset from the committed local remote
pytest tests/ -v    # 65 tests
python -m src.train # train, log to MLflow, enforce thresholds
```

Requires **Python 3.12**. Every direct dependency is pinned in `requirements.txt`.

If `dvc pull` is unavailable for any reason, `python -m src.make_dataset` rebuilds
the identical file from source.

---

## Repository structure

```
.
├── .github/workflows/ci.yml       CI/CD pipeline: test -> train -> drift
├── configs/
│   ├── config.yaml                Baseline config; every setting lives here
│   └── experiments/               Five experiment configs, each `extends` the baseline
├── data/
│   ├── raw/employee_attrition.csv.dvc   DVC pointer (the CSV itself is not in Git)
│   └── sample/                    400-row sample, committed so tests run pre-`dvc pull`
├── src/
│   ├── config.py                  YAML loading, inheritance, path resolution
│   ├── make_dataset.py            Builds the raw dataset; injects missing values
│   ├── preprocessing.py           Pure transformation functions
│   ├── evaluate.py                Model factory, metrics, threshold gate
│   ├── train.py                   Training entry point + MLflow logging
│   ├── compare_experiments.py     Queries MLflow, ranks runs, exports the table
│   └── monitor_drift.py           Evidently drift detection + impact measurement
├── tests/
│   ├── test_preprocessing.py      Unit tests (28)
│   ├── test_data_validation.py    Dataset property tests (23)
│   └── test_model.py              Model contract and performance tests (14)
├── reports/                       Generated comparison tables and drift reports
├── .dvcstore/                     Local DVC remote, committed so `dvc pull` works
├── MONITORING.md                  Drift analysis writeup
├── requirements.txt               Pinned dependencies
└── run_experiments.sh             Runs all six configs, then compares them
```

---

## Configuration

`configs/config.yaml` holds every setting the pipeline uses: data paths, the
target column, columns to drop, imputation strategies, model type and
hyperparameters, performance thresholds, MLflow settings, and drift parameters.
No script contains a hardcoded path, hyperparameter, or threshold — they all read
from `Config`.

Experiment configs use an `extends` key so each declares only what it changes:

```yaml
extends: ../config.yaml

run:
  name: random_forest_300

model:
  type: "random_forest"
  params:
    n_estimators: 300
    max_depth: 12
```

Nested mappings merge key by key, with one exception: `model.params` is replaced
wholesale, since merging a random forest's parameters onto a logistic
regression's would hand `C=1.0` to `RandomForestClassifier`.

---

## Data versioning (DVC)

The dataset is tracked by DVC and never committed to Git. `data/raw/*.csv` is
gitignored; `data/raw/employee_attrition.csv.dvc` — which records the file's MD5
and size — is committed.

The DVC remote is a directory (`.dvcstore/`) committed alongside the code. That is
a deliberate trade-off: an S3 or Google Drive remote would be more realistic, but
anyone cloning the repo would need credentials to reach it. Committing the content-addressed blob keeps
`git clone && dvc pull` working with no credentials, on any machine, and in CI.
For a real project this remote would be a cloud bucket and `.dvcstore/` would be
gitignored.

Every training run records the data version it used, read from the `.dvc` pointer
file, so any run in MLflow can be traced back to the exact bytes it trained on.

```bash
dvc status          # is the working copy in sync with the pointer?
dvc push / dvc pull # move data to and from the remote
```

---

## Experiment tracking (MLflow)

Every run logs the full flattened config, the data version and its source, seven
evaluation metrics, feature counts, the Git commit, the config file itself as an
artifact, and the fitted sklearn `Pipeline` via `mlflow.sklearn.log_model()`.

Tracking uses the local `mlruns/` file store. Run the sweep and open the UI:

```bash
bash run_experiments.sh   # about a minute; produces all six runs
mlflow ui                 # then open http://localhost:5000
```

MLflow is pinned to the 2.x line in `requirements.txt` because MLflow 3.x
deprecates the file store in favour of a database backend.

`mlruns/` is gitignored — a tracking store is regenerated, not
version-controlled. The exported comparison table in
`reports/experiment_comparison.md` is committed so the results are readable
without running anything.

### The six runs

| Run                       | Model               | Change under test              | ROC AUC    | F1     | Accuracy |
| ------------------------- | ------------------- | ------------------------------ | ---------- | ------ | -------- |
| `logreg_C001`             | Logistic regression | Strong regularisation (C=0.01) | **0.7887** | 0.4697 | 0.7619   |
| `random_forest_300`       | Random forest       | Non-linear interactions        | 0.7806     | 0.3544 | 0.8265   |
| `gradient_boosting`       | Gradient boosting   | Boosted trees                  | 0.7789     | 0.2812 | 0.8435   |
| `baseline_logreg`         | Logistic regression | Baseline (C=1.0)               | 0.7777     | 0.4328 | 0.7415   |
| `logreg_C10`              | Logistic regression | Weak regularisation (C=10)     | 0.7766     | 0.4328 | 0.7415   |
| `logreg_reduced_features` | Logistic regression | 12 features instead of 30      | 0.7446     | 0.4429 | 0.7347   |

**What the sweep shows.** The heavily regularised linear model wins, and the whole
spread across six configurations is 0.044 AUC. With 1,470 rows and 51 encoded
columns, the tree ensembles have room to memorise rather than generalise, and
shrinking the linear coefficients helps more than adding model capacity.

The accuracy column is a trap worth noting: gradient boosting posts the best
accuracy (0.8435) and the worst F1 (0.2812), because on a 16% positive class it
maximises accuracy largely by predicting "No". This is why `roc_auc` is the
configured primary metric and why the threshold gate checks F1 as well.

The reduced-feature run gives up 0.044 AUC for a pipeline needing 12 inputs
instead of 30 — a real option if feature availability at serving time is a
constraint.

Rank the runs programmatically at any time:

```bash
python -m src.compare_experiments                 # rank by the configured primary metric
python -m src.compare_experiments --metric f1     # rank by any logged metric
```

It queries via `mlflow.search_runs()`, prints the ranked table with the best run's
margin over the runner-up, and exports CSV and Markdown to `reports/`.

---

## Testing

```bash
pytest tests/ -v
```

**65 tests across three levels.**

_Unit tests_ (`test_preprocessing.py`) cover the four properties that make a
preprocessing layer trustworthy: missing values are filled with the correct
statistic, categoricals expand into mutually exclusive indicators, **no function
mutates its input** (parametrised across five functions), and invalid input
raises rather than silently producing a wrong model.

Two are worth calling out. `test_imputation_values_are_learned_once_and_reused`
pins the anti-leakage property — imputation is split into a fit step and a
transform step, and the test asserts the fill value learned on the training frame
is applied verbatim to a new frame whose own median would be different.
`test_positive_label_that_matches_nothing_raises` catches a typo in
`positive_label`, which would otherwise produce an all-zero target and a model
that trains happily while predicting nothing.

_Data validation tests_ (`test_data_validation.py`) run against the real dataset:
required columns present, no duplicate rows, target confined to `{Yes, No}` with
no missing labels and both classes present, numeric features inside plausible
bounds (`Age` 18–100, `JobSatisfaction` 1–4, and so on), categoricals restricted
to known levels, missing values present but no column more than half empty. These
catch upstream schema changes, corrupted exports, and silent unit changes — the
failures that appear long after the model code was last touched.

_Model validation tests_ (`test_model.py`) check the prediction contract (shape,
dtype, probabilities within [0, 1], determinism) and two performance floors: at
least 0.85 accuracy on synthetic data with planted signal, and at least 0.65 ROC
AUC on the real dataset against a pipeline that reaches ~0.78. They also verify
the threshold gate itself rejects weak metrics — including the case where a
threshold names a metric that was never computed, which must fail rather than
silently pass.

The suite falls back to the committed 400-row sample when the full dataset is
absent, so `pytest` works immediately after cloning.

---

## CI/CD

`.github/workflows/ci.yml` triggers on pushes to `main`, pull requests targeting
`main`, and manual dispatch. Three sequential jobs:

1. **`test`** — installs dependencies, runs `dvc pull`, verifies the dataset
   materialised, runs the full pytest suite.
2. **`train`** — `needs: test`. Pulls data, runs `python -m src.train`, uploads
   the model and metrics as artifacts. **`src/train.py` exits 1 when any
   threshold in `configs/config.yaml` is missed**, so a quality regression turns
   the build red even though the code ran without error.
3. **`drift-monitor`** — `needs: train`. Runs drift detection with `--no-fail` and
   publishes the HTML report as an artifact.

The drift job is deliberately non-blocking. Drift means the world changed, not
that the commit under test is defective; failing the build would punish whoever
happened to push next. The signal belongs in an artifact and an alert, not in a
red X on an unrelated pull request.

---

## Drift monitoring

```bash
python -m src.monitor_drift                       # realistic scenario (config default)
python -m src.monitor_drift --scenario none       # noise floor
python -m src.monitor_drift --scenario severe     # stress case
python -m src.monitor_drift --threshold 0.5 --no-fail
```

The script splits the dataset into a reference window and a simulated production
window, applies a named drift scenario, runs Evidently's `DataDriftPreset` across
all 30 features, prints which features drifted with their test and p-value, saves
an HTML report and a JSON summary to `reports/`, and exits 1 when the drift share
exceeds the configured threshold.

It also **measures whether the drift matters**. When a trained model is present,
it scores that model on both windows and reports the deltas, so the retrain
decision rests on measured impact rather than on input distributions alone.

| Scenario    | Drifted | Share | AUC delta | Precision delta | Exit |
| ----------- | ------- | ----- | --------- | --------------- | ---- |
| `none`      | 5 / 30  | 0.167 | +0.0128   | +0.0436         | 0    |
| `realistic` | 10 / 30 | 0.333 | −0.0048   | −0.0390         | 1    |
| `severe`    | 11 / 30 | 0.367 | −0.0389   | −0.0894         | 1    |

The `none` scenario is the key control: on an untouched random split, five
features still flag as drifted. That false-positive floor is what makes the other
five interpretable.

Full analysis — which features drifted and why, whether performance was affected,
and the recommended action — is in **[MONITORING.md](MONITORING.md)**.

---

## Reproducing everything

```bash
pip install -r requirements.txt
dvc pull                                  # or: python -m src.make_dataset
pytest tests/ -v                          # 65 tests
bash run_experiments.sh                   # six runs + ranked comparison
mlflow ui                                 # browse them at localhost:5000
python -m src.monitor_drift               # drift report + impact measurement
open reports/drift_report.html
```

---

## Known limitations

- **The DVC remote is committed to Git.** Convenient for reproducibility, wrong for
  production. A real deployment points at S3, GCS, or Azure Blob.
- **Drift is simulated.** The production window is a transformed slice of the same
  dataset, not genuinely new data, so it exercises the monitoring machinery
  without proving anything about the real world.
- **Only direct dependencies are pinned.** Their own dependencies still float,
  which broke `dvc pull` in December 2026 with no code change: a newer `scmrepo`
  release began treating a `data/raw/*` ignore rule as hiding the whole folder,
  so DVC skipped the pointer file and fetched nothing. CI caught it and the rule
  was removed. A lock file (`pip-tools` or `uv`) would pin the full tree.
- **The model is intentionally simple.** No hyperparameter search, no calibration,
  no feature engineering beyond imputation and one-hot encoding. Better numbers
  are available and were not the objective.
- **The performance-impact check assumes labels arrive immediately.** Real
  attrition labels lag by months, which is exactly why input drift monitoring is
  worth running in the first place.
