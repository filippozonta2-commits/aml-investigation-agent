# AML Investigation Agent

Local PySpark research on synthetic SAML-D transactions. Compare two rule engines on the same transactions and prepare chronological datasets for model experiments. The investigation agent supports analyst review. [Databricks landing](databricks/README.md) starts the cloud port.

## Current model

[Transaction-only LightGBM](docs/LIGHTGBM.md) trains A with 34 inputs from the existing ML dataset. The older V2 and logistic experiments remain historical baselines.

## Quick start

Use the existing virtual environment or create one from the repository root. A suggested setup is Python 3.11 and JDK 17.

```sh
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

Keep SAML-D.csv and country_risk.csv in ../Data/ outside this checkout. The scripts write generated files under data/ inside the checkout. Run commands from the repository root.

| Task | Command |
| --- | --- |
| Start a new 100,000-row sample through V1 | `python sample_run.py` |
| Add V2 features to the latest sample | `python -m aml.features_v2` |
| Compare V2 and V1 | `python -m aml.monitor_v2` |
| Prepare ML inputs from the completed sample | `python prepare_ml.py` |
| Build all chronological partitions from CSVs | `python prepare_ml.py --full` |

Existing samples remain usable. Skip completed steps. V2 refuses to overwrite an existing output. The sample is a smoke test. The full build uses additional local disk for temporary checkpoints.

## Analysis and tests

| Task | Command |
| --- | --- |
| Reconcile V1 decisions and labels | `python -m aml.diagnose` |
| Generate aggregate reports | `python -m aml.eda` |
| Compare first-pair interactions | `python -m aml.interactions` |
| Run regression tests | `SPARK_LOCAL_IP=127.0.0.1 python -m unittest discover -v` |

## Project layout

- [aml](aml/) contains ingestion, geography, feature engineering, monitoring and exploratory analysis.
- [config](config/) contains product mappings and versioned scenario parameters.
- [tests](tests/) contains the regression suite.
- [docs](docs/) covers the [pipeline](docs/PIPELINE.md), [V2 features](docs/FEATURES_V2.md), [V2 scenarios](docs/MONITOR_V2.md) and [ML datasets](docs/ML_DATA.md).

Keep new processing modules inside the package, with tests and documentation alongside the existing suite and guides. Keep datasets, generated reports, model binaries and secrets out of version control.

## Model experiments

[Logistic regression](docs/LOGISTIC.md) compares A, B and C on June validation using the same prepared Parquet dataset.

[Validation and ablation studies](docs/VALIDATION.md) check LR convergence, redundant inputs and the incremental value of the rules after retraining.

### Country risk assumption

For this research exercise we assume annual publication on January 1 and constant scores through December 31. We apply the same snapshot to 2022 and 2023. Its historical availability cannot be verified. The AML003 ablation tests sensitivity to this assumption in the original feature set.

[Model risk register](docs/MODEL_RISK_REGISTER.md)

[Build the initial alert queue and CSV](docs/ALERTS.md)

[Manage cases and export review history](docs/ALERTS.md#human-case-review)

[Generate a read-only investigation draft](docs/ALERTS.md#investigation-draft)

[Run the investigation planner offline or with tool calling](docs/AGENT.md)
