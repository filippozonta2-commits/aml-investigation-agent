# Matched LightGBM benchmark

Use the original batch 1 CSVs in ../Data and an existing full ML dataset. On macOS install the OpenMP runtime with Homebrew if needed.

```sh
brew install libomp
python -m pip install -r requirements-boost.txt
python -m aml.ml.boost data/ml-full-RUN
```

Replace RUN with the build suffix. Optional --sets C runs only C. Spark reconstructs seven upstream fields and checks IDs and amounts before exiting. Native training uses two threads and temporary float32 memory maps. Allow several GB of free disk. Peak memory depends on the dataset and system.

A uses 41 behavioral and transaction inputs plus seven upstream inputs. B uses 27 rule inputs including counters. C combines both. These are full feature sets, unlike the reduced logistic designs. Categorical codes follow sorted training levels, unknowns are missing (-1). Each model uses 200 rounds without early stopping or resampling. No test split is scored.

Each artifacts/boost-* folder holds native models, ordered columns, category levels, AP, a compressed PR curve and policy tables. The ZIP includes only JSON and summary CSVs. Thresholds include all ties. Recall policies choose the highest cutoff reaching the target. Budget policies use the largest feasible whole score groups (10 per mille equals 1%). An empty selection has blank threshold and precision. Typology columns give recall under each global policy. Costs are hypothetical FP + k times FN for k in 10, 50, 100. Equal losses favor fewer alerts.

June informed rule design and threshold selection. Compare actual precision and workload at 90% recall, then freeze the chosen model and cutoff before independent evaluation. Reaching the same recall in future months is not guaranteed.
