# Matched LightGBM benchmark

Use the original batch 1 CSVs in ../Data and an existing full ML dataset. On macOS install the OpenMP runtime with Homebrew if needed.

```sh
brew install libomp
python -m pip install -r requirements-boost.txt
python -m aml.ml.boost data/ml-full-RUN
```

Replace RUN with the build suffix. Default training runs A only. Use --sets A B C for all three. Spark reconstructs seven upstream fields and checks IDs and amounts before exiting. Native training uses two threads and temporary float32 memory maps. Allow several GB of free disk. Peak memory depends on the dataset and system.

Transaction-v1 uses an explicit allowlist. A uses 27 transaction and behavioral inputs plus seven flow and geography inputs. Time since the last observed outgoing transaction remains a recency measure. No tenure, lifetime counts or ratios, established flags, first-ever flags or days since last pair enter training. B uses only AML008, AML011 and AML012 and their missing flags. C combines both sets. The historical V2 and LR research pipelines and input Parquet retain their original schemas for reproducibility. Use fresh model folders for the audit. For legacy models use commit 1eff1cb. Categorical codes follow sorted training levels, unknowns are missing (-1). Each model uses 200 rounds without early stopping or resampling. No test split is scored.

Each artifacts/boost-* folder holds native models, ordered columns, category levels, AP, a compressed PR curve and policy tables. The ZIP includes only JSON and summary CSVs. Thresholds include all ties. Recall policies choose the highest cutoff reaching the target. Budget policies use the largest feasible whole score groups (10 per mille equals 1%). An empty selection has blank threshold and precision. Typology columns give recall under each global policy. Costs are hypothetical FP + k times FN for k in 10, 50, 100. Equal losses favor fewer alerts.

June informed rule design and threshold selection. Compare actual precision and workload at 90% recall, then freeze the chosen model and cutoff before independent evaluation. Reaching the same recall in future months is not guaranteed.

## June replay

Run python -m aml.ml.boost_audit data/ml-full-RUN artifacts/boost-tx-RUN using the original folders, with their respective suffixes. Reuses the Spark export (including training category checks) and scores only June. Keep the original A.txt, A.json and A_points.csv together. No model fitting occurs.

The aggregate ZIP reports calibration by score band, Brier score, ties, and gain and TreeSHAP contributions in raw margin units on up to 2,000 rows per group (seed 42). Signed values are group means. Cash TP and FN use the Cash_Withdrawal label at the stored best F2 cutoff. CW negatives are all negative examples of product CW. The audit checks feature order, category maps, populations, AP, selected operating points and contribution sums. These checks cannot rule out leakage, generator artifacts or temporal drift.

Historical windows in behavior.py and features_v2.py exclude simultaneous events. Monetary references use the preceding UTC day. Confirm availability of current transaction fields at the intended scoring time. The static annual country risk assumption still applies.

## Stability study

Run python -m aml.ml.stability data/ml-full-RUN artifacts/boost-tx-RUN with the respective dataset and original 34-feature model folders. The original is replayed and its final June AP checked. The capped refit changes only max_delta_step to 1 for 200 rounds. The regularized refit also changes tree complexity, L2 and learning rate for 1,000 rounds. Compare at 200 trees first. Spark data export order may differ across runs.

The study deliberately runs the full trajectories without early stopping. Each local model and its policy and typology tables represent the earliest sampled checkpoint maximizing June AP within that configuration. The ZIP includes aggregate metrics and settings only. Inspect raw margins, saturation, Brier, log loss and precision at the 90% recall target together. June is exploratory. This study cannot identify the effect of individual removed features or establish future performance.

## Bounded history V3

Run python -m aml.ml.boost data/ml-full-RUN --v3 from the project root. Use the original CSVs and leave ample space for Spark shuffles and temporary Parquet files. This option runs the complete sequence, overriding --sets. Training uses 200 trees and max_delta_step=1 throughout. Compare the newly trained baseline in the same run. June remains exploratory. JSON and CSV summaries go to artifacts/boost-v3-*.zip.

| Stage | Total | Added signals |
| --- | ---: | --- |
| baseline | 34 | Original transaction-only inputs |
| v3A | 40 | Directed pair frequency, gap in seconds and activity shares |
| v3B | 48 | Degrees, reverse transfers, mutual neighbors and common sources |
| v3C | 54 | Recent incoming and outgoing counts, timing and share by count |
| v3D | 60 | Equal amounts, logarithmic bands, sums and maxima within payment currency |
| v3E | 70 | Cash activity and rolling sender, recipient and product counts |

The 36 new signals use [event time minus window, event time) and are null until the source covers the requested duration. Historical gaps and undefined shares may also be null. Existing baseline fields retain their prior semantics. Currency bands use floor(20 log10(amount)). Network edges exclude cash and self transfers. Reciprocal edges capture two-way activity, not general cycle detection. Flows are activity counts, not a claim about tracing the same funds. Cash uses the dataset sender field without inferring account ownership. No customer tenure or lifetime features are added.

## V3-E audit

Run python -m aml.ml.boost_audit data/ml-full-RUN artifacts/boost-v3-RUN --v3 with your actual folder suffixes. Keep v3E.txt, v3E_points.csv and v3E.json in the original folder. This rebuilds inputs and replays June with the saved thresholds. No retraining or test scoring occurs.

The audit-v3 ZIP includes families.csv with the mean absolute and signed sums of per-row raw TreeSHAP contributions by feature family. These reflect fitted model behavior, not causal effects. Baseline contains the 34 original inputs. TP, FP and FN use best F2. The extra groups capture additional alerts at the 90% recall policy relative to best F2. Check sample sizes, especially for false positives. typologies.csv counts positives and detections by policy.

## V3-E robustness

Run python -m aml.ml.robustness data/ml-full-RUN using the original data. The default runs all seven sequential fits after one Spark export. Optional --group ablation runs only June, --group time only April and May. No new dependencies. Reports are in artifacts/robustness-*.zip. Compare the full June AP against the earlier V3-E run before interpreting differences. Export ordering may affect binning.

June uses the same 200-tree capped design for full, no_pair (including reverse counts), no_network (including 24-hour degrees and reverse flags), no_country (external scores and mapping status), and cash_mask. The latter blanks pair and recipient activity fields only on current CD/CW rows in training and validation. It tests sensitivity to endpoint encoding without asserting account ownership or rewriting historical aggregates. Exclusions overlap and their effects cannot be added. design.json records the exact fields.

The full model also trains from November through March to score April and from November through April to score May. Categories come only from the respective training months. History may update during scoring from earlier transactions. Compare AP and recall at a 1% budget across months. Per-month recall and F2 cutoffs use that month's labels and do not measure transfer of a frozen threshold. These retrospective development checks leave July and August out of scoring.

### Country comparison with April cutoffs

Use python -m aml.ml.robustness data/ml-full-RUN --group country for six expanding-window fits. Each design (full or no_country) sets two thresholds on April predictions, maximizing F2 and reaching 90% recall. fixed_april.csv applies those exact cutoffs to the same design in May and June. Models are refitted monthly using prior data, so this checks cutoff transfer across refits, not a frozen model. April is the selection period. The other point tables optimize separately each month. July and August remain excluded. The ZIP contains aggregates only.

## Frozen out-of-time evaluation

Run python -m aml.ml.holdout data/ml-full-RUN from the repository root. Requires the original full build, unchanged batch 1 CSVs in ../Data and requirements-boost.txt. Spark reconstructs histories twice, first through June and then through August. Keep space for temporary Spark shuffles and local Parquet. The frozen model uses the 68 No Country inputs, 200 capped rounds and April cutoffs from robustness-_wgws3kz/fixed_april.csv. External scores remain in the historical pipeline for V2 but are excluded from model inputs.

Training spans November through June (7,237,377 rows). After model serialization, the second export includes July and August through the available August 23 data. Earlier test transactions can contribute to later histories. No refitting, score calibration or threshold search occurs on the holdout. High and High+Medium are nested, never sum them. Low means below the model cutoffs. V2 is independently computed. Results are transaction-level metrics on synthetic data.

artifacts/frozen-ml-full-RUN contains model.txt, frozen.json, scores.parquet without labels, summary.csv and reports.zip with only the aggregate summary. If interrupted after frozen.json exists, repeat with --resume. Completed runs refuse to overwrite reports.zip. The manifest and model hashes check file consistency, not the underlying raw source contents.
