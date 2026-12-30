# Initial transaction alerts

After completing holdout scoring, run from the repository root with the boost dependencies installed.

```sh
python -m aml.alerts.build data/ml-full-pkd3t_le
```

Keep the original CSV files in ../Data. Spark reconstructs histories before selecting alerts. The builder checks the model and manifest hashes, frozen thresholds, population, transaction keys, V2 hit status, replayed scores and additive explanations. It expects this specific July–August run with 1,735 High and 358 Medium alerts. It refuses to overwrite an existing queue.

Under artifacts/frozen-ml-full-pkd3t_le/alerts/ find

- fact_alert.parquet and fact_alert.csv with one Open alert per selected transaction. Import account IDs as text. CSV protects formula-like strings. Use Parquet for exact values.
- shap.parquet with signed contributions keyed by alert_id. Add base_margin to their sum to recover the raw model margin. The top three positive contributions explain score increases, without establishing causality. V2 hits and missing flags are separate context.
- reports.zip with aggregate counts by priority and product. rule_hits counts alerts matching at least one scenario. Share only this archive for review.

The queue excludes ground truth. Priority guides human review and implies no finding of misconduct.
