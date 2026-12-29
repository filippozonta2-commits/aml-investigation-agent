# Logistic regression validation

Run one group at a time from the repository root. Replace RUN with an existing full ML build. No sample data or test partition is accepted. A fresh directory under artifacts/ stores fitted pipelines and a ZIP of JSON reports for each invocation. The first three groups use the saved Parquet dataset. Only matched needs the original CSVs.

```sh
python -m aml.validation.run data/ml-full-RUN
python -m aml.validation.run data/ml-full-RUN --group ablation
python -m aml.validation.run data/ml-full-RUN --group ridge
python -m aml.validation.run data/ml-full-RUN --group matched
```

| Group | Experiment |
| --- | --- |
| check (default) | Refit C with limits of 40 and 150 iterations at L2 0.0001. Compare against a reduced design at 150. |
| ablation | Refit the reduced model, then separately exclude AML007, AML009, both, AML003, and all rules. |
| ridge | Compare reduced designs with L2 penalties 0.0001, 0.001 and 0.01. |
| matched | Compare reduced models with and without rules while both receive the same seven additional upstream inputs. |

## Reading the reports

- design.json identifies constant columns and absolute Pearson correlations of at least 0.95 after encoding on training alone. High correlation is a review flag. The reduced design removes constants, aggregate rule counts and one reference level per categorical feature. It tests conditional variance on the training correlation matrix to flag numerical linear dependence at a residual tolerance of 1e-10. It favors measured features over equivalent missing indicators. Near dependence is not proof of identical raw values.
- Individual JSON reports include selected coefficients, exclusions, optimizer objective history, iteration count, alert budgets and validation metrics. An iteration cap is a warning to inspect the objective and compare runs. At 75% recall, compare the actual recall achieved as well as precision, because ties can exceed the target. change.json compares full40 to full150. Only compare objectives under identical penalties and design matrices.
- All ablations exclude the relevant missing indicators. All reduced variants remove the three dependent rule counts. The saved pipeline expects the original input schema before vector slicing. Dropped columns cannot enter the fitted classifier. Use the reduced model in the same group as the ablation baseline.
- The matched run reconstructs incoming transfers, prior deposits, reverse transfers, identical amount counts, outgoing transfer status, destination score and missing destination score from the original batch 1 source. It checks IDs, dates, products, currencies and amounts. Use unchanged source order and files. As in the original build, cash operations assume the sender holds the account. Additional joins require local disk space.

Training spans November 2022 through May 2023. June informed rule design and remains exploratory validation. No model selection should use July or August. This workflow does not certify generalization or eliminate synthetic-data bias.
