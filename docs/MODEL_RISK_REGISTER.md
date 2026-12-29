# Model risk register

Scope: synthetic SAML-D experiments. The models support research only. Update evidence after each full run.

| Risk | Status | Evidence needed for review |
| --- | --- | --- |
| LR convergence | Open | Compare full40 and full150 objective histories, coefficients and validation performance. Investigate if the larger cap still binds. |
| Redundant indicators | Open | Check the training design report, removed terms and reduced-model performance. |
| Rule dependence | Open | Compare paired refits excluding AML007, AML009 and both. Repeat with the same upstream information on both sides. |
| Country scores | Assumption | Scores are assumed available each January and unchanged during 2022–2023. Check the AML003 refit. Independent historical snapshots remain unavailable. |
| Synthetic shortcuts | Open | Review cash amount ceilings, novel pairs and high-performing scenarios on a second compatible dataset. |
| Temporal selection | Open | Run walk-forward validation within training. Freeze model and threshold before final evaluation. June was used during development. |
| Cash coverage | Open | Check account semantics and report recall for smurfing and cash withdrawals at a fixed alert budget. |
| Calibration | Open | Evaluate reliability, Brier score and log loss using later predictions and a training-only calibration strategy. |
| Operational workload | Open | Measure unique cases and detection coverage after account aggregation. |
