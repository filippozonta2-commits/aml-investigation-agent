# Spark logistic regression

From the repository root with your virtual environment active, replace RUN with your completed full build folder.

```sh
python -m pip install -r requirements.txt
python -m aml.ml.logistic data/ml-full-RUN
```

Use --sets A to run just the transaction baseline. Run --sets B C to finish the comparison separately. Each invocation creates a directory under artifacts/ with a fitted Spark pipeline and a JSON report per completed model. Saved models and generated data stay local.

All three runs use unweighted binary logistic regression with L2 regularization (0.0001), standardized predictors and a 40 iteration cap. A uses transaction and historical inputs, B uses scenario outputs and C uses both. Widths in the manifest refer to raw columns. Continuous nulls receive zero plus missingness indicators. Product and currency use training-only one-hot encoding with unseen categories allowed. No IDs or timestamps enter the predictor vector.

The command checks train and validation counts, labels and dates, then fits on November through May. June serves for model selection. It never opens the warm-up or test partitions. The score is a ranking signal and has not been calibrated. The June results are exploratory because June informed scenario design. B and C inherit the undated country-risk snapshot via AML003 and aggregate counts.

- Average precision weights each precision by the increase in recall at a distinct score.
- one_percent and v2_budget show the longest descending score prefixes within the respective alert limits. Tied scores stay together. A null threshold means no group fits.
- recall_75 shows the highest inclusive threshold reaching at least 75% validation recall.

Select a threshold on validation before evaluating on later months. If a run reaches 40 iterations, check convergence before relying on the coefficients.
