# June validation audit

Run from the repository root with the original batch 1 CSV in ../Data. Supply the completed ML folder and the two directories holding the saved pipelines and A.json and C.json respectively.

```sh
python -m aml.ml.audit data/ml-full-RUN artifacts/lr-A_RUN artifacts/lr-C_RUN
```

The command reads the validation Parquet partition only. It reloads both models, checks allowlisted inputs, dates and counts, and verifies average precision and the saved threshold outcomes. It streams the original CSV in file order to reconstruct batch 1 IDs for June positives. Other months contribute only to product sequence numbering. The original row order and product mapping must be unchanged. July and August outcomes are not evaluated.

The ZIP under artifacts/ contains seven aggregate CSVs. Individual scores are temporary.

- replay checks saved results. An iteration count of 40 merits a convergence check.
- overlap shows both shared and different detections by label at each model's frozen June threshold.
- product_code and day show concentration by product and stability within June.
- typologies shows recall among positive transactions per synthetic typology.
- coefficients contains signed coefficients on the original transformed scales. Magnitudes across different units are not directly comparable.
- sensitivity sets each rule and its missing flag to zero, subtracting its contribution to both counts, then ranks again without fitting. Each row reports the modified model's average precision and results at the first threshold reaching at least 75% recall. A drop indicates reliance, not causal importance. Correlated rules may substitute for one another. Setting a missing indicator to zero treats missing as clear.

The alert count columns are linear combinations of the flags. Interpret their joint effect. AML003 uses an undated risk snapshot. Repeat training without that exposure before attributing gains to geography. June informed design and threshold selection. Preserve later months for evaluation after all design choices freeze.

Run `SPARK_LOCAL_IP=127.0.0.1 python -m unittest tests.test_audit` to test tied scores and a synthetic label/future perturbation through all 68 inputs. This test does not rule out simulator shortcuts or every form of leakage.
