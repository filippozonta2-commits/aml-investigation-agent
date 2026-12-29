# Point-in-time Gold V2

Run `python -m aml.features_v2` from the repository with the existing virtual environment active. It selects the most recently completed local sample. To select a specific run use `python -m aml.features_v2 data/run01`. Supply a run with gold/features. The job creates gold_v2/features and gold_v2/audit alongside Gold and refuses to overwrite existing V2 results. Run tests with `python -m unittest tests.test_features_v2`.

The output retains V1 inputs and adds 20 columns. Use transaction_id to join labels only for offline evaluation. Do not train on raw IDs, source metadata, hashes or the undated country annotations. A sample run is a technical check, not a performance estimate.

- Sender and receiver history are role-specific. Lifetime and first-ever refer to eligible records observed in this snapshot. Account ages are elapsed days since the first observed event in that role. First events have zero age. Time since last transaction is in seconds for outgoing transfers. Missing previous events yield null gaps.
- Pair history is directional. Product, currency and destination novelty use the sender's history. The established sender flag requires five earlier sends. All events in the same second are excluded from one another's history.
- Cross-border status reuses V1 geography. Currency conversion compares normalized currency names. Neither indicates wrongdoing.
- log_amount uses log1p. The peer distribution uses only the preceding UTC calendar day for the same product and payment currency, with at least 100 valid rows. amount_percentile is the fraction of 100 approximate quantile cutoffs at or below the current amount, on a 0–1 scale. Ties can produce large steps. Missing references yield null percentile and median ratio. The reference updates daily without labels.
- Use one chronological snapshot containing the warm-up history. Do not compute separate snapshots for each split. Filter dates after computing the features. Compare V1 and V2 over the same dates.
