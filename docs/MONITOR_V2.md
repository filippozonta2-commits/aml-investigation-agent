# Research rule engine V2

Run `python -m aml.monitor_v2` after features_v2.py on the most recent completed sample or supply the path of a run containing V1 monitoring, Gold V2 and transaction labels. Use --config for alternate settings. The monitoring_v2 folder must be new. Decisions contain nullable flags, hits and priority. Alerts include every hit transaction once. The output includes the settings and metrics.csv. Join decisions to Gold V2 on transaction_id to inspect the underlying features.

| Code | Default condition |
|---|---|
| AML001 | First pair and at least 15 sends including this one in one hour |
| AML002 | First pair and at least three sends of the same amount and currency in 24h including this one |
| AML003 | First pair and destination snapshot score at least 6 |
| AML004 | First pair and amount percentile at least 0.99 against previous day peers |
| AML005/006 | First pair and at least 10 previous distinct senders to the recipient / recipients of the sender in 24h |
| AML007 | New pair with conversion after incoming transfer within 24h |
| AML008 | Reverse transfer within 48h (two accounts only) |
| AML009 | New pair with established sender and previously seen receiver, or new pair and deposit |
| AML010 | Established sender using a new product with high amount percentile |
| AML011 | Outgoing transfer within 24h of a deposit recorded on the same sender |
| AML012 | Withdrawal within 24h of incoming transfer to the withdrawing sender |

Research assumptions: cash operations use the sender as the account holder. Check that convention against the source before interpreting results. Transfers exclude cash and self-transfers. Timing alone cannot connect specific funds. Repetition is a proxy for possible fragmentation. Thresholds and priorities are provisional. Same-second peers are excluded from history. First means first observed in the current snapshot. The geographic snapshot is undated.

Metrics compare unique screened transactions on matching IDs. Missing means indeterminate rule result and contributes no hit. NA denotes undefined precision or recall. Scenario counts overlap. Labels are joined only after screening. Treat the short sample as a smoke test and reserve later dates for evaluation.
