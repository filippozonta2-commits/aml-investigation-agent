# AML Investigation Agent

Local research project using synthetic SAML-D transactions. The first milestone covers CSV ingestion and row-count reconciliation. Time-aware account and product features are available. Six configurable screening scenarios are available. Investigation tools are planned.

## Run locally

Use Python 3.11 and JDK 17. From the repository root run

```sh
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
python -m unittest
mkdir -p data/raw
# Place one SAML-D batch in data/raw
python ingest.py 'data/raw/*.csv' data/bronze/batch01
```

Use a fresh output directory per batch. Bronze preserves input fields as strings, including account IDs and evaluation labels. Exclude Is_laundering and Laundering_type from future features and agent inputs.

The job flags blank account IDs, dates or times and invalid or nonpositive amounts. Flagged rows stay in Bronze. Date format checks and currency-level reconciliation are pending. Keep datasets and credentials out of Git.

## Country risk enrichment

Place SAML-D.csv and country_risk.csv together in Data/. Run from the repository root with a fresh output path.

```sh
SPARK_LOCAL_IP=127.0.0.1 python geography.py Data data/run01 --batch-id 1
```

On case-insensitive filesystems Data and data may refer to the same directory. The pipeline reads only the two named CSVs. Keep each output directory outside the input CSV glob used by ingest.py.

- bronze/ retains source fields and the review flag.
- silver/ adds sender and receiver attributes via two broadcast left joins. Country names are matched after case and whitespace normalization. Missing or duplicate lookup keys stop the job.
- audit/ contains JSON counts for source, Bronze, Silver, flagged rows and unmatched rows per side.
- sender_unmatched/ and receiver_unmatched/ contain CSV counts by original location. Inspect these before adding any aliases.

Risk difference is receiver minus sender. Maximum risk requires both scores. Cross-border status remains null for unmatched locations. A blank ML/TF score stays null. Treat the country table as an undated research snapshot. Its sanction descriptions are mixed historical annotations. Verify effective dates before training or backtesting. Exclude labels from all agent and model inputs.

## Behavioral features

Run after geography.py, once per fresh Silver snapshot. Include the full history needed for the lookback in that snapshot. Separate runs do not share state.

```sh
SPARK_LOCAL_IP=127.0.0.1 python behavior.py data/run01
```

The job reads Silver and writes gold/features and gold/review as Parquet, then reconciles their combined row count to Silver in gold/audit. Both outputs omit Is_laundering and Laundering_type. Gold includes original transaction metadata for investigation. Select model inputs explicitly and validate the geographic snapshot date before modeling.

Dates use yyyy-MM-dd and times use HH:mm:ss, treated as UTC. Rows flagged in Bronze or missing a usable timestamp, positive amount or payment currency go to review and do not contribute to history. Windows include the lower boundary and exclude the entire current second.

| Scope | History | Measures |
| --- | --- | --- |
| Sender | 1h and 24h | Outgoing counts, distinct receivers over 24h |
| Receiver | 24h | Incoming count and distinct senders |
| Directed sender and receiver pair | 30d | Count and unseen flag |
| Sender and payment currency | 24h | Total amount sent |
| Sender and payment currency | 30d | Count, mean, sample standard deviation and z-score of current amount |

The z-score stays null until five prior observations and positive dispersion. Five is a provisional minimum. An unseen pair may simply reflect limited available history. These features describe behavior and do not establish suspicious activity.

## Product IDs and replay

Regenerate Bronze and Silver before running the new feature job. Use a new output folder. For local CSVs the indexer streams records in sorted file order and writes a temporary indexed CSV before Spark reads it. Allow extra disk space for that file. UTF-8 single-line CSV records with consistent headers are required.

Example ID CC0000070000000001 identifies credit card occurrence 1 in batch 7. The prefix comes from dim_product.json. The next six digits identify the batch and the final ten are a per-product sequence starting at one. Assign a distinct batch number to each new immutable input batch. Zero is reserved by convention for a standalone snapshot. The job checks uniqueness within a batch only. To reproduce IDs keep the same batch number, file ordering, row ordering and mapping. Do not merge reruns of the same batch.

Inspect product_counts/ for the observed payment types and counts. The eight configured codes are provisional. Unknown or missing values get UN and are routed to review. Check the mapping before freezing a batch.

Bronze records the source basename, one-based data record number, ingestion time, batch ID and SHA-256 of the raw business fields excluding labels. Matching hashes within a batch flag all potential duplicates without removing them. This batch-wide flag is excluded from Gold. Silver retains the transaction ID and omits both labels. transaction_labels/ stores those labels keyed by ID for offline evaluation. Keep IDs, hashes and ingestion metadata out of training.

Gold retains account-wide behavior across products. It adds the prior 24-hour distinct product count, product count and product amount sum, plus 30-day product usage share, first-use-in-window flag, mean and z-score. Amount statistics use the same sender, product and payment currency. Usage share is null without sender history. First use means no prior use in the observed window.

## Transaction monitoring

After the Gold job run

```sh
SPARK_LOCAL_IP=127.0.0.1 python monitor.py data/run01
```

Use --config to supply an alternate scenarios.json. Change the version when tuning. Each run needs a fresh monitoring/ destination. The supplied values are synthetic research settings. They have no regulatory significance and have not been calibrated on SAML-D.

| Code | Observed statistic compared with the inclusive threshold |
| --- | --- |
| AML001 | Sender count across configured products including current transaction |
| AML002 | Count in the configured currency band for the same sender and product, including current. Zero when the current amount is outside the half-open band |
| AML003 | Larger country score, requiring both scores. No time window |
| AML004 | Current amount z-score against prior sender activity in the same product and currency. Requires minimum history and positive sample variance |
| AML005 | Distinct senders to this receiver, including the current sender |
| AML006 | Distinct receivers from this sender, including the current receiver |

Historical windows include the lower boundary and exclude all same-second peers. Product scope uses ALL or a list of mapped codes. All rules evaluate eligible Gold transactions without labels. Review rows remain outside the screened population.

monitoring/ contains a configuration snapshot, decisions for every screened transaction, alerts with nested evidence, rule_hits with one row per triggered scenario, and a summary CSV by scenario and status. A check can be hit, clear, excluded by product, or missing because of unavailable data, unsupported currency or insufficient history. Review coverage before interpreting alert rates. Join labels by transaction_id only for offline validation.
