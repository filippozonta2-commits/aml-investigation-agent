# AML Investigation Agent

Local research project using synthetic SAML-D transactions. The first milestone covers CSV ingestion and row-count reconciliation. Alert rules, time-aware features and investigation tools are planned.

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
SPARK_LOCAL_IP=127.0.0.1 python geography.py Data data/run01
```

On case-insensitive filesystems Data and data may refer to the same directory. The pipeline reads only the two named CSVs. Keep each output directory outside the input CSV glob used by ingest.py.

- bronze/ retains source fields and the review flag.
- silver/ adds sender and receiver attributes via two broadcast left joins. Country names are matched after case and whitespace normalization. Missing or duplicate lookup keys stop the job.
- audit/ contains JSON counts for source, Bronze, Silver, flagged rows and unmatched rows per side.
- sender_unmatched/ and receiver_unmatched/ contain CSV counts by original location. Inspect these before adding any aliases.

Risk difference is receiver minus sender. Maximum risk requires both scores. Cross-border status remains null for unmatched locations. A blank ML/TF score stays null. Treat the country table as an undated research snapshot. Its sanction descriptions are mixed historical annotations. Verify effective dates before training or backtesting. Exclude labels from all agent and model inputs.
