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
