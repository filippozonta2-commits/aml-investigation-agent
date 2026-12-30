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

## Human case review

Run in the same virtual environment. Initialization prints counts and the ten highest-scoring open alerts. Repeating it with the same Parquet file preserves existing cases.

```sh
Q=artifacts/frozen-ml-full-pkd3t_le/alerts
python -m aml.alerts.cases "$Q" init
python -m aml.alerts.cases "$Q" list
python -m aml.alerts.cases "$Q" export
```

The analyst chooses which alerts belong together after inspecting fact_alert. Replace the example IDs, reasons and case number below with actual findings. Opening assigns ownership to the actor. Each alert can belong to one case. A conflict cancels the whole group.

```sh
python -m aml.alerts.cases "$Q" open ALT-AC001 ALT-AC002 --actor Filippo --reason "Linked transfers under review"
python -m aml.alerts.cases "$Q" note 1 --actor Filippo --reason "Compared transaction evidence"
python -m aml.alerts.cases "$Q" escalate 1 --actor Filippo --reason "Request second review"
python -m aml.alerts.cases "$Q" assign 1 --actor Filippo --owner Reviewer --reason "Hand over evidence"
python -m aml.alerts.cases "$Q" close 1 --actor Reviewer --reason "Document the actual outcome here"
```

Only the named owner may update an active case. Closure is final in this prototype. Escalation records a local status without sending anything. Actor names are self-declared. This local SQLite prototype has no authentication or tamper-proof logging.

Keep cases.sqlite private and backed up. Export refreshes queue.csv and events.csv in the same directory. Join by case_id for review history and by alert_id for original evidence. The original Parquet and fact_alert.csv remain unchanged.

## Investigation draft

After building alerts, preview the highest score or select an alert. Use an existing case number to investigate the whole linked group.

```sh
Q=artifacts/frozen-ml-full-pkd3t_le/alerts
python -m aml.agent.investigate "$Q"
python -m aml.agent.investigate "$Q" --alert ALT-AC001
python -m aml.agent.investigate "$Q" --case 1
```

Replace sample identifiers with your own. Each run creates a private investigation directory containing draft.txt and evidence.csv. Keep both local. The case path checks the source digest against SQLite in read-only mode. Both paths reconcile the SHAP margin to the score and exclude labels.

This deterministic assistant uses the frozen model explanations and a checklist per V2 hit. It requires no LLM or network access. It summarizes selected alerts only, separates currencies and flags repeated identifiers within each role. It cannot establish account ownership, trace funds outside the selection or decide a case. Verify each finding before adding a human review note.

For a first preview when the alerts directory has not been created yet, run `python -m aml.agent.investigate "$Q" --prepare`. This runs the Spark alert builder once using frozen scores. Existing complete queues are reused. Incomplete directories are preserved for inspection.

## Source-backed investigation

```sh
Q=artifacts/frozen-ml-full-pkd3t_le/alerts
python -m aml.agent.investigate "$Q" --history ../Data/SAML-D.csv
```

Add --alert with a selected ID or --case with an existing case number. Use the original batch 1 CSV in its original order. The reader scans selected columns in chunks and checks every selected transaction against the frozen alert. This check cannot detect all changes elsewhere in the file. No labels are loaded.

The private history.csv contains up to 90 days of prior records touching either endpoint, keyed by alert_id. One transaction can appear for multiple alerts. Same-second and later activity are excluded separately for each alert. The 7/90-day pair features count non-cash transfers between different accounts. The 30-day feature counts all directed pair records. The draft groups their signed SHAP contributions.

The benchmark uses the sender's median over 90 days in the same product and payment currency. Check sample size before interpreting ratios. For transfers, the draft lists up to three recent inbound references within 24 hours matching the payment currency on receipt. This is a one-hop timing check. No funding attribution or automated disposition is made.

### Bidirectional profiles and optional retrospective review

With --history, the draft includes 90-day profiles for both endpoints in both roles. Counts and payment totals include cash and self entries as recorded. Never add the two roles to estimate balances. Incoming amounts are denominated in payment currency and may differ from credited amounts. Concentration measures the most frequent counterparty's share of non-cash, non-self transfers by count. Samples below five comparable payments receive a descriptive caution, a heuristic unrelated to scoring.

```sh
python -m aml.agent.investigate "$Q" --alert ALT-AC0000010001682739 --history ../Data/SAML-D.csv --followup-hours 24
```

Optional windows of 24, 72 or 168 hours begin strictly after each alert and include the end timestamp. Only followup.txt and followup.csv report subsequent activity. The source maximum timestamp flags truncated windows but cannot establish complete coverage. These files never enter scoring, SHAP or the initial draft. Keep all row-level exports private.
