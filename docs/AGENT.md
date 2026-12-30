# Investigation planner

Use a trusted single-alert investigation directory with evidence.csv and history.csv. The default runs a deterministic checklist without network access. Add --later only when the corresponding followup.txt and followup.csv were exported. The period is checked against the summary. Later activity is retrospective and may inform review priorities only.

```sh
D=artifacts/frozen-ml-full-pkd3t_le/alerts/investigation-169sisdn
python -m aml.agent.review "$D" --later 24
```

For model selection of tools, use a tool-capable locally installed Ollama model served on loopback or explicitly opt into OpenAI. Supply the model name through AML_MODEL. For OpenAI set OPENAI_API_KEY outside the repository. Supply current standard input and output USD prices per million tokens as INPUT_RATE and OUTPUT_RATE. The example uses a per-run estimate of 0.05 USD.

```sh
python -m aml.agent.review "$D" --provider ollama --model "$AML_MODEL"
python -m aml.agent.review "$D" --provider openai --model "$AML_MODEL" --budget 0.05 --rates "$INPUT_RATE" "$OUTPUT_RATE"
```

The planner requests one function at a time using Chat Completions. It sees product, currency, priority, score, rule codes and results from selected tools including aggregated amounts. Use synthetic exports only. The program does not send source files, account IDs, analyst notes or transaction IDs. For local execution choose a locally hosted model. A remote request transmits financial context. No automated retries or provider fallback.

Each tool may run once. Relationships and profiles are mandatory before finish. Up to six planning calls including finish, capped at 512 completion tokens per call. OpenAI mode reserves estimated input cost using the payload byte length plus 2048 tokens and full completion allowance before each call. This is a conservative estimate using supplied rates, not a billing guarantee. Failed runs may incur charges.

The model chooses checks and a focus. Local templates render observed facts and the corresponding analyst question. The default brief excludes model prose. No case edits or automatic decisions. Each successful run creates brief.txt and findings.csv in a fresh review directory and logs tool order and focus to reviews.sqlite. Previous runs are not injected into the model. Keep the entire directory private.

## Optional V2 draft and evaluation

Append --narrative to a provider command. This requests a cited qualitative draft and a separate review by the same model within the same estimated budget (up to eight calls total). With --later the requested retrospective check is added if skipped by the planner. It is marked separately in metrics.json. No retrospective evidence changes the frozen score.

The local validator checks citation membership, focus, format and numeric content. It blocks closure recommendations when available checks were skipped. Model review cannot establish factual accuracy. If validation fails or the remaining estimate is insufficient, use brief.txt. Only accepted drafts produce narrative.txt. Recommendations never update the case.

Run `python -m aml.agent.evaluate "$D"` to summarize completed V2 reviews. Tool coverage measures checks executed, not claim accuracy. Audit factual accuracy manually against cited sources. Costs for recorded successful responses use supplied rates and reported tokens, ignoring discounts. Missing usage, interrupted runs and earlier versions may be absent. Check provider billing for actual charges.

## V3 source-bound drafts

Use --v3 instead of --narrative. Existing V2 commands remain available. V3 builds claims.json and narrative.txt from trusted local exports. Each factual statement has a source, scope and values. The planner selects a focus. Local policy fills unselected checks, recorded in metrics.json. A live model can select a non-binding recommendation and a matching focus reference only. Free-form model claims cannot enter the report. Source correctness and advice still require human review. Offline runs default to further investigation.

```sh
python -m aml.agent.review "$D" --v3 --later 24
python -m aml.agent.review "$D" --v3 --later 24 --provider openai --model "$AML_MODEL" --rates "$INPUT_RATE" "$OUTPUT_RATE" --budget 0.05
```

## Offline validation cohort

```sh
Q=artifacts/frozen-ml-full-pkd3t_le/alerts
python -m aml.agent.sample "$Q" --source ../Data/SAML-D.csv
```

Omit --source to export only audit.csv. Default seed 42 selects 100 distinct alerts across observed product, priority and V2-hit combinations. Round-robin allocation favors coverage of small groups. The sample is not proportional. For population estimates weight each sampled alert by population divided by sample_size within its stratum. The CSV order corresponds to item-001 onward. Keep outputs private.

With --source the command scans batch 1 once and creates independent directories with pre-event history, separate 24-hour follow-up and an offline V3 draft. No remote calls or decisions. Check for the completed count before interpreting results. Have an independent reviewer count factual statements and unsupported claims against original records and record judgments in audit.csv. Offline checks cannot evaluate live model decisions. For that comparison, run the provider command on individual item directories, track costs and review blinded outputs separately. Tool coverage is not factual accuracy.

### Batch reconciliation

Each new batch writes reconciliation.csv with one status per selected alert. Source amounts use the ingestion DECIMAL(24,8) rounding convention. The original Amount field remains available. If an anchor is missing, duplicated or inconsistent, its review is blocked. The other items continue with the original sample numbering. Any blocked items produce a nonzero exit after the report is written. Never treat a partial batch as complete. Rerunning creates a separate directory and preserves prior output.

## V3 live pilot on macOS or Linux

Set V to the completed offline validation directory. The default validates ten inputs locally. Add --execute only to send synthetic aggregate evidence to OpenAI. Check model rates before use.

```sh
python -m aml.agent.pilot "$V" --limit 10
python -m aml.agent.pilot "$V" --limit 10 --budget 0.50 --execute
```

The limit selects the first N rows in audit order. Increasing it to 100 reuses prior results. Keep pilot.json in place. Each attempted row is checkpointed before API access and skipped on subsequent runs, including uncertain or failed attempts. Inspect failed, pending or withheld rows manually. The command returns a nonzero status for incomplete cohorts. pilot.csv tracks recommendations and costs. The cumulative estimate reserves USD 0.05 per new attempt and settles successful reviews using reported token usage. Rates default to 0.40 and 1.60 USD per million tokens. Override with --rates INPUT OUTPUT. Estimates cannot guarantee actual provider charges. A successful run measures execution only. Audit recommendations independently.
