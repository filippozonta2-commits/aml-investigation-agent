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

Each tool may run once. Relationships and profiles are mandatory before finish. Up to six model calls including finish, capped at 512 completion tokens per call. OpenAI mode reserves estimated input cost using the payload byte length plus 2048 tokens and full completion allowance before each call. This is a conservative estimate using supplied rates, not a billing guarantee. Failed runs may incur charges.

The model chooses checks and a focus. Local templates render observed facts and the corresponding analyst question. No free-form model text, database edits to cases or automatic decisions. Each successful run creates brief.txt and findings.csv in a fresh review directory and logs tool order and focus to reviews.sqlite. Previous runs are not injected into the model. Keep the entire directory private.
