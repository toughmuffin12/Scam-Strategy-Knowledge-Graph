# Pilot A model × extraction architecture comparison — v1.2

**Status:** Researcher-approved uncapped run; explicit request output token limit omitted. See `authorization_amendment.json` and the hash-bound approval.

## Scope

Four requested models × Joint and Two-Pass extraction × the ten frozen Pilot A reports = 8 configurations, 80 target report graphs, and 120 logical calls. Each model's first report's Joint, Pass 1, and Pass 2 calls are compatibility preflight and reused in the study. The same report order, narrative text, prompts, schemas, graph assembler, and accepted reference annotations are used. The references are LLM-assisted and not independent human gold.

No embeddings, model substitutions, Pilot B, or full-corpus work.

## Request settings

- Chat Completions, strict JSON Schema, `service_tier=default`.
- The request omits both `max_completion_tokens` and deprecated `max_tokens`; a regression test checks the final serialized request. Model-native context/output capacity remains.
- `reasoning_effort=medium` for GPT-6 Luna, GPT-5.6 Luna, and GPT-6.2 Astra; omitted for GPT-4o mini.
- Temperature/top-p omitted. Timeouts are connect/read/write/pool = 10/180/60/60 seconds.
- One retry is allowed only for selected transient HTTP statuses. Transport timeouts are not retried.
- No cumulative spending, global HTTP-attempt, or per-model caps. The fixed 120 logical calls and bounded per-call retry remain part of the experimental design.

The API reference lists `max_completion_tokens` as optional. The configured output ceiling is omitted; no code substitutes a different token-limit parameter. For unknown usage accounting only, the model's documented native max output capacity is used as an estimate, never sent in the request.

## Cost handling

The planning worksheet uses 170k input and 90k output tokens per model: $5.2435 base plus $5.2435 for a full one-retry allowance. This is not a quote or an upper bound because requests have no output token cap. Actual cost is estimated from returned token usage, including ordinary input, cached input, cache-write, and output tokens at the official Standard rates. No cache-read discount is assumed by the planning estimate; actual ledger pricing uses cache categories the API reports. See `COST_ESTIMATE.md`.

## Validate and run

From the SSKG Construction root:

```powershell
python experiments/pilot_a_model_comparison_v1_2_uncapped_no_output_limit/freeze_manifest.py --verify
python experiments/pilot_a_model_comparison_v1_2_uncapped_no_output_limit/run_comparison.py --dry-run
python -m unittest discover -s experiments/pilot_a_model_comparison_v1_2_uncapped_no_output_limit/tests -p 'test_*.py' -v
python experiments/pilot_a_model_comparison_v1_2_uncapped_no_output_limit/run_comparison.py --execute --approval experiments/pilot_a_model_comparison_v1_2_uncapped_no_output_limit/approval_template.json
```

The runner writes exact requests, raw responses, parsed stages, raw graphs, per-request JSONL ledgers, usage and run status to a new hash-named directory under `outputs/`. The runner does not print credentials. It is resumable from saved parsed stages and stops a model after unknown transport usage without silently retrying.

## Interpretation

This ten-report comparison is exploratory. Schema validity and graph size do not establish semantic correctness. Keep failures in denominators and use narrative-grounded, preferably blinded review before drawing conclusions. Do not claim generalization from this set.

## Key files

- `comparison_config.json`: frozen model × architecture settings, no cumulative caps, no output token parameter.
- `standard_client.py`, `model_adapters.py`: exact request construction and provider compatibility logic.
- `uncapped_usage.py`: uncapped attempt/cost accounting with cache-aware token pricing.
- `run_comparison.py`: approval-gated resumable runner.
- `freeze_manifest.py`, `frozen_manifest.json`, `hash_manifest.json`: frozen inputs/code verification.
- `authorization_amendment.json`, `approval_template.json`: recorded approvals.
- `evaluation_templates/`: blinded review materials; `evaluation_key_internal.json` is internal only.
