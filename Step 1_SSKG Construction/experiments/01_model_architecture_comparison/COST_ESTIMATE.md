# Pilot A crossed-design planning estimate — v1.2

**Price check:** 2026-12-04, official OpenAI API Standard rates. This worksheet is a planning estimate, not a quote or a spending cap. Cached input discounts are not assumed in the base estimate. The execution ledger uses observed cached-input and cache-write fields for actual cost estimates.

The planning assumptions retain 30 logical calls per model, 170,000 input tokens, and 90,000 output tokens. v1.2 omits `max_completion_tokens` and `max_tokens`, so these output volumes are not a hard upper bound. Native model output capacity and finite request timeouts remain. A bounded retry policy permits one additional HTTP attempt per logical call; the allowance below assumes every call uses it.

| Model | Calls | Input tokens | Output tokens | Base estimate | Full retry allowance | Planning total |
|---|---:|---:|---:|---:|---:|---:|
| GPT-6 Luna | 30 | 170,000 | 90,000 | $0.0620 | $0.0620 | $0.1240 |
| GPT-4o mini | 30 | 170,000 | 90,000 | $0.0795 | $0.0795 | $0.1590 |
| GPT-5.6 Luna | 30 | 170,000 | 90,000 | $0.1420 | $0.1420 | $0.2840 |
| GPT-6.2 Astra | 30 | 170,000 | 90,000 | $4.9600 | $4.9600 | $9.9200 |
| **Total** | **120** | **680,000** | **360,000** | **$5.2435** | **$5.2435** | **$10.4870** |

If every planned input token were a 30-minute cache write rather than ordinary input, the current documented write premiums would add up to $0.35275 to the base estimate (and the same amount to a full retry allowance). This scenario is shown only to make the effect visible; actual cache token categories are read from API usage. Output volumes are not capped by the request, so this planning total is not an upper bound.

The researcher authorized no cumulative spend cap, global HTTP-attempt cap, or per-model cap. 240 is only the arithmetic result if all 120 logical calls use one retry, not an enforced limit. No Batch, Fast, or cached-input discounts are used in the base estimate.

Actual usage is priced from the response's ordinary input, cached input, cache-write, and completion token counts at the listed rates. Cache-write prices use the default 30-minute lifetime; no extended-retention option is sent. If a request's usage is unknown, the ledger records an estimated native-capacity reserve separately from actual billed-cost estimates.
