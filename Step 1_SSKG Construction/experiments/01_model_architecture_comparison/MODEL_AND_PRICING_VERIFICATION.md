# Model, price, and output-parameter verification — Pilot A v1.2

**Checked:** 2026-12-04 (America/New_York), official OpenAI API documentation.
**Endpoint:** `https://api.openai.com/v1/chat/completions`.
**Account access:** v1.2 first-report calls will verify each requested model directly; the separate interrupted v1.1 GPT-6 Luna run does not replace this preflight.

| Requested model | Standard input / 1M | Cached input / 1M | Default 30m cache write / 1M | Standard output / 1M | Documented native max output (accounting only) |
|---|---:|---:|---:|---:|---:|
| `gpt-6-luna` | $0.10 | $0.01 | $0.125 | $0.50 | 128,000 |
| `gpt-4o-mini` | $0.15 | $0.075 | Not listed | $0.60 | 16,384 |
| `gpt-5.6-luna` | $0.20 | $0.02 | $0.25 | $1.20 | 128,000 |
| `gpt-6.2-astra` | $8.00 | $0.40 | $10.00 | $40.00 | 128,000 |

The 30m cache-write prices apply to the default cache lifetime for supported models. No extended cache-retention parameter is sent. GPT-4o mini's official model page does not list a cache-write rate. The cost ledger uses the ordinary input price if an unexpected cache-write count is reported for that model and records the actual field.

## Output-length setting

The v1.2 request omits both `max_completion_tokens` and deprecated `max_tokens`. The Chat Completions reference marks `max_completion_tokens` optional and defines it as an upper bound including visible and reasoning tokens. Omitting this parameter removes the request-level token ceiling. It does not remove each model's native context/output capacity or the runner's 10/180/60/60-second connect/read/write/pool timeouts. The documented native output values above are used only to reserve an estimate for a request with unknown usage and never enter request JSON.

## Request and billing settings

Strict JSON Schema, `service_tier=default`, and medium reasoning effort for GPT-6 Luna, GPT-5.6 Luna, and GPT-6.2 Astra are retained. GPT-4o mini receives no reasoning parameter. Temperature and top-p are omitted. The ledger calculates input billing from returned `prompt_tokens`, `cached_tokens`, and `cache_write_tokens`, and output billing from returned completion tokens at the above Standard rates. Unknown usage stays separate from known cost; its reserve uses the highest applicable input rate plus the documented native output capacity. No price cap is enforced.

## Official sources

- [Chat Completions create reference](https://developers.openai.com/api/reference/resources/chat/subresources/completions/methods/create) — `max_completion_tokens` is optional and is an upper bound.
- [Prompt caching guide](https://developers.openai.com/api/docs/guides/prompt-caching) — default cache/write behavior and token accounting.
- [API pricing](https://developers.openai.com/api/docs/pricing) — current Standard, cached-input, and cache-write rates.
- [GPT-6 Luna model](https://developers.openai.com/api/docs/models/gpt-6-luna)
- [GPT-4o mini model](https://developers.openai.com/api/docs/models/gpt-4o-mini)
- [GPT-5.6 Luna model](https://developers.openai.com/api/docs/models/gpt-5.6-luna)
- [GPT-6.2 Astra model](https://developers.openai.com/api/docs/models/gpt-6.2-astra)
