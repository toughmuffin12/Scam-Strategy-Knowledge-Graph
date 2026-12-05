# Pilot B End-to-End Results

## Scope and outcome

Completed the Stage 2–4 workflow for all 10 frozen Process-Aware Stage 1 graphs. Final output graphs were exported for all reports. Stage 2 produced 449 semantic definitions. Stage 3 processed 451 semantic contexts. Stage 4 refinements were applied for 4 reports, rejected for 5 reports after a successful response failed local transaction/evidence checks, and skipped for 1 report whose frozen Stage 1 graph failed pre-refinement validation. These are execution outcomes, not semantic quality scores.

The final export contains 236 nodes and 450 edges across 10 graphs. 9 graphs passed final structural validation; 1 did not. The latter retains its source graph and has validation errors recorded; it was not repaired.

## Stage workflow and safeguards

- Model: `gpt-6-luna`, reasoning `medium`, strict JSON Schema, no temperature/top-p or output-token limit sent.
- Embeddings: local `sentence-transformers/all-MiniLM-L6-v2` on CPU; zero embedding API calls. Similarity candidates were generated in a deduplicated batch and top-5 filtered within the established semantic-class and endpoint signature.
- Stage 2: 5 HTTP attempts across token-aware definition batches.
- Stage 3: 20 HTTP attempts across batched judgments. 35 proposed equivalence targets were absent from the supplied top-5 list and were rejected without merging; 1 judgments remained uncertain; 1 judgment was absent and remained unmerged.
- Incremental Stage 2–3 after refinement: 2 attempts.
- Stage 4: 10 attempts including one earlier HTTP 400 schema-compatibility failure; the successful response for Report 395918 was also rejected locally because its evidence quote was not present verbatim.

A const-only JSON Schema request incompatibility was fixed by inferring the equivalent explicit JSON type in the provider-specific strict schema. The authoritative graph validator and refinement schema remain unchanged. Batched embedding retrieval was vectorized to avoid repeated cache writes. Missing/duplicate canonical judgments abstain to `uncertain`; non-retrieved equivalence targets remain unmapped. Stage 2 context-ID corrections were limited to logged deterministic single-context or unique-prefix recovery; original raw responses remain unchanged.

## Per-report refinement and validation

See `PER_REPORT_COMPARISON.csv` and `final_validation/<report_id>.json`. Refinement failures are recorded under `stage4/refinement_failures/`. Reports 395918 and 1063136 included evidence quotes not found in their original narrative; 329894 and 211509 returned records with invalid endpoints or assertion-source references; 817746 had an operation without a required target ID. Report 962349 had four pre-existing Stage 1 validation errors (one malformed unresolved record and three requested/promised-like events marked performed) and was not sent to Stage 4. The five rejected/one skipped graphs preserve their canonicalized pre-refinement content; no quote or endpoint repair was made.

## Usage and runtime

- HTTP attempts: 37 / 100.
- Prompt/completion tokens with usage: 484,791 / 180,131; one failed schema request had unknown usage.
- Known estimated spend: $0.138545; unknown-request reserve: $0.070380; combined exposure: $0.208925 of the authorized $1.00.
- Runtime: 153.0 seconds for the final resumed attempt; earlier stopped attempts and their evidence are preserved in sibling attempt directories.

The estimate uses standard input/output rates of $0.10/$0.50 per million tokens and assumes no cached-input or batch discount. The reserve is accounting-only; it was not sent as a generation limit.

## Graph learning smoke test

`graph_learning_smoke.json` passed an R-GCN forward/backward smoke test on all 10 final exported graph objects, producing embeddings of shape [10, 32]. This was not model training, clustering, prediction, or a quality evaluation.

## Interpretation and limitations

The run establishes that definition, batched canonicalization, refinement, incremental processing, final export, and a relation-aware encoder smoke test can be orchestrated under the approved limits. It does not establish semantic accuracy or improvement. Five report refinements were rejected, one was skipped for invalid frozen input, and only four were applied; the resulting graphs remain pending human semantic review. Canonicalization changes were conservative and several invalid model target IDs were deliberately left unmapped. No independent reference-based performance score is reported.
