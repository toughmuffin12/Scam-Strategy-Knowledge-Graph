# Stage 3: Cross-Graph Canonicalization Design v0.1

## Objective

Stage 3 assigns shared semantic type identifiers to equivalent open event/entity types, semantic roles, and relation predicates across incident graphs. It does not merge report-local event occurrences, entities, or edges. Raw labels, definitions, descriptions, evidence, and source records remain available alongside canonical IDs. This is an EDC-inspired post-hoc semantic alignment extended to event-centric representations.

## Candidate retrieval and equivalence

Candidate retrieval reduces comparison cost and includes raw labels, definitions, semantic class, and endpoint signature. Candidate sets are restricted by signature. A first implementation uses lexical token Jaccard; an optional embedding provider may replace/augment ranking in a future frozen configuration. Retrieval scores are not semantic judgments. The LLM comparison prompt considers denotation, direction, source/target classes, semantic roles, action/status distinctions, polarity/modality when encoded, and level of granularity. Equivalence requires substitutability without changing meaning. Related, broader, narrower, inverse, distinct, and uncertain are explicit non-equivalence outcomes.

For an inverse candidate, do not reverse the instance edge automatically. Preserve its direction and map to a separate inverse canonical predicate unless an independently validated canonical schema represents inverse orientation explicitly. Do not merge claims or performed communicative acts with their content propositions.

## Shared vocabulary induction

Start with an empty canonical vocabulary. Process definitions in a deterministic order (semantic class, context key, raw label, definition), retrieve top-k same-class candidates, and ask for a constrained equivalence decision. If no candidates exist, create a seed concept that represents only its observed definition. If the decision is equivalent and points to a retrieved compatible candidate, add a traceable mapping. Invalid equivalence targets become unresolved decisions, never equivalent mappings. The output registry and mapping keys are validated for unique IDs and complete references. For related/broader/narrower/inverse/distinct decisions, preserve a separate canonical concept and record the relationship rationale without making them equivalent. For uncertain decisions, leave the mapping unresolved.

Canonical predicate records include a definition, domain/range, direction note, and raw member labels. No graph instance is deleted or rewritten: `predicate_raw` remains; `canonical_predicate_id` is a separate field. The same holds for event/entity type raw labels and `canonical_type_id`.

## Rare types and versioning

Rare or unobserved types remain raw/unmapped. Every canonical schema release has a version and hash; mappings point to the schema version and definition version that justified them. Adding a candidate does not automatically change existing mappings. A later re-evaluation is an explicit migration with before/after records.

## Implementation status

`canonicalize.retrieve_candidates` implements deterministic lexical shortlisting and an optional embedding callback. `canonicalize.apply_mappings` applies only explicit non-uncertain mappings while preserving raw predicates and all event IDs. `pipeline.canonicalize_definitions` implements seed creation, candidate judgment, and traceable mapping records. No embedding model is bundled, no LLM decisions have been run, and no canonical schema is empirically validated. Thresholds, order sensitivity, and batch-level definition sampling require pilot study.
