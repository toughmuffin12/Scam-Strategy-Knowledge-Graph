# Stage 2: Semantic Knowledge Definition Design v0.1

## Objective and distinction from canonicalization

Stage 2 defines the observed open labels produced by Stage 1. It does not select a shared label, merge terms, or modify graph instances. This adapts EDC's separation between open extraction and later schema definition/canonicalization while broadening the defined objects from relation strings to event types, entity types, semantic roles, and predicates. EDC itself focuses on relational triplet extraction and post-hoc schema canonicalization; EventRAG's event-centric graph structure and retrieval/reasoning goals are separate source ideas. This project adaptation is an independent method, not a mechanical combination.

## Definition context

Definitions are generated from an aggregated sample of instances across the frozen development corpus, not from one isolated label mention. Each context item includes report ID, incident-local instance ID, concise instance description, exact evidence quote, and (for a relation) source and target structural classes. Aggregation helps expose variation and contradictions while keeping reports traceable. Definitions are keyed by semantic class, raw label, and relation/role endpoint signature; polysemous contexts are not collapsed. Prompt context uses a deterministic SHA-256-ranked sample capped at 8 instances per key and 500 characters per excerpt; the full context and sample metadata are saved separately. Rare/undersampled labels are marked uncertain; the implementation does not currently guarantee all rare examples are sent.

Each definition records:

- raw label and semantic class;
- concise denotation and inclusion criteria;
- source and target classes for relations;
- direction and argument/role meaning;
- conditions of applicability;
- positive examples with report/instance provenance;
- near-miss distinctions from related terms;
- uncertainty when examples are conflicting, insufficient, or context-dependent.

The executable draft in `schemas/definition.schema.json` captures the first version of these fields. The actual prompt is `prompts/define_semantics.txt`. A raw label remains unchanged even if the definition reveals inconsistent usages; those usages are flagged instead of silently corrected.

## Generation and consolidation procedure

1. Extract distinct raw labels by semantic class from Stage 1 graphs.
2. Collect examples deterministically, preserving per-instance evidence and source/target classes.
3. Generate definitions in small batches with JSON Schema-constrained output.
4. Check exact one-to-one context-key coverage, known evidence-context IDs, and declared endpoint compatibility for predicates and semantic roles.
5. Compare definitions for overlap and contradiction without merging. Record candidate redundancies, specificity differences, and inconsistent direction.
6. Freeze the definition set before Stage 3. A definition change creates a new version and invalidates dependent canonical mappings.

Definition consistency is not equivalent to predicate equivalence. “Requests payment” and “pays” may concern the same topic but have different speech act/status semantics. Stage 2 should articulate that boundary where examples support it; Stage 3 makes the mapping decision.

## Ambiguous, rare, and overly specific terms

For rare terms, retain the raw label and mark definition uncertainty high rather than forcing a broad definition. Conflicting contexts can receive a context-sensitive note or an unresolved definition issue. Near-duplicate labels are not merged here. A report-specific label can remain unmapped later. No minimum frequency is a reason to erase source semantics.

## Current implementation and limits

`definitions.collect_definition_contexts` creates report-level contexts for event/entity types, semantic-role labels, and other relation predicates. `validate_definition` checks context-key and observed domain/range compatibility; `pipeline.define_batch` requires exactly one definition per observed context key and only accepts evidence-context IDs supplied to that definition request. The LLM definition call is wired but has not been executed. Contradiction/overlap judgment, sample sufficiency, and rare-type thresholds remain empirical questions.
