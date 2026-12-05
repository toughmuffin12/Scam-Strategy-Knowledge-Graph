# Stage 4: Evidence-Grounded Refinement Design v0.1

## Objective

Stage 4 checks each complete incident graph against the complete original narrative, bidirectionally. It aims to improve fidelity, strategy-relevant coverage, relational informativeness, process integrity, cross-graph consistency, outcome separability, and traceability. It must not infer a scam strategy label or use external knowledge. Structural validity and semantic review are reported separately.

## Review dimensions

1. **Semantic fidelity:** correct actor, assertion source, event meaning, status, polarity, modality, uncertainty, and evidence.
2. **Strategy-relevant completeness:** capture material contacts, claims, requests, promises, threats, conditions, victim questions/refusal/compliance, escalation, disengagement, and reported outcomes; ignore incidental details.
3. **Relational informativeness:** supported arguments, interaction, response, condition, temporal, and causal links with correct endpoint and direction.
4. **Process integrity:** preserve distinct stages and partial ordering without forcing a total chain; distinguish temporal precedence, adjacency, response, and causation.
5. **Consistency:** stable granularity and semantics across reports without flattening incident-specific distinctions.
6. **Outcome separability:** keep complete-incident outcomes while tagging event time/observation cutoff so future pre-outcome views can exclude later information from both graph structure and text attributes.
7. **Structural/evidence validity:** IDs, endpoints, exact evidence, schema, provenance, and unresolved states.

## Operations and safeguards

The response schema supports `ADD`, `MODIFY`, `DELETE`, and `NO_OP`. Each operation targets a full ID, contains a reason, and cites exact, unique evidence for ADD/MODIFY/DELETE. Model records use the program-assignment sentinel for IDs/provenance; code assigns them. Unresolved quote text is retained as raw issue text, not localized evidence. New nodes and edges retain deterministic source/operation provenance. The program deterministically localizes quotes; ambiguous/missing quotes reject the transaction, never fuzzy-match. IDs cannot be silently replaced. MODIFY preserves omitted fields, conflicts are rejected, and an invalid transaction is atomic. New/changed semantic keys have canonical IDs cleared and graph status marked partial/pending canonicalization. Deleting a node requires explicit deletion of incident edges. Validation runs after application; invalid patches are rejected as a whole and the original graph remains intact.

No-op preservation is preferred when a candidate assertion is supported. Refinement should not rewrite supported source predicates merely for style. Semantic ambiguity remains explicit. All outputs remain proposed/pending until human review; no LLM or validator result is labeled ground truth.

## Leakage-control support

The complete graph retains outcomes. A downstream view builder must take a documented prediction cutoff and remove post-cutoff events/relations and any later facts embedded in descriptions, attributes, or text. Outcome label construction is separate from graph semantics. This initial implementation documents this requirement; it does not yet implement a tested leakage-filtered graph materializer.

## Implementation status

`refine.apply_refinement` validates response shape, localizes exact quotes, applies operations on a deep copy, preserves identity, enforces explicit edge deletion before node deletion, and runs structural/evidence validation. Invalid transaction patches are rejected atomically. The offline regression suite covers ADD, semantic MODIFY invalidating stale canonical mappings, evidence-loss rejection, operation conflicts, and program-owned IDs/provenance. This does not establish semantic reliability; no model refinement call has been executed. Human review remains separate.
