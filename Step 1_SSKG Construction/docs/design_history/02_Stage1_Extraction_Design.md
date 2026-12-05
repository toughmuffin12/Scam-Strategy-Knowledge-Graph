# Stage 1: Event-Centric Extraction Design v0.1

## Objective

Stage 1 converts each original BBB narrative into an incident-specific graph using the Event Frame contract. It follows the agreed Two-Pass architecture. No scam strategy labels, outcome labels, external knowledge, or prior refined graphs enter extraction. Original report text and report ID are the only case inputs.

## Pass 1: events, entities, arguments, assertions

Pass 1 jointly identifies significant Event Frames and report-local Entities. It captures participants, semantic roles, object/resource/channel/condition references, performed speech acts, nonactual content propositions, attribution, modality, polarity, realization status, temporal expressions, and evidence. Event type, entity type, and argument-role labels remain open. The supplied prompt explicitly distinguishes the communicative act from content and prevents requested/promised actions from being represented as completed events.

The output contract is `schemas/pass1_output.schema.json` plus `schemas/event_frame.schema.json`. The model uses response-local IDs (`local_id`); stable IDs belong to deterministic code. Event and Entity local IDs share one report-level namespace, so collisions across classes are rejected rather than guessed. The current prompt is `prompts/pass1_event_arguments.txt`.

## Pass 2: inter-record relation extraction

Pass 2 receives the complete narrative and the accepted Pass 1 inventory. It returns directed relations only; it cannot rewrite the event inventory. Families are temporal, interaction, dependency, causal, semantic role, entity relation, and other. Raw predicates remain open. It must state evidence, direction, and certainty. Temporal mention order is not event order; chronology is not causality; precedence is not immediate adjacency. Entity–Entity relations are extracted here only when the relationship itself is reported and useful to the incident model. A missing or misdecomposed event is recorded as an `event_inventory_issue`; it does not silently enter the graph. A Pass 2 failure preserves valid Pass 1 records in a `partial` graph with explicit failure status; partial graphs are excluded from Stage 2. Evidence-grounded event additions require an explicit, separately versioned Stage 4 operation.

Pass 2 output is `schemas/pass2_output.schema.json`; prompt is `prompts/pass2_relations.txt`. The proposed Joint Extraction arm combines the same fields in one call under `schemas/joint_output.schema.json`, leaving assembly constraints unchanged.

## Deterministic graph assembly

`src/sskg_construction/assemble.py` provides the offline assembler.

1. Verify report ID and exact UTF-8 narrative SHA-256 for both pass outputs.
2. Validate JSON against the same versioned response schemas used by requests.
3. Reject duplicate response-local IDs as ambiguous. Do not merge distinct IDs or same-label event instances.
4. Localize quotes by exact unique string match and store 0-based Unicode-code-point offsets with end exclusive. Preserve rejected source records and reasons in `unresolved`.
5. Accept Entity records first, then Event records; assign deterministic UUID5 incident-local IDs. Build semantic-role edges only to accepted entities; speaker and assertion-source IDs are separately resolved and validated.
6. Resolve Pass 2 endpoints through the accepted local-ID registry only. Do not create placeholder/UNKNOWN nodes. Reject relations with unknown/rejected endpoints and preserve them verbatim in the audit.
7. Reject ambiguous relations; enforce relation-family endpoint classes, classify temporal precedence/adjacency/overlap separately, normalize inverse temporal labels only for cycle checking, and validate strict-order acyclicity. `NEXT STEP` does not imply precedence. Never infer or reverse a relation during assembly.
8. Serialize a directed graph preserving parallel edges with different predicates, plus relation descriptions, evidence, source stage, local ID, and model response hash.

Empty, partial, and failed reports are different states. An empty graph is successful only if the passes completed and no material records were extracted; schema/API failures remain failures. `src/sskg_construction/validate.py` performs deterministic structural and evidence checks; it is not a semantic correctness metric.

## Duplicate and recovery rules

Repeated mentions of one occurrence should be resolved in Pass 1; repeated occurrences receive separate frames. The assembler does not deduplicate event instances by surface form. Exact duplicate relation records with same endpoints, predicate, family, and evidence are logged and dropped as duplicate serialization; distinct predicates and evidence remain. A failed Pass 2 leaves a partial Pass 1 graph and explicit unresolved record; it cannot enter Stage 2. API retry policy is limited to a small fixed attempt count for transient HTTP codes; timeouts are usage-unknown and do not trigger automatic retries.

## Implementation status

Schemas, prompts, deterministic assembly, evidence localization, ID assignment, temporal-cycle check, structural validator, Chat Completions client, and mocked integration tests are implemented. Live extraction is not run. Pass 2 candidate addition is explicitly gated as unresolved, to avoid uncontrolled event-inventory rewriting. Evidence that cannot be uniquely localized remains rejected/unresolved.
