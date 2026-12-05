# SSKG Data Model and Construction Framework

**Version:** 1.0 | **Status:** Agreed conceptual design baseline; implementation and semantic vocabulary pending validation.

## 1. Research objective

Construct incident-level, event-centric Scam Strategy Knowledge Graphs (SSKGs) from BBB scam narratives to support recurring strategy pattern discovery and leakage-controlled scam outcome prediction for prevention research. The graph represents reported processes, not inferred strategy labels. This is a new design baseline, independent of previous extraction and refinement outputs.

## 2. Design principles

1. Events are the primary process organization units; entities describe participants and semantic arguments.
2. Preserve evidence-grounded temporal, interaction, conditional and causal structures.
3. Preserve both instance-specific semantics and canonical semantics.
4. Use a semi-open schema: predefined structural primitives, data-driven semantic vocabulary.
5. Separate construction and canonicalization from downstream strategy discovery.
6. Preserve reported outcomes separately from earlier process information; unknown outcomes remain unknown.

## 3. Formal data model

Each incident graph is a directed heterogeneous attributed graph G_i = (V_i, E_i, X_i^v, X_i^e, tau_v, tau_e). V_i contains Event and Entity nodes; E_i contains directed typed relations; X denotes instance-specific attributes; tau denotes canonical types. Distinct incidents retain distinct instance identifiers. Canonical types are shared across graphs, not merged incident nodes.

### 3.1 Event nodes

An event is a distinct reported occurrence, action, communication or state transition situated within the incident process. Mentioned but unrealized actions must be distinguishable from actual reported occurrences.

| Field | Purpose |
|---|---|
| event_id | Incident-local unique identifier |
| event_label | Concise instance label |
| event_description | Specific event semantics |
| canonical_event_type | Assigned during canonicalization; initially unset |
| occurrence_status | Reported occurrence, attempt, proposed/requested, hypothetical, etc. |
| assertion_source | Source of the assertion |
| temporal_information | Explicit or relative temporal information |
| evidence | Exact source spans and offsets |

Event granularity follows semantic distinctness, not sentence boundaries. Preserve separate occurrences when their participants, action status, meaning or process position differ materially. Do not split mere linguistic fragments into events. Repeated references to the same occurrence are resolved; distinct repeated occurrences remain separate.

### 3.2 Entity nodes

Entities represent event participants, objects and semantic arguments. Candidate families: Actor, Identity, Object, Information, Resource, Condition and Channel. These are illustrative, not a frozen semantic taxonomy. Preserve original descriptions, local identity, evidence and canonical type when available.

A communication act is an Event; its proposition or requested content is an Entity or structured semantic argument. A reported statement does not establish the truth of its content. Claimed identities must remain attributed. Requested or promised actions must not be represented as completed events.

### 3.3 Relations

| Structural class | Function | Illustrative predicates (not frozen) |
|---|---|---|
| Event–Entity | Semantic roles and arguments | HAS_AGENT, HAS_RECIPIENT, HAS_OBJECT, HAS_CONTENT, HAS_INSTRUMENT, HAS_CHANNEL, HAS_CONDITION |
| Event–Event | Temporal order | PRECEDES |
| Event–Event | Interaction | RESPONDS_TO |
| Event–Event | Conditional dependency | DEPENDS_ON |
| Event–Event | Supported causality | CAUSES |
| Entity–Entity | Independently meaningful entity relations | Affiliation, ownership, identity association |

Every relation preserves direction, endpoint identity, raw semantic expression and evidence; canonical predicate is assigned during canonicalization. Temporal succession is not response or causality. Do not add edges merely for connectivity. Domain/range and direction conventions must be explicit in the canonical vocabulary.

## 4. Temporal representation

Preserve narrative evidence position separately from actual event order. Record explicit timestamps when available and evidence-supported relative order otherwise. Allow partial ordering, overlap and unknown order. Do not force a total sequence or infer chronological order solely from text position. Distinguish precedence from immediate adjacency; adjacency in the extracted graph does not establish that no unreported event intervened. Derived transitive relations must be distinguishable from extracted relations. Strict precedence must be acyclic.

## 5. Dual semantic representation

| Component | Instance semantics | Canonical semantics |
|---|---|---|
| Event | Original specific description | Shared event type |
| Entity | Original entity description and identity | Shared entity type |
| Relation | Original semantic expression | Shared predicate |
| Role | Incident-specific role description | Shared semantic role |

Canonicalization aligns semantic types, not event identities across incidents. Preserve qualifiers, modality, negation, attribution and original evidence. Do not merge distinct meanings merely because their wording is similar. Do not assign predefined scam strategy labels during construction.

## 6. Semi-open schema

Fixed structural layer: Event and Entity node classes; three endpoint-based relation classes; semantic-role and temporal representation; evidence and assertion metadata. Open semantic layer: specific event, entity and relation types, to be defined and canonicalized using pilot data. Downstream strategy patterns remain research outputs, not schema inputs.

## 7. Construction framework

| Stage | Method | Output |
|---|---|---|
| 1 | Event-Centric Knowledge Extraction (EventRAG-inspired) | Evidence-grounded raw incident graphs |
| 2 | Semantic Knowledge Definition (EDC-inspired) | Explicit semantic definitions for candidate types and predicates |
| 3 | Cross-Graph Canonicalization (EDC-inspired, extended to events) | Shared semantic vocabulary and aligned graphs |
| 4 | Evidence-Grounded Refinement | Validated, refined SSKGs |

Stage 1 extracts events, entities, arguments and event relations. Stage 2 defines semantic scope and relation direction. Stage 3 resolves local identity and aligns equivalent semantic types across incidents without deleting instance semantics. Stage 4 checks source fidelity, completeness, process integrity, cross-graph consistency and structural validity. External knowledge must not be inserted as reported incident facts.

## 8. Quality requirements

- Semantic fidelity: every material assertion is supported by the narrative; preserve attribution, modality, negation and action status.
- Strategy-relevant completeness: retain reported behavior, interactions and consequences without inventing missing details.
- Relational informativeness: meaningful, correctly directed, evidence-supported relations.
- Process integrity: preserve reported ordering, interaction and dependency structures.
- Cross-graph consistency: consistent granularity and canonical semantics.
- Outcome separability: preserve complete graphs but enable prediction-time filtering of all later information, including descriptions and attributes.
- Structural validity and traceability: unique IDs, valid endpoints, exact evidence spans, explicit extraction status.

Review bidirectionally: narrative-to-graph for omissions; graph-to-narrative for unsupported assertions. Structural validation alone is not semantic validation. Empty graphs and extraction failures are distinct statuses and must not be silently counted as successful graphs.

## 9. Downstream research boundary

Use canonicalized graph structure and instance semantics for defensive pattern analysis. For outcome prediction, define the outcome and observation cutoff independently; exclude post-cutoff information and ambiguous labels as appropriate. Evaluate on held-out incidents, compare against non-graph baselines, and interpret associations rather than causal effects. The construction pipeline must not use outcome labels to assign earlier event semantics.

## 10. Open implementation decisions

Stage 1 extraction call structure, serialization contract, exact status vocabulary, evidence offset convention, canonical vocabulary induction, mapping thresholds, evaluation protocol and pilot size remain to be designed and validated. The example fields and predicates in this document are conceptual interface candidates, not an executable JSON schema. No legacy pipeline audit or migration is required by this baseline.
