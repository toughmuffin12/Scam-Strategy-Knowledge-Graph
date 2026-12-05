# SSKG graph representation

The executable contract is [`schemas/incident_graph.schema.json`](../schemas/incident_graph.schema.json), with Event Frame details in [`schemas/event_frame.schema.json`](../schemas/event_frame.schema.json). The contract keeps two structural node classes, `Event` and `Entity`; fine-grained event, entity, and predicate labels remain open semantic values.

## Events and entities

An Event is one report-specific occurrence, communication, proposition, or state. Each event has an incident-local identifier, open type, label, description, source attribution, epistemic status, realization status, modality, polarity, optional speech act, temporal mentions, evidence spans, and provenance. Entity nodes represent participants and semantic arguments such as objects, resources, channels, or conditions. Their raw types are not a predefined scam ontology.

A performed request or promise is represented as a communication Event. Its requested/promised proposition is a separate nonactual Event. A request never establishes victim compliance; a promise never establishes performance. Explicit negation is represented separately from absence of evidence. Repeated occurrences retain distinct instance IDs.

## Relations

Edges are directed and typed by a broad relation family: temporal, interaction, dependency, causal, semantic role, entity relation, or other. `predicate_raw` preserves the source expression; `canonical_predicate_id` is separate and can remain null. Event-to-event temporal edges preserve precedence, immediate precedence, overlap, or unknown order. Precedence does not imply adjacency or causation. A label such as `NEXT STEP` is not automatically converted to a temporal predicate.

The assembler checks endpoint references and family-specific node classes, preserves distinct directed relations, and records unresolved source records rather than creating placeholder nodes. Canonicalization aligns semantic types; it does not merge incident events.

## Evidence and provenance

Narratives are read as UTF-8 without newline translation. Offsets are zero-based Unicode code-point indices, start-inclusive and end-exclusive. A quote is accepted only when a nonempty quote occurs exactly once in the unchanged text. Ambiguous or absent matches remain unresolved. Quotes inside a reported message support that the message was reported, not that its proposition is objectively true.

Each node and edge records stage and source-local ID, response hash, and attempt when available. IDs and offsets are created by deterministic code; model-local IDs cannot claim stable ownership.

## Canonical semantics

Instance semantics remain attached to each graph. Shared canonical definitions and mappings are separate registries. The original predicate and type are never overwritten by a mapping. Equivalence is distinct from broader, narrower, inverse, related, distinct, uncertain, and unresolved decisions; only an explicitly supported equivalence mapping is used to unify vocabulary membership.
