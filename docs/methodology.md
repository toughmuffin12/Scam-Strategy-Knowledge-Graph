# Four-stage SSKG construction methodology

**Development version:** v0.2 research implementation, frozen for the completed ten-report Pilot B run. This is an evolving research system, not an independently validated production pipeline.

## Research objective

A Scam Strategy Knowledge Graph (SSKG) is an incident-level, event-centric attributed graph of reported actions, communications, claims, participants, resources, and evidence-supported relations. The construction target is the reported process in each narrative. It does not assign a predeclared scam-strategy ontology or infer a perpetrator's intent from outcomes.

## Framework

```mermaid
flowchart LR
  N[Original narrative] --> S1[Stage 1: process-aware event-centric extraction]
  S1 --> G[Incident graph with evidence and raw semantics]
  G --> S2[Stage 2: semantic knowledge definition]
  S2 --> R[Shared semantic definition registry]
  G --> S3[Stage 3: cross-graph canonicalization]
  R --> S3
  S3 --> C[Canonicalized incident graphs]
  C --> S4[Stage 4: evidence-grounded refinement]
  N --> S4
  S4 --> F[Refined, traceable SSKGs]
  F --> X[Graph-learning export interface]
```

Graph-learning export is downstream data preparation, not a fifth construction stage.

## Stage 1 — process-aware event-centric extraction

Stage 1 creates a separate graph for each report. The extraction model identifies Events, Entities, arguments, assertion sources, status, modality, polarity, and supported relations. It preserves repeated event instances and separates a performed communication act from the requested or promised proposition. Exact source quotes are localized deterministically against the unchanged narrative. The executable Event Frame implementation also retains the two-pass architecture as an extraction arm: Pass 1 builds the event/entity inventory; Pass 2 constructs relations over accepted IDs. The process-aware Joint prompt is a separately evaluated one-call variant; these are not conflated as the same call configuration.

This development version is EventRAG-inspired in its event-centric representation. It does not implement EventRAG's retrieval-and-generation QA pipeline. The design also uses EDC's separation of extraction, semantic definition, and canonicalization as methodological inspiration; it is not the official EDC implementation.

## Stage 2 — semantic knowledge definition

Open event, entity, role, and relation descriptions are deduplicated into semantic contexts. The LLM supplies definitions with aggregated evidence/context; program code validates IDs and response structure. Definitions characterize the observed semantic elements without imposing a scam-specific taxonomy.

## Stage 3 — cross-graph canonicalization

Local MiniLM embeddings retrieve a small set of candidates; similarity only proposes candidates. A batched LLM judgment may classify candidates as equivalent, broader, narrower, related, inverse, distinct, uncertain, or unresolved. Program validation prevents unsupported targets and preserves local labels and mappings. Canonical types are shared; report-specific event instances are not merged.

## Stage 4 — evidence-grounded refinement

A bounded refinement proposes graph operations against the original narrative. Operations are applied as a transaction only when evidence, IDs, endpoints, and graph constraints validate. Rejected proposals remain audited. After an accepted refinement, semantic-delta detection identifies genuinely new or modified definitions and canonical judgments; unchanged mappings are reused only when justified. Refinement success is a structural process status, not a semantic correctness score.

## Graph-learning interface

The exported graph retains typed nodes, directed edges, raw predicates, canonical mappings, evidence, and provenance. The Pilot B relation-aware encoder was exercised only as a forward/backward software smoke test. No model was trained and no graph embedding has been validated as a scam-strategy representation.
