# Design Decision Log

## DD-001: Two-pass extraction

**Decision:** Extract event frames/arguments first; extract relations second over the accepted inventory.
**Alternatives:** One joint call; repeated iterative extraction; hand-authored relation ontology.
**Rationale:** Separates event inventory quality from relation quality and allows directed relation evaluation. Keeps the semantic vocabulary open. A paired joint arm is included to empirically test whether separation helps.
**Assumptions:** Pass 1 produces a useful stable inventory; Pass 2 can relate it without uncontrolled rewriting.
**Validation needed:** Paired same-report joint vs two-pass pilot, especially event omission, interaction coverage, unsupported relations, and cost.

## DD-002: Nonactual action content as a proposition Event Frame

**Decision:** A request/promise is a performed communication Event; its content is a distinct proposition Event with requested/promised/intended status, connected by a directed relation.
**Alternatives:** Put content entirely in a text attribute; encode request content as a Claim/Action node type; use a separate proposition node class.
**Rationale:** Preserves the baseline's two structural classes while allowing a requested content to be linked to subsequent performance without asserting completion. Does not add a Claim node class.
**Assumptions:** Explicit realization status and relation to speech act is understandable downstream.
**Validation needed:** Human review of repeated, conditional, refused, and later-realized requests; GNN compatibility and graph-size impact.

## DD-003: Pass 2 cannot mutate event inventory

**Decision:** Relation pass may flag missing/decomposed event issues with evidence but cannot add or rewrite event records.
**Alternatives:** Let Pass 2 append missing events; run another extraction pass.
**Rationale:** Prevents uncontrolled drift of the event registry and makes omissions measurable. Stage 4 can perform explicit patch operations.
**Assumptions:** Stage 4 can safely recover supported omissions.
**Validation needed:** Count inventory issues and confirm Stage 4 can represent them with traceable provenance.

## DD-004: Exact-unique evidence localization

**Decision:** Program assigns offsets only for one exact quote match in the exact unchanged UTF-8-decoded narrative; no fuzzy/normalized/first-match repair.
**Alternatives:** Ask model offsets; choose first match; fuzzy or whitespace-normalized search.
**Rationale:** Model offsets vary by tokenizer/Unicode conventions; guessing can attach an assertion to the wrong passage. Abstention is safer and auditable.
**Assumptions:** Prompt can request longer discriminative quotes often enough.
**Validation needed:** Measure quote ambiguity rates and semantically valid information lost by strict localization.

## DD-005: Retrieval is not equivalence

**Decision:** Lexical/optional embedding retrieval only shortlists; semantic definitions and an explicit decision step determine mapping. Preserve raw predicate and canonical ID separately.
**Alternatives:** Similarity threshold merge; exact-string-only; predefine predicate taxonomy.
**Rationale:** Similarity can pair topical but behaviorally distinct relations; open vocabulary should remain data-driven.
**Assumptions:** Candidate LLM judgment can improve over name similarity without excessive cost or drift.
**Validation needed:** Paired manual mapping audit, high-risk relation distinctions, ordering sensitivity, and rare-term handling.

## DD-006: Keep external conceptual expansion out of incident facts

**Decision:** The pilot includes no knowledge expansion from general world knowledge. Any future background concepts must be sidecar/non-incident data and cannot be promoted without explicit evidence-grounded review.
**Alternatives:** Use original EventRAG expansion in raw incident graph.
**Rationale:** The objective is to graph what the report says, not infer what commonly happens in a scam category.
**Assumptions:** The loss of inferred background links does not materially harm the intended learning tasks.
**Validation needed:** If desired, compare expansion as a separate, provenance-tagged sidecar, never as reported fact.

## DD-007: Model and pilot budget are provisional

**Decision:** Frozen candidate string is `gpt-4o-mini`; standard Chat Completions; max 4096 tokens; temperature omitted; bounded two attempts for transient HTTP statuses; no timeout retry. This is an alias, not a dated snapshot. The official notice schedules shutdown of `gpt-4o-mini-2024-07-18` for Jan. 14, 2027. No replacement is configured.
**Alternatives:** Stronger model, different endpoint, temperature tuning.
**Rationale:** Keeps one generation model across paired arms and uses already configured client behavior. No silent substitution.
**Assumptions:** Endpoint and strict JSON Schema remain available.
**Validation needed:** Fresh one-request preflight at execution; if unsupported or unavailable, stop and request explicit model selection. Frozen standard rates are $0.15/M input and $0.60/M output, checked Dec. 4, 2026; refresh rates before any paid run. No cache or Batch discount is assumed.

## DD-008: Provider schemas compiled from internal contracts

**Decision:** Derive request schemas from the authoritative internal JSON Schemas at serialization time. Convert optional properties to required nullable fields, close objects, and fail before transmission if a schema uses an unsupported provider keyword. Validate responses again against the original internal schema.
**Rationale:** Avoid parallel handwritten schemas while separating local compatibility lint from actual model/endpoint compatibility.
**Validation needed:** Only a separately approved provider request can confirm model/endpoint support. No preflight has run.

## DD-009: Independent pilots

**Decision:** Pilot A compares Joint and Two-Pass Stage 1 only. Pilot B consumes hash-frozen Pilot A Stage 1 outputs and evaluates Stages 2–4. The former combined runner is retired.
**Rationale:** Stage 1 extraction quality remains separately measurable from later construction effects.
**Validation needed:** Complete narrative-only references and Pilot A review before separate Pilot B approval.
