# Event Frame Design v0.1

## Purpose and design boundary

An Event Frame is the incident-local intermediate representation for one distinct reported occurrence, communication act, proposition, or state. The graph keeps only two structural node classes—`Event` and `Entity`—as required by `00_SSKG_Design_v1.0.md`. Fine-grained event/entity labels remain open data rather than a fixed scam ontology. The frame is not a claim that an event objectively occurred: realization, assertion source, epistemic status, modality, polarity, and evidence are separate fields.

## Event identity and granularity

`local_id` is response-local during extraction. The program creates a stable incident-local `node_id` from report ID, narrative hash, node class, and local ID. A new ID denotes a distinct occurrence, not a new type. Repeated mentions of one occurrence should refer to one frame when coreference is supported; genuinely repeated interactions receive separate IDs even when their labels and arguments match. The assembler never merges events by label, embedding, or description. Duplicate local IDs are rejected as ambiguous. Later coreference resolution may add an explicit same-occurrence link, but does not erase either record until a separately versioned adjudication.

Event boundaries follow process significance: separate communication acts from their contents; separate a request from later performance; separate repeated requests, attempts, refusals, and outcomes; keep tightly integrated sub-actions together where splitting would add no distinct participant, status, evidence, or process role. A sentence may contain multiple frames, and one frame may be supported by multiple spans.

## Frame fields (v0.2 contract)

The executable contract is `schemas/event_frame.schema.json`; Pass 1 wraps frames in `pass1_output.schema.json`.

| Dimension | Fields and interpretation |
|---|---|
| Event semantics | `event_type`, `label`, `description`, `event_kind` (`occurrence`, `communication`, `proposition`, `state`). Raw type is open; canonical assignment begins empty. |
| Arguments | Variable-length `{role, entity_ref, evidence}`. The role is open text; the referenced Entity keeps report-local identity. |
| Assertion source | `assertion.source_kind`, `assertion.source_entity_ref`, and `assertion.epistemic_status` describe who reports the proposition and its evidential framing. |
| Realization, modality, and polarity | `realization_status` is performed, attempted, explicitly not_performed, or unknown. `modality` separately records actual, requested, promised, intended, conditional, hypothetical, possible, or unknown. `polarity` is positive, negative, or uncertain. Epistemic status is a separate source/framing value. |
| Speech acts | `speech_act` identifies request, promise, refusal, threat, assertion, offer, inquiry, response, or another open communicative act. A communication event itself can be performed even when its content is not. |
| Temporal information | Exact temporal mention spans, duration text, and frequency text are stored separately. Normalization to a date/time is optional and must retain the source string and uncertainty. |
| Evidence and provenance | Every frame and argument has one or more exact quotes; the program localizes them against the unchanged narrative. IDs, source stage, response hash, and status are program controlled. |

`assertion_source` and `epistemic_status` are not interchangeable. A narrator may report that a caller promised something; the promise is a performed speech act, while the promised outcome remains nonactual unless separately reported. A third-party claim is not an independently verified fact. Unknown source is permitted.

## Speech acts and propositional content

Represent “The caller asked me to send $100” as (a) a performed `communication` Event, speaker=caller, speech act=request, and (b) a separate `proposition` Event with modality=requested and realization_status=unknown, linked by a directed `REQUESTS_CONTENT` relation. If the narrative later says money was sent, create a third, distinct performed transfer Event and link it to the proposition with a fulfillment/realization relation only when textual support justifies that link. The requested proposition has modality=requested and realization_status=unknown unless the report explicitly establishes performance or nonperformance. The proposition is never upgraded in place. Apply the analogous pattern to promises, offers, threats, refusals, and instructions. Refusal is itself an event; it does not mean the requested action was attempted or completed.

This is a compact event-node representation of nonactual content. The proposition uses the Event structural class because it has event semantics and can participate in explicit later relations, while its status prevents it from being mistaken for an actual occurrence. The design does not create an additional `Claim` node class.

## Temporal and logical attributes

Text position is evidence position, not event time. Store explicit dates, temporal phrases, duration, frequency, and uncertainty as attributes. Pass 2 within Stage 1 may extract directed partial-order edges such as `PRECEDES`; it may use `IMMEDIATELY_PRECEDES` only where the narrative supports immediate adjacency. `PRECEDES` does not imply adjacency or causation. The fixed `temporal_kind` classification governs order validation; inverse labels normalize direction for cycle checks. `NEXT STEP` is never reinterpreted as temporal precedence by label alone. The validator checks that strict precedence is acyclic. Overlap, unknown order, and multiple compatible partial orders remain valid. Do not infer a total ordering to make the graph look complete.

Conditionality is represented on the event/proposition assertion plus an evidence-supported `DEPENDS_ON` or `HAS_CONDITION` edge. A causal edge is separate and requires evidence for cause, not just chronology. Derived/transitive edges must be marked as derived and never mixed invisibly with extracted edges.

## Evidence conventions

Narrative bytes are decoded as UTF-8 without newline translation. Offsets are Python Unicode code-point indices, start-inclusive and end-exclusive. Model outputs contain exact quote strings only; the assembler records offsets when the quote has exactly one occurrence. Missing, empty, or multiply occurring quotes are unresolved; no first-match selection, normalization, fuzzy matching, or paraphrase is accepted as exact evidence. If a multi-span assertion is needed, each material component receives a span. Evidence provenance records report ID, narrative SHA-256, stage, response SHA-256, and localization method.

Quotes inside a reported message are evidence of the message's content and source attribution, not proof that the content is true. Quotation marks included in the source remain part of the quote when needed to disambiguate. For a quote repeated many times, the extractor should return a longer exact context; otherwise the item abstains.

## Compact synthetic examples

### Ordinary performed event

Text: “The consumer called the bank.” Frame: `event_kind=occurrence`, `realization_status=performed`, narrator as assertion source, actor and institution as semantic arguments, quote exactly “called the bank”.

### Communication and nonactual content

Text: “The caller promised to refund the fee.” Create performed promise Event and a separate promised refund proposition; connect with `PROMISES_CONTENT`. Do not create a completed refund without separate evidence.

### Repeated occurrence

Text: “The caller asked for the code. An hour later, the caller asked again.” Create two request communication events, each with its own evidence; link with `PRECEDES` only if the phrase supports order. Shared canonical request type does not merge occurrences.

### Negation / non-occurrence

Text: “I did not send the money.” An explicitly unperformed action uses realization_status=not_performed, modality=actual, polarity=negative. Do not represent a performed transfer.

### Ambiguous case

Text: “They said the account was closed.” Record a performed report/claim event attributed to “they” if resolvable and a proposition marked reported/alleged. The actual account state remains unknown. If the source is unclear, use `unknown`; do not assign an actor by context alone.

## Open decisions

The event-type vocabulary, whether some propositional frames should instead be argument objects in a future encoding, time normalization policy, and adjudication thresholds require empirical review. They are not settled by the executable schema.
