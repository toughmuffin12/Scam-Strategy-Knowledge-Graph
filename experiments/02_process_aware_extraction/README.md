# Experiment 2 — process-aware Joint Extraction

**Question.** Does adding process-aware instructions to the Joint Extraction prompt change the representation of relations and event processes?

**Arms.** A: existing GPT-6 Luna Joint Extraction. B: GPT-6 Luna with the researcher-supplied process-aware prompt. Same ten narratives, model, response schema, Event Frame, evidence localization, assembler, and structural validator; only the Joint task prompt changed. Ten calls per arm. No graph repair or deterministic relation completion.

**Main structural observations.** A and B each yielded 2 complete and 8 partial graphs. B increased mean event-event relations before/after assembly (12.5/11.0 vs 4.7/4.0), lowered mean isolated-event ratio (0.139 vs 0.597), and increased largest event component ratio (0.560 vs 0.241). Event assembly retention was 0.969 vs 0.993; event-relation retention was 0.885 vs 0.853. These are structural differences, not evidence of semantic improvement.

**Semantic review.** The 303 researcher-accepted LLM-assisted references remain unadjudicated. The review template is blank. No semantic coverage/support score is reported. Automated relation-change candidates are provisional and may reflect different event decomposition.

**Cost.** Recorded cost was $0.0900143 for A and $0.04849675 for B; token totals were 83,858 and 114,905. Preserve these as recorded values; they are not newly reconciled to invoices.

**Reproduction.** Use the frozen configuration and included prompt/source. Authorized source narratives are required locally. Do not run an API call from this result package without a new explicit approval.
