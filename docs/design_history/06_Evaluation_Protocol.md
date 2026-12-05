# Evaluation Protocol v0.2

## Separate pilot gates

### Pilot A — Stage 1 extraction evaluation
Compare Joint and Two-Pass extraction over the exact same frozen narrative manifest and model parameters. Freeze narrative-only event, actor/source, status, and interaction references before viewing outputs. Compare raw extraction only: do not use definition, canonicalization, or refinement outputs. Report one-call Joint versus two-call Pass 1/Pass 2 resource asymmetry explicitly; this is a practical architecture comparison, not a token-budget-controlled comparison. Include failed reports in coverage denominators and report all per-report numerators/denominators.

### Pilot B — Full construction evaluation
Use hash-frozen Pilot A Stage 1 outputs; do not regenerate Stage 1. Evaluate Stage 2 definition support and context coverage, Stage 3 candidate recall versus adjudicated semantic equivalence and mapping correctness/coverage, and Stage 4 supported changes, omissions recovered, unsupported changes, and information preserved. Keep each arm's canonical registry isolated. Pilot B requires its own references, approval, run manifest, and budget.

## Matching and adjudication rules
Draft references narrative-only. Match events by occurrence, core semantic predicate, participant roles, status/modality/polarity, and compatible exact evidence; allow one-to-many decompositions when equivalent and record partial/ambiguous matches. Do not score a canonical predicate as correct solely because labels or definitions are similar. Relation matching requires compatible endpoints, meaning, direction, and evidence. Blinded shuffled outputs are preferred. Maintain adjudication rows independently from the reference annotations.

## Measures
Pilot A: event support and reference coverage; actor/source attribution; realization status/modality/polarity; relation support/meaning/direction/endpoints and reference interaction coverage; evidence-localization-only losses; schema/registry failures; graph integrity; attempts/tokens/latency/cost. Keep every report in the operational denominator and display failure counts. A missing/unusable prediction makes its semantic score `not_evaluated`, not zero; incomplete adjudication also yields `not_evaluated`. No assertion correctness score is computed without an adjudicated prediction.

Pilot B: definition consistency by context key and endpoint signature; candidate-set recall for independently annotated equivalent concepts; canonical mapping correctness and coverage; raw semantic preservation and registry validity; Stage 4 supported additions/corrections, unsupported changes/deletions, and retained assertions. Report per-report numerators/denominators and failures. Do not infer a benefit from larger schemas, fewer mappings, or more refinement operations.

## Limits and leakage
Ten reports are development cases, not independent generalization evidence. Prior exposure history is incomplete. Preserve all incident outcomes in complete graphs. Prediction-specific cutoff views and learned-vocabulary leakage tests are required before graph-learning experiments, not before Pilot A. No semantic performance claim is allowed until independent annotations and eligibility rules are fixed.
