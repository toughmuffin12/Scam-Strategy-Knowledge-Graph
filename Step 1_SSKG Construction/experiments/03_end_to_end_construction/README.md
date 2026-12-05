# Experiment 3 — Stage 2–4 end-to-end construction pilot

**Question.** Can semantic definition, cross-graph canonicalization, evidence-grounded refinement, and graph-learning export be integrated over the ten frozen Process-Aware Stage 1 graphs?

**Execution.** GPT-6 Luna, medium reasoning, strict JSON Schema; local `sentence-transformers/all-MiniLM-L6-v2` on CPU; no embedding API requests; one bounded refinement call per report and incremental definition/canonicalization for accepted semantic deltas. The Stage 1 baseline was not regenerated.

**Results.** 449 semantic definitions; 451 final mapping records. Four refinement transactions applied, five rejected by evidence/transaction validation, one skipped due to pre-existing Stage 1 validation errors. Nine final graphs passed structural/evidence validation and one failed. 37 HTTP attempts; known estimated cost $0.1385446, unknown-usage reserve $0.0703803 (combined $0.2089249 of $1). The R-GCN forward/backward smoke test returned `(10, 32)`; no model was trained.

**Artifacts.** `results/stage1_raw/`, `results/canonicalized_graphs/`, and `results/final_graphs/` contain exact report graphs. Stage 2/3 batch responses, registries, Stage 4 proposals/failures, validation, graph-learning smoke, and usage records are retained. Full request payloads and original input narratives are not replicated; they remain in the local frozen run workspace. Evidence-bearing model output files may include contact details, so this repository must remain private and team-only.

**Limitations.** Graph validation does not certify semantics. Five refinement rejections, one input skip, one final graph validation failure, unresolved canonical decisions, and inconsistent registry counts remain. See `docs/limitations.md` and `results/PILOT_B_FINAL_REPORT.md`.

**Reproduction.** Supply the matching frozen Stage 1 graph/text inputs and local credentials, verify the recorded hashes/configuration, then use `run_pilot_b.py`. It has a $1/100-attempt guard in the archived run script; do not edit the frozen config or run on a different corpus as a reproduction. No API request is initiated by this repository preparation.
