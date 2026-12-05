# Experiment 1 — model and extraction architecture comparison

**Question.** How do four generation models and Joint vs Two-Pass extraction behave on a fixed ten-report development set?

**Design.** GPT-4o mini, GPT-5.6 Luna, GPT-6 Luna, and GPT-6.2 Astra; 10 reports × 2 architectures each; strict schemas and common assembler/validators; 80 graph outputs and 120 logical calls. The reports and reference drafts are not included in the public artifacts; the private team repository contains the original study context. The configuration records are sanitized of local paths and per-narrative hashes.

**Metrics.** The published `results/` tables contain structural output counts, relation-family counts, assembly retention, graph connectivity, completion status, token usage, and recorded cost/reserve. Reference coverage, semantic support, and human judgments are marked `not_evaluated` because the 303 LLM-assisted drafts (170 event, 133 relation) were not independently adjudicated. These values are not precision/recall/F1.

**Main observations.** 12 complete and 68 partial graphs; Joint had 4/40 complete, Two-Pass 8/40. Two-Pass averaged 46.35 edges vs 33.83 for Joint. GPT-6.2 Astra had higher structural counts but substantially higher recorded cost and unknown-usage reserve. These observations do not rank semantic quality. GPT-6 Luna + Joint was retained as a practical follow-on development baseline for cost and one-call experimental control, not as a universal winner.

**Usage and costs.** 123 endpoint attempts including two posted unknown attempts; 120 HTTP 200, one HTTP 504, and two unknown. Known estimated cost $6.18924435; unknown-usage reserve $15.67197, not confirmed spend. Latency and cache-specific usage are unavailable in the reconciled aggregate ledger.

**Reproduction.** Install requirements, provide the authorized frozen input and reference files through local configuration, verify their hashes, then run the existing frozen scripts. No data or approval file is included. The source scripts contain no credentials; paid calls require an explicit current researcher authorization. Do not use the blank templates as reference answers.

## Cost and scale arithmetic

`results/cost_efficiency_and_scale_scenarios.csv` records the observed Pilot A accounting totals and explicitly labeled linear arithmetic examples for 100 reports/graphs. The arithmetic is not a provider quote, forecast, spending cap, or upper bound. Unknown-usage reserves are not confirmed charges. Pilot B stages 2–4 may scale nonlinearly as the semantic vocabulary and refinement workload grow; its 100-graph row is only a tenfold illustration.
