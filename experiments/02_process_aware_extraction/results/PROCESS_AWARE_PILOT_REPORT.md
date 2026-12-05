# Process-Aware Joint Extraction: Pilot A Comparison

## Execution

Configuration A reuses the frozen GPT-6 Luna Joint Extraction outputs. Configuration B used the researcher-supplied process-aware prompt on the same ten narratives, with the same model, medium reasoning effort, strict response schema, evidence localization, assembler, and validators. No prior graph or reference annotation was sent to B. Exactly ten logical calls were made; there were no retries, no unknown-usage calls, and no output token limit.

## Structural results

See `STRUCTURAL_COMPARISON.csv`, `PER_REPORT_COMPARISON.csv`, and `RELATION_FAMILY_COMPARISON.csv`. Graph states: A complete/partial = 2/8; B complete/partial = 2/8. These counts describe structural assembly status only. Relation counts and connectivity are not semantic quality scores.

Automated `RELATION_CHANGE_INVENTORY.csv` matches event-to-event relations by exact endpoint labels, family, and raw predicate. Added/removed/modified labels are provisional; event decomposition and equivalent representations can create apparent differences. Human review must decide whether each change reflects an omission, a valid alternative representation, or a semantic error.


Aggregate structural observations (not semantic scores): event nodes A/B = 158/153; entity nodes = 86/83; event-to-event relations before assembly = 47/125 and after assembly = 40/110; event-to-entity relations = 340/359; entity-to-entity relations = 3/2. Mean isolated-event ratios = 0.597/0.139; mean largest event-component ratios = 0.241/0.560. A/B both had 2 complete and 8 partial graphs. The relation-change inventory contains 150 provisional candidates (110 candidate_added, 40 candidate_removed); all need human review.

## Semantic evaluation status

The 303 reference items (170 events, 133 relations) remain researcher-accepted, LLM-assisted drafts pending independent human review. `SEMANTIC_REVIEW_TEMPLATE.csv` leaves all decisions blank. Event coverage, assertion support, actor/status accuracy, relation meaning/direction, and redundancy are therefore not reported as scores.

## Usage

`COST_COMPARISON.csv` reports logged requests, tokens, and recorded usage cost. A and B cost are actual recorded amounts; no cumulative spend or HTTP attempt cap was used. The request output-length limit was omitted.

## Limitations

This is a ten-report exploratory comparison. Structural completeness can be affected by unchanged registry/evidence constraints and is not evidence that process relations are correct. Do not adopt the prompt as production methodology without semantic review of the blinded paired materials and adjudicated references.
