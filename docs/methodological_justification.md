# Methodological justification from the completed development studies

All studies use the same ten development narratives. Results are exploratory. The 303-item reference set (170 event items, 133 relation items) is researcher-accepted and LLM-assisted, but remains pending independent human review. The studies therefore report structural and execution results, not semantic precision, recall, F1, or verified semantic superiority.

## Model and extraction architecture comparison

Pilot A compared GPT-4o mini, GPT-5.6 Luna, GPT-6 Luna, and GPT-6.2 Astra under Joint and Two-Pass extraction: 80 target graphs and 120 logical calls. Twelve graphs were complete and 68 partial; total endpoint attempts, including two posted attempts with unknown response/usage, were 123. Recorded usage was 219,198 prompt, 455,755 completion, and 88,960 reasoning tokens. Known estimated cost was $6.18924435; $15.67197 was reserved for unknown usage and is not confirmed expenditure.

Across the 40 Joint graphs, 4 were structurally complete; across 40 Two-Pass graphs, 8 were complete. Mean assembled total edges were 33.83 and 46.35 respectively. This does not establish that Two-Pass is semantically better: relation support and reference coverage were not adjudicated. Two-Pass also uses more logical calls per report. The subsequent process-aware intervention was selected as a controlled one-prompt change to the Joint arm, not because Joint had been shown to be semantically superior.

GPT-6 Luna was used for subsequent development as a pragmatic cost/continuity choice, not as a universal quality winner. Recorded cost across its 20 outputs was about $0.0900; GPT-6.2 Astra produced stronger graph counts and more complete outputs in this sample, but recorded known cost was about $5.9104 plus $15.672 unknown-usage reserve. No semantic comparison can support a model quality ranking yet.

## Process-aware Joint Extraction

On the paired ten-report comparison, A and B each produced two complete and eight partial graphs. B had more event-to-event relations on average both before assembly (12.5 vs 4.7) and after assembly (11.0 vs 4.0). Mean isolated-event ratio decreased from 0.597 to 0.139, and mean largest event-component ratio increased from 0.241 to 0.560. Event assembly retention decreased slightly (0.993 to 0.969); event-relation assembly retention was 0.853 vs 0.885. These structural changes motivate the current process-aware extraction emphasis, but do not show that the additional edges are supported or correct. The semantic review template remains blank.

Recorded A/B costs were $0.0900143 and $0.04849675. Usage was 83,858 vs 114,905 tokens. These recorded cost values are retained as reported; they are not a new invoice reconciliation. B's greater structural connectivity is not treated as a semantic gain absent adjudication.

## End-to-end construction Pilot B

Pilot B processed the ten frozen Process-Aware graphs through Stages 2–4. It produced 449 semantic definitions and 451 final mapping records (the Stage 3 registry counts differ; see limitations). Four refinement transactions were applied, five rejected after local evidence/transaction checks, and one skipped because its frozen Stage 1 graph already failed validation. Nine final graphs passed structural/evidence validation and one did not. This demonstrates an integrated workflow, not faithful extraction. 37 HTTP attempts were recorded; known estimated cost was $0.1385446 and unknown-usage reserve was $0.0703803, total exposure $0.2089249 against the approved $1 cap. MiniLM ran locally on CPU; there were no embedding API requests.

The R-GCN smoke test completed a forward/backward pass on ten graph objects and returned ten 32-dimensional outputs. This is a software-interface check, not trained or scientifically validated strategy representations.
