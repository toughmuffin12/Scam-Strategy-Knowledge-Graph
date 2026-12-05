# Prompt Change Report

- Baseline: ``prompts/joint_extraction.txt`` (preserved unchanged).
- B prompt: `PROCESS_AWARE_JOINT_PROMPT.md`; researcher source is preserved byte-for-byte in `researcher_prompt_source.txt`.
- The researcher instructions replace only the Joint Extraction task instructions. The original Report ID and narrative placeholder block is appended so the frozen renderer can inject the same input.
- Response schema, model (`gpt-6-luna`), medium reasoning effort, request endpoint/parameters, input narratives, evidence localization, event frame, assembler, and validators are frozen. No extraction output or reference is supplied to B.
- No schema change, deterministic relation completion, repair, or additional extraction pass is introduced.

## Comparison focus

The intervention asks the model to represent process relations more systematically (temporal, interactional, dependency, causal, and other), while preserving uncertainty, event status, evidence, and no-forced-connectivity constraints. Structural increases will not be treated as semantic improvement; candidate relation changes require semantic review.
