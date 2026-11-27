# EventRAG-based Scam Strategy Knowledge Graphs

This repository contains a report-level pipeline for constructing Scam Strategy Knowledge Graphs (SSKGs) from narrative reports. It adapts EventRAG's event-centric knowledge-construction approach to preserve report-local actors, event instances, action status, directed relations, and source evidence. It does not claim to discover validated scam strategies or to perform graph learning.

The SSKG runner is a separate extraction and review pipeline: it makes one schema-guided initial extraction, registers and validates the candidate graph, then sends the complete report and candidate graph to an independent LLM review stage. The saved graph remains pending human review. The runner does not execute EventRAG retrieval or QA, gleaning, conceptual expansion, embeddings, or canonicalization.

## Workflow

```mermaid
flowchart LR
    A[Original report] --> B[Schema-guided initial extraction]
    B --> C[Report-level registry and evidence validation]
    C --> D[Candidate SSKG]
    A --> E[Independent LLM review of full report]
    D --> E
    E --> F[sskg_graph_v1 validation]
    F --> G[LLM-reviewed graph, pending human review]
```

The code follows the SSKG implementation frozen for the first-round study run. The upstream EventRAG reference was pinned at commit `96a9de960bf4939c7b2d6e7350c5bbc95232517e`; this repository's runner is the report-grounded SSKG adapter, not the upstream RAG query implementation.

## Repository structure

```text
src/sskg_pipeline/   request contract, extraction stage, registry, graph validator
scripts/             resumable sample runner and independent review stage
prompts/             frozen extraction and review prompts
schemas/             extraction, review-response, and SSKG graph schemas
configs/             relation-normalization registry
tests/               offline request, schema, prompt, and graph checks
requirements.txt     minimal Python dependencies
```

Pre-existing repository files and outputs were retained. This consolidation adds no BBB narratives or SSKG datasets. In particular, it does not alter the pre-existing `sskg_sample_5000.jsonl` file.

## Installation and use

The runner was checked with Python 3.12.6 and requires Python 3.10 or newer plus an authorized local copy of both the narrative JSONL and its frozen 5,000-row sample manifest. Those BBB source materials are not included in this consolidation. The input JSONL must use `scam_id` and `narrative` fields; the manifest must contain `report_id`, `source_row_key`, and `narrative_sha256`. The runner verifies all 5,000 IDs, row keys, and narrative hashes before processing.

Windows PowerShell:

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
$env:OPENAI_API_KEY = "<set securely in your shell>"

python scripts/run_dataset.py `
  --mode smoke `
  --dataset-jsonl "C:\path\to\authorized-sample.jsonl" `
  --sample-manifest "C:\path\to\sample-frame-manifest.csv" `
  --output-dir "C:\path\to\new-output" `
  --workers 1
```

After inspecting the smoke output, use `--mode all` for the supplied manifest. Each report is checkpointed; existing terminal report statuses are reused when resuming the same output directory. The runner does not hardcode the historical five reused pilot IDs: a fresh output treats every manifest row as pending. Reproducing the historical artifact set requires restoring its original checkpoints and reused pilot artifacts. Use a new output directory when changing model, prompt, schema, or input sample. The configured generation model is `gpt-4o-mini`, with `max_tokens=4096`; temperature and `top_p` are omitted. Connection/read/write/pool timeouts are 10/180/60/60 seconds, with at most two attempts for the configured transient HTTP statuses. Read timeouts are recorded as unknown and are not retried.

The exact command-line interface can be inspected without credentials or API calls:

```powershell
python scripts/run_dataset.py --help
```

## Datasets

The local study records contain 5,000 unique report IDs. The first-round export comprises 4,995 candidate graph files plus five reused pilot graph artifacts. The local source-crosschecked refined set contains 109 unique graphs; all 109 passed the recorded structural and evidence checks, and all remain pending human review. The 109 refined IDs are contained in the 5,000-report sample.

Neither dataset is bundled in this consolidation. BBB terms restrict use and prohibit republication and aggregation without an applicable grant or permission. Obtain and document redistribution permission before releasing the narratives or narrative-derived graphs. The pre-existing repository assets were not removed or rewritten.

## Data quality and limitations

The pipeline performs schema, identifier, endpoint, and exact evidence-span checks. Those checks do not establish that a graph assertion is semantically correct or complete. First-round automated review outcomes in the local 5,000-report run were 2,045 `llm_reviewed_valid`, 2,949 `validation_failed`, one `parse_failed`, and five reused pilot records pending review. The refined 109-graph set was source-crosschecked and structurally/evidence validated, but it has not been fully human-verified and is not a gold-standard dataset.

All generated assertions describe reports and allegations; they are not independently verified facts about the named people or organizations. Human review is required before using the graphs as ground truth or for downstream claims.
