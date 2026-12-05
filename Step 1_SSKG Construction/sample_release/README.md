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
data/                the 5,000-report source sample and two graph JSONL files
```

The project data directory contains exactly three JSONL files: the source sample, one raw-graph collection, and one refined-graph collection. The source sample was moved unchanged from the repository root. No per-report folders, manifests, request logs, or correction histories are included in this project folder.

## Installation and use

The runner was checked with Python 3.12.6 and requires Python 3.10 or newer plus a frozen 5,000-row sample manifest containing `report_id`, `source_row_key`, and `narrative_sha256`. The included `data/sskg_sample_5000.jsonl` has `scam_id`, `narrative`, and `psychological_tactics` fields; the runner reads and sends only `scam_id` and `narrative`. It verifies all 5,000 IDs, row keys, and narrative hashes before processing. The sample manifest is not included.

Windows PowerShell:

```powershell
Set-Location "Step 1_SSKG Construction/sample_release"
py -3.12 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
$env:OPENAI_API_KEY = "<set securely in your shell>"

python scripts/run_dataset.py `
  --mode smoke `
  --dataset-jsonl "data\sskg_sample_5000.jsonl" `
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

The repository contains three files under `data/`:

- `sskg_sample_5000.jsonl`: 5,000 unique report narratives and their source metadata.
- `raw_sskg_5000.jsonl`: 5,000 graph records, one per line: 4,995 from the v4.4.1 candidate run (3,151 marked completed and 1,844 failed) plus five reused pilot records. The original representation is preserved; these records are not normalized to the refined `sskg_graph_v1` contract.
- `refined_sskg_109.jsonl`: 109 second-round LLM-reviewed graph drafts, one per line. They are a subset of the 5,000 IDs and remain pending human review. A read-only revalidation against the bundled sample text passed 81 and failed 28 for evidence-span mismatches; 29 graph narrative hashes differ from the bundled narrative hashes. See `../docs/release_verification.md` before interpreting those failures.

The repository is private. The narrative and graph files contain report-derived text and evidence excerpts, and automated screening found possible email/phone strings in some graph records. BBB terms restrict republication and aggregation; private repository access does not grant public redistribution rights. Do not publish these datasets further without applicable permission.

## Data quality and limitations

The pipeline performs schema, identifier, endpoint, and exact evidence-span checks. Those checks do not establish that a graph assertion is semantically correct or complete. First-round automated review outcomes in the local 5,000-report run were 2,045 `llm_reviewed_valid`, 2,949 `validation_failed`, one `parse_failed`, and five reused pilot records pending review. The refined 109-graph set was produced by the second-round correction process but has not been fully human-verified and is not a gold-standard dataset. The current read-only evidence-span recheck found unresolved narrative-version mismatches as described above.

All generated assertions describe reports and allegations; they are not independently verified facts about the named people or organizations. Human review is required before using the graphs as ground truth or for downstream claims.
