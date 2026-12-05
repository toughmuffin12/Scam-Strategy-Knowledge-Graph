# Scam Strategy Knowledge Graph Construction

**Research development repository** for constructing incident-level Scam Strategy Knowledge Graphs (SSKGs) from BBB scam reports and studying their potential use in graph learning. The current four-stage method is a development version built and tested on ten shared development narratives. It is **not** an independently validated production system, and the repository must remain private and team-only.

## Research objective

An SSKG represents reported scam-related events, participants, claims, actions, resources, and evidence-supported relationships as a directed heterogeneous graph. The research aims to discover recurring process patterns across incidents and later evaluate graph-level representations for unsupervised strategy clustering and supervised outcome prediction. Construction does not assume a predefined scam-strategy ontology, and reported allegations are not treated as verified external facts.

## Current construction framework

```mermaid
flowchart LR
  N[Original narrative] --> S1[1. Process-aware event-centric extraction]
  S1 --> S2[2. Semantic knowledge definition]
  S2 --> S3[3. Cross-graph canonicalization]
  S3 --> S4[4. Evidence-grounded refinement]
  N --> S4
  S4 --> G[Refined, traceable incident SSKGs]
  G --> X[Downstream graph-learning export]
```

The graph-learning interface is a downstream data interface, not a fifth construction stage. Stage 1 is EventRAG-inspired in its event-centric graph representation; the project does **not** run EventRAG's RAG retrieval/QA pipeline. Stages 2 and 3 are EDC-inspired; the official EDC source code is not embedded in this repository. The exact Event Frame and relation contracts are documented in [graph representation](docs/graph_representation.md) and enforced by `schemas/`.

The current extractor separates report-specific Event instances from Entities. It records assertion source, realization, modality, polarity, exact evidence, and provenance. Performed communication acts (such as requests and promises) are distinguished from the actions they request or promise. The implemented Two-Pass architecture extracts an event/entity inventory first and constructs directed relations against accepted IDs second. The process-aware Joint prompt is retained as a separately evaluated single-call variant.

## Empirical development findings

All three studies reused the same ten development reports. The 303 reference items (170 event and 133 relation drafts) are researcher-accepted, LLM-assisted annotations pending independent human review. No semantic precision, recall, F1, or generalization result is claimed.

### Model and extraction architecture comparison

Pilot A compared four models and Joint/Two-Pass extraction: 80 graphs, 120 logical calls. The two unknown posted attempts are included in 123 total endpoint attempts; two separate filesystem request-write failures happened before transmission.

| Architecture (40 graphs each) | Complete | Partial | Mean event-event relations before / after assembly | Mean isolated-event ratio |
|---|---:|---:|---:|---:|
| Joint | 4 | 36 | 6.05 / 5.40 | 0.518 |
| Two-Pass | 8 | 32 | 7.73 / 6.95 | 0.382 |

Recorded known cost was **$6.18924435**; **$15.67197** was reserved for unknown usage, not confirmed spending. Semantic quality was not adjudicated. Detailed model × architecture results and token/cost records are in [`Experiment 1`](experiments/01_model_architecture_comparison/README.md); observed and illustrative scale arithmetic is in [`cost scenarios`](experiments/01_model_architecture_comparison/results/cost_efficiency_and_scale_scenarios.csv). GPT-6 Luna + Joint was retained for follow-on development as a practical one-call, lower-cost baseline with compatible outputs—not as a quality winner. GPT-6.2 Astra produced higher structural counts in this sample but at substantially higher recorded cost and unknown-usage exposure; it is not characterized as universally superior or inferior.

### Process-aware Joint Extraction

| Metric (10 reports per arm) | Existing Joint A | Process-aware Joint B |
|---|---:|---:|
| Complete / partial graphs | 2 / 8 | 2 / 8 |
| Mean event-event relations before / after assembly | 4.7 / 4.0 | 12.5 / 11.0 |
| Mean isolated-event ratio | 0.597 | 0.139 |
| Mean largest event-component ratio | 0.241 | 0.560 |
| Event/event-relation assembly retention | 0.993 / 0.853 | 0.969 / 0.885 |
| Recorded cost | $0.0900143 | $0.04849675 |
| Prompt + completion tokens | 83,858 | 114,905 |

These are structural observations. Added edges or connectivity can represent supported process information or unsupported claims; narrative review is required. The figure summarizes the structural changes only.

![Structural comparison of process-aware extraction](docs/figures/process_aware_structural_comparison.svg)

### End-to-end construction pilot

| Result | Pilot B (10 frozen graphs) |
|---|---:|
| Stage 2 definitions | 449 |
| Stage 4 applied / rejected / skipped | 4 / 5 / 1 |
| Final graphs passing / failing structural-evidence validation | 9 / 1 |
| Final nodes / edges | 236 / 450 |
| API attempts | 37 |
| Known cost / unknown-usage reserve | $0.1385446 / $0.0703803 |
| Local MiniLM embedding API requests | 0 |

The R-GCN interface passed a forward/backward software smoke test on the ten graph objects, producing a 10 × 32 output. This was not training or a validated scam-strategy representation. Stage 3 and final schema registry counts differ and remain unreconciled. See [`Experiment 3`](experiments/03_end_to_end_construction/README.md) and [limitations](docs/limitations.md).

## Example graphs

The repository includes exact Stage 1, canonicalized, and final graph artifacts for the ten-report Pilot B inside [`Experiment 3 results`](experiments/03_end_to_end_construction/results/). They are derived from user-submitted narratives and can contain contact information; keep this repository private and do not redistribute them. A small, separately labeled synthetic schema illustration is available in [`examples/`](examples/README.md).

## Install and offline verification

Python 3.11+ is recommended. Create an isolated environment and install dependencies:

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

Run the offline regression tests (no API requests):

```powershell
$env:PYTHONPATH = "src;experiments/pilot_001;experiments/01_model_architecture_comparison;experiments/01_model_architecture_comparison/src;experiments/03_end_to_end_construction;experiments/03_end_to_end_construction/src"
python -m pytest tests experiments/01_model_architecture_comparison/tests -q
```

On non-Windows systems, use `PYTHONPATH=src:experiments/pilot_001:experiments/01_model_architecture_comparison:experiments/01_model_architecture_comparison/src:experiments/03_end_to_end_construction:experiments/03_end_to_end_construction/src`.

## Reproducibility and project structure

The experiment folders contain design, prompts/configuration, execution scripts, and study outputs. Full source narratives are not duplicated in the new experiment folders. Reproduction requires the exact authorized source sample, the frozen reference annotations, and suitable local API credentials. The original frozen run artifacts and hash manifests remain available in the private research workspace. Do not initiate a new paid run without an explicit current authorization.

```text
SSKG-Construction/
├── README.md
├── docs/                 # methodology, representation, justification, limits
├── src/                  # Event Frame assembler, validators, stages 2–4
├── prompts/              # frozen extraction, definition, canonicalization, refinement
├── schemas/              # versioned strict response and graph schemas
├── configs/              # sanitized model/experiment settings
├── examples/             # synthetic illustration; Pilot B data is internal-only
├── experiments/
│   ├── 01_model_architecture_comparison/
│   ├── 02_process_aware_extraction/
│   └── 03_end_to_end_construction/
├── graph_learning/       # downstream interface notes
├── scripts/              # offline figure generation and validation helpers
├── tests/                # offline regression suite
└── Step 1_SSKG Construction using EventRAG/  # prior team contribution
```

## Methodological references

- Yang et al. (2025). [EventRAG: Enhancing LLM Generation with Event Knowledge Graphs](https://aclanthology.org/2025.acl-long.830/), *ACL 2025*, pp. 16967–16979. The present work borrows the event-centric representation idea; it does not reproduce EventRAG's retrieval and generation system.
- Zhang and Soh (2024). [Extract, Define, Canonicalize: An LLM-based Framework for Knowledge Graph Construction](https://aclanthology.org/2024.emnlp-main.548/), *EMNLP 2024*. The present work adapts the separation of extraction, definition, and canonicalization to an evidence-grounded event graph.

## Limitations and next research

The principal remaining issues are semantic fidelity, incomplete/rejected refinement operations, unresolved cross-graph mappings, and registry-count reconciliation. Structural and evidence validators are necessary but insufficient. Independent human reference adjudication and evaluation on previously uninspected reports are required before any larger construction run. Downstream research should separately define outcome labels, observation cutoffs, leakage controls, graph/non-graph baselines, and held-out evaluation. The 100-report scaling experiment has not been run.

## Data access

This is a private, team-only course project repository. BBB source text and derived evidence are sensitive user-submitted content. Do not change the repository to public or redistribute the data outside the project team. See [data access and privacy](docs/data_access_and_privacy.md) and the [BBB Terms of Use](https://www.bbb.org/terms-of-use).

---

## Earlier standalone prototype and EventRAG sample release
LLM-assisted construction and validation of one scam strategy graph per report.
The current scope excludes graph learning and outcome prediction.

The script follows five steps: load descriptions, ask the LLM for nodes and
edges, save the result as JSON, validate it, and build a NetworkX graph.
`load_reports`, `extract_report`, `validate_graph`, and `build_graph` implement
these steps; `main` previews descriptions or extracts graphs using `RUN_API`.

## Setup

Use the existing project environment:

```sh
uv pip install --python .venv/bin/python openai pydantic networkx
```

## Local Ollama Pilot

`ollama_knowledge_graph.py` is a separate local option. The OpenAI script is
unchanged. Both use the same psychological tactic categories, schema, and
validation checks. Importing the shared code does not run OpenAI extraction.

Install Ollama from https://ollama.com/download and launch the app. Download
the model once (a several-GB download):

```sh
ollama pull qwen2.5:3b
```

Set `RUN_LOCAL = False` to preview the sample without running a model:

```sh
.venv/bin/python ollama_knowledge_graph.py
```

After reviewing it, set `RUN_LOCAL = True` in the local script and run the same
command. Ollama must be running. `SAMPLE = 0.0001` selects 0.01% (about 61
nonblank reports), reproducibly using `RANDOM_SEED`. Requests go to `localhost:11434`; no API key or cloud
service is used. No additional Python packages beyond the shared dependencies
are needed. Local inference may take several minutes per description.

The 3B model is a faster, potentially less accurate alternative to 7B. Compare
quality and retries on a small sample before scaling. The model stays loaded
for 30 minutes between calls; each attempt prints runtime and tokens/second.
On Apple Silicon, Ollama automatically uses Metal GPU acceleration. Run
`ollama ps` during extraction and inspect the PROCESSOR column to verify it.

The bounded-generation run uses `outputs/sskg_ollama_3b_bounded`, separate from
previous results. `MAX_OUTPUT_TOKENS = 2048` limits generation per attempt, and
the prompt requests concise labels and short but sufficient evidence quotes.
Output ending at the token limit is logged as a failure, even if it is valid JSON,
because it may be incomplete. Compare graph coverage with earlier runs; increase
the limit for long reports rather than treating truncated graphs as valid.

Results can be
checked with `validate_file` as described below. If a structured graph fails
the automated checks, Ollama gets one correction attempt with the errors.
During correction, node evidence can be repaired and the JSON schema restricts each
relation to source and target IDs of the allowed types. This prevents invalid
endpoint directions but does not establish semantic accuracy or completeness.
A second invalid graph is logged in `failures.jsonl` and processing continues.
Request timeouts and connection failures are also logged with their error type,
so they can be distinguished from validation failures. The request timeout stays
at `REQUEST_TIMEOUT = 120` seconds; a timed-out request may still be running in Ollama.
Rerunning skips existing results only when their report, model, and backend
match; failed reports are retried. Keep sample settings unchanged when resuming.
For a different model, prompt, or extraction configuration, choose a new `OUTPUT`
folder. Model output still needs independent manual validation.

## OpenAI Pilot

The settings at the top of the script control the workflow:

```python
RUN_API = False
LIMIT = 4
```

Run the script to preview up to four complete descriptions locally, without API calls:

```sh
.venv/bin/python llm_knowledge_graph.py
```

Read the descriptions and independently annotate their components and relationships
before viewing model output. Inspect for personal information and confirm permission
before sending text to an API. Set `OPENAI_API_KEY` securely in your environment;
never put it in source code or share it in chat.

To extract graphs, set `RUN_API = True` in the script.
`MODEL` selects a structured-output-compatible model. Then run the same command:

```sh
.venv/bin/python llm_knowledge_graph.py
```

Each JSON artifact contains the original description and a typed, directed graph.
Actors, claims, events, actions, resources, and channels remain local to each report.
Requested actions are distinguished from completed actions.
Psychological tactics are explicit nodes connected to the claims, events, or
actions that express them and the actions they attempt to induce:

```text
Claim: Account closes today -> expresses_tactic -> Tactic: Urgency and Scarcity
Tactic: Urgency and Scarcity -> motivates_action -> Action: Send payment
```

The nine category names match the CSV's `PT_names`: Authority and Impersonation,
Consistency, Fear and Intimidation, Liking, Phantom Riches, Pretext and Trust,
Reciprocity, Social Proof, and Urgency and Scarcity. Their definitions in the
script are working extraction guidance, not verified PsyScam annotation guidelines.
Only descriptions are sent to the LLM; existing tactic labels are not input.
Keep those labels separate for comparison, and verify their provenance before
treating them as human ground truth. Review tactic evidence and action links
manually: a valid category and a matching quote do not prove a correct interpretation.

Results are saved as `report_1.json`, `report_2.json`, and so on. Existing files
are never overwritten. For another run, change `OUTPUT` to a new folder.
There is no automatic caching.
Artifacts are sensitive, contain allegations rather than verified facts, and are
saved under outputs/sskg. No evalhub MCP is used.

## Validation

Extraction automatically validates each saved graph. To check a saved file again,
call `validate_file` from a Python session using the project environment:

```python
from llm_knowledge_graph import validate_file

graph = validate_file("outputs/sskg/report_1.json")
print(graph.number_of_nodes(), graph.number_of_edges())
```

Validation is local and does not call the LLM. Run the offline tests with:

```sh
.venv/bin/python -m unittest -v test_llm_knowledge_graph
```

Automated checks cover schema, unique node IDs, edge references, endpoint types,
canonical tactic category names, and exact evidence quotes. Invalid extraction artifacts are retained for inspection,
but graph construction fails. Empty graphs are allowed and need manual review.

These checks do not prove that a quote supports an interpretation or detect missing
facts. Compare nodes and edges with independent human annotations for semantic
accuracy, completeness, direction, action status, and polarity. Defining annotation
and matching rules for precision, recall, and F1 is the next stage; this script does
not yet compute those metrics. The ontology is a starter subset, not the complete
28-component/14-relation candidate ontology described in the midterm slides.

## Step 1: SSKG Construction using EventRAG

The repository also contains a separate EventRAG-based pipeline for constructing
report-level Scam Strategy Knowledge Graphs (SSKGs). It performs schema-guided
initial extraction, report-level registry and evidence validation, then an
independent LLM review against the complete report. It does not run EventRAG
retrieval or QA, gleaning, conceptual expansion, or graph learning. The reviewed
graphs remain pending human review. The upstream EventRAG reference is pinned to
commit `96a9de960bf4939c7b2d6e7350c5bbc95232517e`.

The implementation and outputs are grouped under
[Step 1 SSKG Construction using EventRAG](<Step 1_SSKG Construction using EventRAG/README.md>):

- `data/sskg_sample_5000.jsonl` contains 5,000 unique source reports.
- `data/raw_sskg_5000.jsonl` contains 5,000 graph records: 4,995 from the
  v4.4.1 run (3,151 marked completed and 1,844 marked failed) and five reused
  development-pilot records.
- `data/refined_sskg_109.jsonl` contains 109 second-round LLM-reviewed graph
  drafts, all pending human review. A read-only revalidation against the bundled
  sample narratives passed 81 and failed 28 for exact evidence offsets (128
  node and 51 edge span errors). The graph narrative hash differs from the
  bundled sample hash for 29 reports, so those offset failures require source
  version reconciliation before being interpreted as graph errors.

The raw graphs retain their original first-round representation and are not
normalized to the refined `sskg_graph_v1` contract. The report runner uses the
sample's report ID and narrative fields; psychological-tactic labels are not
sent to the extraction model. These private-repository artifacts include
narrative-derived evidence and may contain contact details. Structural checks do
not establish semantic correctness or grant permission for public redistribution.

## Release verification

The file inventory, privacy boundaries, offline test result, and known limitations are recorded in [release verification](docs/release_verification.md). File hashes are listed in [the release hash manifest](docs/release_hash_manifest.json).
