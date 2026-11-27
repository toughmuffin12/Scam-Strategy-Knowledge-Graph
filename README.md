# Scam-Strategy-Knowledge-Graph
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
[`Step 1_SSKG Construction using EventRAG/`](<Step 1_SSKG Construction using EventRAG/>):

- `data/sskg_sample_5000.jsonl` contains 5,000 unique source reports.
- `data/raw_sskg_5000.jsonl` contains 5,000 first-round graph objects: 4,995
  candidate graphs and five reused pilot graphs.
- `data/refined_sskg_109.jsonl` contains 109 source-crosschecked graphs. Their
  IDs are a subset of the 5,000 reports; all passed structural and evidence
  validation and remain pending human review.

The raw graphs retain their original first-round representation and are not
normalized to the refined `sskg_graph_v1` contract. The report runner uses the
sample's report ID and narrative fields; psychological-tactic labels are not
sent to the extraction model. These private-repository artifacts include
narrative-derived evidence and may contain contact details. Structural checks do
not establish semantic correctness or grant permission for public redistribution.
