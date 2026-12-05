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

The repository root retains its original files and the separately uploaded `Step 2_SSKG Embeddings and Evaluation/` folder. This directory groups the SSKG construction materials added by our project; the separate Step 2 folder is preserved at the root and is not part of this package.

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

Recorded known cost was **$6.18924435**; **$15.67197** was reserved for unknown usage, not confirmed spending. Semantic quality was not adjudicated. Detailed model × architecture results and token/cost records are in [`Experiment 1`](experiments/01_model_architecture_comparison/README.md); observed and illustrative scale arithmetic is in [`cost scenarios`](experiments/01_model_architecture_comparison/results/cost_scenarios.csv). GPT-6 Luna + Joint was retained for follow-on development as a practical one-call, lower-cost baseline with compatible outputs—not as a quality winner. GPT-6.2 Astra produced higher structural counts in this sample but at substantially higher recorded cost and unknown-usage exposure; it is not characterized as universally superior or inferior.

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

This new folder is a separate copy of the organized Step 1 materials. Existing repository folders and other contributors’ work remain at their original paths. Run commands from this folder. The experiment folders contain design, prompts/configuration, execution scripts, and study outputs. Full source narratives are not duplicated in the new experiment folders. Reproduction requires the exact authorized source sample, the frozen reference annotations, and suitable local API credentials. The original frozen run artifacts and hash manifests remain available in the private research workspace. Do not initiate a new paid run without an explicit current authorization.

```text
Step 1_SSKG Construction/
├── README.md, requirements.txt
├── configs/, docs/, examples/, graph_learning/
├── experiments/ (three development studies and saved results)
├── prompts/, references/, schemas/, scripts/, src/, tests/
└── sample_release/ (existing sample runner and 5,000/109 graph files)
```

## Methodological references

- Yang et al. (2025). [EventRAG: Enhancing LLM Generation with Event Knowledge Graphs](https://aclanthology.org/2025.acl-long.830/), *ACL 2025*, pp. 16967–16979. The present work borrows the event-centric representation idea; it does not reproduce EventRAG's retrieval and generation system.
- Zhang and Soh (2024). [Extract, Define, Canonicalize: An LLM-based Framework for Knowledge Graph Construction](https://aclanthology.org/2024.emnlp-main.548/), *EMNLP 2024*. The present work adapts the separation of extraction, definition, and canonicalization to an evidence-grounded event graph.

## Limitations and next research

The principal remaining issues are semantic fidelity, incomplete/rejected refinement operations, unresolved cross-graph mappings, and registry-count reconciliation. Structural and evidence validators are necessary but insufficient. Independent human reference adjudication and evaluation on previously uninspected reports are required before any larger construction run. Downstream research should separately define outcome labels, observation cutoffs, leakage controls, graph/non-graph baselines, and held-out evaluation. The 100-report scaling experiment has not been run.

## Data access

This is a private, team-only course project repository. BBB source text and derived evidence are sensitive user-submitted content. Do not change the repository to public or redistribute the data outside the project team. See [data access and privacy](docs/data_access_and_privacy.md) and the [BBB Terms of Use](https://www.bbb.org/terms-of-use).

## Included sample-level release

The repository also contains a separate EventRAG-based pipeline for constructing
report-level Scam Strategy Knowledge Graphs (SSKGs). It performs schema-guided
initial extraction, report-level registry and evidence validation, then an
independent LLM review against the complete report. It does not run EventRAG
retrieval or QA, gleaning, conceptual expansion, or graph learning. The reviewed
graphs remain pending human review. The upstream EventRAG reference is pinned to
commit `96a9de960bf4939c7b2d6e7350c5bbc95232517e`.

The implementation and outputs are grouped under
[sample release](sample_release/README.md):

- `sample_release/data/sskg_sample_5000.jsonl` contains 5,000 unique source reports.
- `sample_release/data/raw_sskg_5000.jsonl` contains 5,000 graph records: 4,995 from the
  v4.4.1 run (3,151 marked completed and 1,844 marked failed) and five reused
  development-pilot records.
- `sample_release/data/refined_sskg_109.jsonl` contains 109 second-round LLM-reviewed graph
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


## Dataset v0.1: Stage 1–3 outputs

The frozen 625-report dataset now has a separate [`SSKG_Dataset_v0.1_Stages_1-3/`](SSKG_Dataset_v0.1_Stages_1-3/README.md) folder containing Stage 1 raw graph outputs, Stage 2 semantic definitions and parsed batch results, and Stage 3 canonicalized graphs and mapping results. The original narratives and provider request/response logs are not included. The 625 Stage 4 final graphs remain in the existing sibling `SSKG_Dataset_v0.1_Final_Graphs/` folder. These are automated, unverified research outputs; the repository remains private because derived graphs can contain evidence excerpts and report-derived identifiers.
