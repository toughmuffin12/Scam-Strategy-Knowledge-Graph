# SSKG-based Scam Strategy Discovery

## Motivation and objectives

This course project studies whether scam reports can be represented as event-centric graphs and whether recurring local behavioral organization can be discovered without prescribing strategy categories. The current work is exploratory: it prepares graph representations and compares subgraph learning baselines; it does not establish validated strategy classes or predictive performance.

## Six-component framework

1. **Process-Aware Knowledge Extraction (EventRAG-inspired):** process-aware Stage 1 events, participants, statuses, and directed relations; frozen prompt/schema and a 10-report structural comparison are included.
2. **Semantic Graph Representation:** original Stage 1 node descriptions and relation predicates are encoded with local MiniLM; categorical attributes and directed multigraph structure remain explicit.
3. **Event-Centric Subgraph Extraction:** 1-hop and 2-hop event-centered neighborhoods retain associated entity context and source evidence.
4. **Self-Supervised Graph Learning:** semantic pooling baseline and a feature-perturbed GINE contrastive baseline.
5. **Recurring Strategy Pattern Discovery:** exploratory clustering and UMAP comparisons over subgraph embeddings.
6. **Strategy Interpretation and Evaluation:** representative graphs and narrative evidence are prepared for later review; independent semantic evaluation remains open.

## Current implementation and preliminary results

The graph-learning release contains 625 original Stage 1 graphs and 625 PyG-compatible graph records. Event-centered extraction produced 8,799 1-hop and 8,799 2-hop subgraphs. The exploratory GINE clusters have higher cosine silhouette than the semantic-pooling baseline in this run, but this does not show that they capture scam strategies rather than topic, extraction regularities, or other structure. There are no reference strategy labels; outcomes are excluded from model features. See `results/03_subgraphs/EXPLORATION_REPORT.md` and `results/04_06_learning/EXPLORATORY_REPORT.md`.

## Reproduction

Use Python 3.11+ and install `requirements.txt`. Local MiniLM weights must already be available; graph embedding scripts use `local_files_only=True` and make no API calls. From this directory, the frozen results are already included. To rebuild representations, run `python methodology/02_semantic_graph_representation/build_stage1_graph_learning.py`; then run `python methodology/03_event_centric_subgraphs/extract_strategy_subgraphs.py`; then `python methodology/04_self_supervised_graph_learning/learn_and_cluster.py`. Reproduction writes to separate `reproduced/` subdirectories and does not overwrite released outputs.

## Data and privacy

The Stage 1 graphs contain user-submitted BBB report-derived content, entity labels, and evidence excerpts. This repository is private. Do not publish or redistribute the data or make the repository public without confirming dataset rights and reviewing sensitive information. No credentials are included. Outcome metadata, when available outside Stage 1, is not part of learning inputs.

## Status

Completed extraction artifacts, original Stage 1 graph data, MiniLM features, subgraph indices, pooling/GINE representations, exploratory clusters, UMAP figures, and representative subgraphs are included. The GINE, clustering, and interpretation approach are preliminary starting points for teammates—not finalized methodology. Open choices are listed in `RESEARCH_ROADMAP.md`.
