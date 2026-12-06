# Stage 1 graph-learning data snapshot

Frozen snapshot date: 2026-12-06. This directory contains 2,238 valid PyTorch Geometric graph objects built exclusively from original Stage 1 EventRAG SSKGs, with local 384D MiniLM features for original node descriptions and predicates. Graph topology, directed edges, parallel edges, node/edge attributes, event status, and source IDs are preserved.

The `subgraphs/` directory contains 18,953 deduplicated Relation-Guided Subgraph Extraction candidates as lightweight references to source report, node, and edge IDs, rather than duplicated tensors. Candidate coverage is 2,227/2,238 reports (99.51%).

The graph manifest and source hashes retain source lineage and narrative hashes. `outcome_features_included` is false for every graph; outcome labels and Psychological Tactic labels are not included in this package. Narratives are not separately exported, although graph descriptions/evidence remain part of the graph objects.

This is a snapshot of the currently available portion of the 5,000-report study sample, not a completed 5,000-report dataset. The exact sample-frame SHA-256 is recorded in `publication_manifest.json`. See that manifest and `validation_summary.json` for counts and integrity checks. Load graph objects with PyTorch using `torch.load(path, map_location="cpu", weights_only=False)` in a trusted local environment; `torch_geometric` is required.
