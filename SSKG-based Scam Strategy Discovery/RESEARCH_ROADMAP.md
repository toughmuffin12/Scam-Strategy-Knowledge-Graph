# Research Roadmap

Completed items are distinguished from open choices. The current pipeline is a reproducible exploratory baseline.

## Completed components

- Process-aware Stage 1 extraction artifacts and structural evaluation for 10 reports.
- 625 original Stage 1 graphs and Stage 1-only MiniLM/PyG representation.
- 1-hop and 2-hop event-centered subgraph references with linked entity context.
- Mean semantic pooling and a four-epoch self-supervised GINE baseline.
- Exploratory KMeans/UMAP results and representative subgraphs with source evidence excerpts.

## Open methodological choices

### Event-centric subgraph selection

Compare radius-based Event–Event neighborhoods with directed event paths, relation-constrained neighborhoods, and adaptive event bundles. Measure overlap/redundancy, report coverage, and sensitivity to isolated events without forcing a linear process.

### Graph encoder architecture

Compare GINE with relation-aware message passing that preserves relation categories and direction, plus event-state and participant-role encoders. Keep model capacity controlled and include the semantic-pooling baseline.

### Self-supervised objectives

Compare instance contrast, masked node/edge-feature prediction, subgraph-context prediction, and temporal/relation-aware objectives. Avoid augmentations that erase negation, event status, relation direction, or actor/target roles.

### Graph pooling

Compare mean/sum pooling, attention pooling, event-only pooling with entity context, and hierarchical pooling. Test size-normalized and size-aware variants to determine whether clusters are driven by graph size.

### Clustering and recurring local patterns

Assess stability across seeds, report-level bootstrap samples, and clustering methods. Deduplicate near-repeated subgraphs only in analysis views; retain source instances and report provenance. Develop human-readable pattern summaries after clustering, not as input labels.

### Strategy interpretation and evaluation

Create independent, blind, narrative-grounded annotations for event organization and recurrence. Evaluate whether cluster representatives share actionable behavioral structure beyond topic and vocabulary. Report ambiguity, negative cases, topic controls, and inter-annotator agreement. Keep outcome prediction separate from unsupervised discovery and split all data by report.

## Decision gates

Do not describe clusters as discovered scam strategies until independent reviewers confirm recurring behavioral organization and distinguish it from topic, report source, and extraction artifacts. Do not tune on held-out reports.
