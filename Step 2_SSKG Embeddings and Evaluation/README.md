# Step 2: Local SSKG embeddings and evaluation

Step 1 extracts and reviews report-level Scam Strategy Knowledge Graphs. Step 2
uses the refined 109-graph collection from Step 1 to create local text-based
embeddings and run a small exploratory comparison of narrative, graph, and
combined features.

## Artifacts

- `results/refined_sskg_109_embeddings.jsonl`: the 109 refined graphs with a
  256-dimensional normalized embedding added to each record. This local file
  also contains report-derived graph text and evidence, so it is not committed.
- `results/refined_sskg_109_modality_metrics.json`: the cross-validation
  comparison, including aggregate and per-tactic metrics.

The former Step 1 data path was retired when the construction folder was replaced by the consolidated strategy-discovery framework. That folder contains 625 original Stage 1 graphs; it is not the separate 109-graph refined collection referenced by this Step 2 experiment. Reproduction of the 109-graph experiment requires its separately authorized local dataset, which is not bundled here.

## Reproduce

From this directory:

```bash
python3 -m pip install -r requirements.txt
python3 scripts/embed_graphs.py
python3 scripts/evaluate_modalities.py
python3 -m unittest discover -s tests -p 'test_*.py' -v
```

The first embedding run downloads the free `minishlab/potion-base-8M` model.
Encoding and evaluation happen locally; report text is not sent to an embedding
service. The embedding script represents each node and edge as text, retaining
labels, descriptions, evidence quotes, and directed relation endpoints. It
averages normalized component embeddings and normalizes the resulting graph
vector. This is a semantic text baseline, not a graph-neural embedding.

## Exploratory comparison

The evaluation predicts the source dataset's multi-label `psychological_tactics`
annotations using narrative embeddings, graph embeddings, and an equal-weight
concatenation of both. It uses one-vs-rest logistic regression and 10 repeats of
shuffled 5-fold cross-validation. Labels with fewer than 15 positive or 15
negative examples in the 109-report subset are excluded from scored metrics;
their counts remain in the JSON report.

The initial result shows small average gains for graph features over
narrative-only features. The 109 reports are a selected subset, tactic labels
are imbalanced, and the graph representation is derived from the same narrative
text. These results are only a feasibility signal, not evidence of
generalization or of the value of graph-native learning. The classifier is a
simple fixed baseline without hyperparameter or threshold tuning.
