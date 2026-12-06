# Step 3: SSKG graph neural network

Step 1 turns each scam report into a Scam Strategy Knowledge Graph (SSKG):
events and entities linked by typed, directed relations. Step 2 compared
text embeddings of narratives and graphs. Step 3 learns from the graphs
themselves, with a relational graph convolutional network (R-GCN), and asks
three of the project's questions:

| Question | Script | Result file in `results/` |
|---|---|---|
| Q2: Do some strategies cost victims more, beyond tactic count and scam type? | `loss_by_cluster.py` | `stage1_2238_graphs_outcome_masked_q2_loss_by_cluster.json` |
| Q3: Does the graph reveal which tactics were used? | `train_gnn.py` | `stage1_625_graphs_tactics_metrics.json` |
| Q4: Does the graph predict money lost better than the text? | `train_gnn.py --target lost_money` | `stage1_2238_graphs_lost_money_metrics.json`, `stage1_2238_graphs_outcome_masked_lost_money_metrics.json` |

All results are exploratory: the graphs are LLM-generated and not human-verified.

## Data

- **Graphs:** the 2,238-graph snapshot from the strategy-discovery framework,
  `../SSKG-based Scam Strategy Discovery/data/stage1_graph_learning/graphs/`.
  `build_graphs.py` reads the original node and edge records stored in each
  file. It also accepts folders of `raw_graph.json` files and JSONL files.
- **Narratives and tactic labels:** `../sskg_sample_5000.jsonl`.
- **Money lost:** the BBB export `BBBPTScenario.csv`. It contains contact
  details, so keep it **outside the repository**. Only `scam_id`,
  `dollars_lost_num` and `scam_type` are read. A report counts as "lost money"
  if `dollars_lost_num` is above 0; a blank amount counts as no loss. 992 of
  the 2,238 reports lost money.

The graph tensors (`results/*.pt`) are derived from report text and are not
committed (see `.gitignore`).

## Graph representation

`scripts/build_graphs.py` converts each graph into tensors:

- **Node features:** a 256-dimensional Model2Vec (`minishlab/potion-base-8M`)
  embedding of the node's label and description, plus one-hot attributes: node
  class, realization status (performed, attempted, ...), modality (actual,
  requested, ...), polarity and speech act. Rare values become `OTHER`;
  missing values become `none`.
- **Edges:** typed by the seven Stage 1 relation families (semantic role,
  interaction, temporal, dependency, causal, entity relation, other). Each
  edge is also added in reverse with its own type.
- **Outcome masking (`--drop-outcome-events`):** removes events that record
  whether the victim paid ("paid $500", "did not pay"). Requests, offers and
  promises of payment are kept. Without masking, loss prediction can simply
  read the answer from the graph. The narrative is never masked.

## Models

Every model is scored on the same report-level folds of repeated 5-fold
cross-validation (seed 4200).

| Model | What it uses |
|---|---|
| `majority_baseline` | Always predicts the most common answer. |
| `scam_type_only` (Q4) | The BBB scam type alone, with logistic regression. |
| `report_embedding` | Text only: a Model2Vec embedding of the narrative, with logistic regression (Step 2's baseline). |
| `node_average` | The graph's node embeddings averaged into one vector, with logistic regression. It uses the graph's content but not its structure. |
| `rgcn`, `rgcn_plus_report` (Q3) | A two-layer R-GCN that passes messages along typed edges, then averages the nodes. The second variant adds the narrative embedding before the output layer. Both train for a fixed 40 epochs. |
| `rgcn_early_stop` | The same R-GCN, but stopped when the loss on a 20% validation split stops improving. The decision threshold is tuned on that split. |
| `late_fusion` | Text + graph: the average of the `report_embedding` and `rgcn_early_stop` probabilities. |

Q2 trains no model. Each graph becomes one vector: the mean of its node text
embeddings, normalized. The graphs are clustered with k-means and with
hierarchical (Ward) clustering, choosing k from 4 to 12 by silhouette score.
For each cluster the script compares the observed loss rate with two
expected rates: one from the reports' tactic counts and one from their scam
types. A large z-score against scam type means the cluster's strategy
matters beyond scam category.

## Results

### Q4: predicting money lost (2,238 graphs, 5 repeats)

| Model | AUC, full graphs | AUC, outcome-masked graphs | F1, masked |
|---|---|---|---|
| majority_baseline | 0.476 | 0.476 | 0.000 |
| scam_type_only | 0.766 | 0.766 | 0.677 |
| report_embedding (text) | 0.876 | 0.876 | 0.780 |
| node_average | 0.880 | 0.873 | 0.785 |
| rgcn_early_stop (graph) | 0.894 | 0.883 | 0.800 |
| late_fusion (text + graph) | **0.899** | **0.894** | **0.810** |

On the masked graphs the R-GCN beats the text by +0.007 AUC. Text + graph
beats the text alone by +0.018 ± 0.001 AUC (+0.030 F1), and it does so in
every repeat. The graph structure adds information that the text embedding
misses, even after the payment events are removed. Note that the text itself
still mentions the outcome.

### Q2: strategy clusters and money lost (2,238 masked graphs)

Loss rates range from 33% to 48% across tactic-count groups and from 7% to
78% across scam types. The k-means clusters (k = 6) range from 8% to 85%:

| Cluster | Reports | Lost money | Expected from scam type | z | Profile |
|---|---|---|---|---|---|
| 1 | 450 | 85% | 66% | +9.2 | Mostly online purchases; small losses (median $73) |
| 0 | 358 | 8% | 29% | −9.2 | Debt collection and phishing with fear and urgency |
| 4 | 265 | 12% | 29% | −6.7 | Employment and "phantom riches" offers |

The other three clusters are close to their expected rates. Hierarchical
clustering finds the same high-loss and low-loss groups. Silhouette scores
are low (about 0.06), so the clusters overlap; treat them as tendencies, not
distinct types.

### Q3: predicting tactics (625 graphs, 10 repeats)

| Model | Macro-F1 | Macro AP |
|---|---|---|
| majority_baseline | 0.200 | 0.256 |
| report_embedding (text) | **0.515** | **0.545** |
| rgcn | 0.452 | 0.457 |
| rgcn_plus_report | 0.455 | 0.455 |

Text beats the graph on every one of the nine tactics, most clearly on the
rare ones (Reciprocity, Social Proof). Tactic labels describe how the story is
told, and that is captured better by the narrative wording than by the event
structure. This run predates the 2,238-graph snapshot, early stopping and
late fusion. The last command under Reproduce reruns it.

## Reproduce

From this folder in PowerShell (Python 3.10+; CPU only). Each training run
takes roughly 20 to 40 minutes.

```powershell
python -m pip install -r requirements.txt
python -m unittest discover -s tests -p "test_*.py"
$bbb = "C:\path\to\BBBPTScenario.csv"
python scripts/build_graphs.py
python scripts/build_graphs.py --drop-outcome-events
python scripts/loss_by_cluster.py --loss-csv $bbb
python scripts/train_gnn.py --target lost_money --loss-csv $bbb --repeats 5
python scripts/train_gnn.py --target lost_money --loss-csv $bbb --repeats 5 --graphs results/stage1_2238_graphs_outcome_masked.pt
python scripts/train_gnn.py --repeats 3
```

The tests use synthetic graphs only. The first `build_graphs.py` run
downloads the Model2Vec model; all encoding is local. Outputs are named after
their input graph file, so runs on different inputs never overwrite each
other. Use `--input`, `--graphs` and `--output` to point the scripts at other
files.

## Limitations

- Graphs are LLM extraction output; most are marked partial.
- Tactic labels come from the source dataset and were not validated here.
  Authority and Impersonation appears in almost every report.
- Node features are embeddings of the same narrative text, so graph and text
  signals overlap. Their combination is not independent evidence.
- "Lost money" treats a blank amount as no loss, which may also mean the
  amount was not reported.
- Relations are grouped into seven broad families, so finer predicate
  distinctions are lost.
