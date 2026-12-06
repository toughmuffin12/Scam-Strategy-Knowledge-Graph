# Step 3: SSKG graph neural network

Step 1 builds report-level Scam Strategy Knowledge Graphs, now maintained in
`SSKG-based Scam Strategy Discovery/`. Step 2 embedded an earlier set of 109
refined graphs as text and compared narrative, graph, and combined features.
Step 3 trains a graph neural network on the graphs themselves, so the model can
use their typed, directed structure (which event requests, follows, or causes
which, and which events were performed or only requested), not only their text.

The model is a two-layer relational graph convolutional network (R-GCN). It is
evaluated the same way as Step 2: the same tactic labels, label filter,
repeated cross-validation, and metrics. The current input is the 625 Stage 1
graphs from the strategy-discovery framework. That framework clusters graphs
without labels; Step 3 is a complementary supervised check of whether the same
graphs carry information about the reports' psychological-tactic labels.

## Artifacts

- `results/stage1_625_graphs.pt`: the 625 Stage 1 graphs converted to tensors
  (node features, typed edges, report IDs). Node features are derived from
  report text, so this local file is not committed.
- `results/stage1_625_gnn_metrics.json`: the cross-validation comparison,
  including aggregate and per-tactic metrics and paired differences against
  the narrative baseline.
- `results/refined_sskg_109_gnn_metrics.json`: the earlier result on the 109
  refined graphs (see below). Its input file is no longer in the repository.

The graphs are read without modification from
`../SSKG-based Scam Strategy Discovery/data/stage1_raw/stage1/joint/`
(one `<report_id>/raw_graph.json` per report). Narratives and tactic labels
are read from `../sskg_sample_5000.jsonl`; all 625 graph reports are in it.

## Graph representation

`scripts/build_graphs.py` converts each graph into:

- Node features: a 256-dimensional Model2Vec (`minishlab/potion-base-8M`)
  embedding of the node label and description, plus one-hot categorical
  attributes: node class (`Event` or `Entity`), realization status
  (`performed`, `not_performed`, `attempted`, `unknown`), modality (`actual`,
  `requested`, `intended`, `conditional`, ...), polarity, and speech act
  (`request`, `claim`, `question`, ...). Each attribute keeps its 8 most
  frequent values; rarer values become `OTHER`, and missing values (for
  example, entities have no realization status) become `none`.
- Typed edges: the Stage 1 `relation_family` (`semantic_role`,
  `interaction`, `temporal`, `dependency`, `causal`, `entity_relation`,
  `other`). The thousands of raw predicates are not used as edge types. Each
  edge is also added in reverse with a separate reverse type, so information
  flows both ways.
- Reports with no nodes are skipped, as are edges whose endpoints are missing;
  both counts are printed.

The converter also reads the earlier refined `sskg_graph_v1` JSONL format, in
which case it uses `entity_type`, `status`, and `relation_normalized` /
`relation_type` instead.

## Reproduce

Run the commands in PowerShell from the repository root. Python 3.10 or newer
is required.

```powershell
Set-Location "Step 3_SSKG Graph Neural Network"
python -m pip install -r requirements.txt
```

1. Run the offline tests (no model download, no training):

   ```powershell
   python -m unittest discover -s tests -p "test_*.py" -v
   ```

2. Build the graph tensors. The first run downloads the free Model2Vec model;
   encoding happens locally and no report text is sent to a service.

   ```powershell
   python scripts/build_graphs.py
   ```

3. Quick check: one repeat of 5-fold cross-validation. The output goes to a
   separate file so it is not mistaken for the reported results.

   ```powershell
   python scripts/train_gnn.py --repeats 1 --output results/quick_check_metrics.json
   ```

4. Full run, matching Step 2's 10 repeats of 5-fold cross-validation:

   ```powershell
   python scripts/train_gnn.py
   ```

Training runs on CPU with 4 threads; a GPU is not needed. The script prints
progress after every fold with the elapsed time, and the full run takes
roughly ten times as long as the quick check. Run the quick check first to
see the time per repeat. If the full run is too slow, `--repeats 3` gives a
usable estimate; report the number of repeats with the results.

### Using other or updated graphs

Both scripts take input and output paths. `--input` accepts a folder of
`<report_id>/raw_graph.json` files or a JSONL file with one graph per line:

```powershell
python scripts/build_graphs.py --input "<folder or file>" --output results/new_graphs.pt
python scripts/train_gnn.py --graphs results/new_graphs.pt --output results/new_graphs_gnn_metrics.json
```

Use `--top-relations` and `--top-categories` to change how many relation
types and attribute values keep their own category.

## Exploratory comparison

The evaluation predicts the source dataset's multi-label
`psychological_tactics` annotations. Labels with fewer than 15 positive or 15
negative examples are excluded; in the 625 reports all nine tactics meet this
threshold. Scores are out-of-fold predictions from repeated shuffled 5-fold
cross-validation (seeds starting at 4200), split by report. Three models are
compared on the same folds:

- `report_embedding`: the narrative-only baseline from Step 2 (Model2Vec
  embedding of the narrative plus logistic regression).
- `rgcn`: the R-GCN on the graph alone.
- `rgcn_plus_report`: the R-GCN's pooled graph vector concatenated with the
  narrative embedding before the output layer.

The R-GCN uses fixed settings (hidden size 64, 4 bases, dropout 0.3, 40
epochs, batch size 64, Adam with learning rate 0.01 and weight decay 5e-4),
binary cross-entropy weighted per tactic by the training fold's class balance,
and a 0.5 threshold. There is no hyperparameter or threshold tuning. The
earlier 109-graph run used 100 epochs, batch size 16, and learning rate 0.005;
those settings were reduced for the 625 graphs because a single repeat took
over an hour on CPU.

The strategy-discovery framework also defines a 500/125 report split
(`results/04_06_learning/split.json`). Step 3 uses repeated cross-validation
over all 625 reports instead, because the rarest tactics (Reciprocity: 21
reports, Social Proof: 23) would have only about five examples in a 125-report
held-out set.

### 625 Stage 1 graphs

With 10 repeats of 5-fold cross-validation, all nine tactics scored:

| Model | Macro-F1 (mean ± std) | Macro AP | vs. narrative (paired macro-F1) |
|---|---|---|---|
| majority_baseline | 0.200 ± 0.000 | 0.256 | |
| report_embedding | 0.515 ± 0.008 | 0.545 | |
| rgcn | 0.452 ± 0.013 | 0.457 | −0.063 ± 0.011 |
| rgcn_plus_report | 0.455 ± 0.011 | 0.455 | −0.060 ± 0.011 |

The narrative baseline is better on every tactic. The gap is smallest on the
common tactics (Fear and Intimidation: F1 0.868 versus 0.847 for the R-GCN)
and largest on the rare ones, where the R-GCN's recall is about half the
baseline's (Reciprocity 0.12 versus 0.34, Social Proof 0.27 versus 0.58). The
R-GCN predicts fewer positives, so it has a lower Hamming loss (0.156 versus
0.168) and higher exact match (0.367 versus 0.280), but the threshold-free
macro AP confirms that it ranks reports worse. Adding the narrative embedding
to the R-GCN does not recover the baseline's score, which points to
overfitting or under-training of the network rather than to the graphs alone.

### Earlier result: 109 refined graphs

The first Step 3 run used the 109 refined graphs that Step 2 also used (a
median of 9 nodes and 4 edges, 10 relation types plus `OTHER`). Only three
tactics had enough examples to score. With 10 repeats of 5-fold
cross-validation:

| Model | Macro-F1 (mean ± std) | vs. narrative |
|---|---|---|
| majority_baseline | 0.280 ± 0.000 | |
| report_embedding | 0.594 ± 0.022 | |
| rgcn | 0.532 ± 0.030 | −0.062 ± 0.042 |
| rgcn_plus_report | 0.539 ± 0.034 | −0.054 ± 0.037 |

For comparison, Step 2's text embedding of the same graphs scored 0.604 and
its combination with the narrative 0.607. The R-GCN was best on Fear and
Intimidation (F1 0.848 versus 0.821) but missed most cases of the two rarer
tactics, consistent with overfitting about 87 training graphs per fold.

## Limitations

The 625 Stage 1 graphs are LLM-generated extraction output without human
verification, and most are marked partial. Tactic labels are inherited from
the source dataset and were not validated here; Authority and Impersonation
appears in 597 of 625 reports. Node features are text embeddings derived from
the same narratives, so graph and narrative signals overlap and their
combination is not independent evidence. Relations are grouped into seven broad
families, which discards finer predicate distinctions. These results are an
exploratory signal, not evidence of generalization.
