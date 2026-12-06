from __future__ import annotations

import argparse
import json
import pathlib
import time
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    f1_score,
    hamming_loss,
    precision_score,
    recall_score,
)
from sklearn.model_selection import KFold
from sklearn.multiclass import OneVsRestClassifier
from torch_geometric.data import Data
from torch_geometric.loader import DataLoader
from torch_geometric.nn import RGCNConv, global_mean_pool


STEP3_ROOT = pathlib.Path(__file__).resolve().parents[1]
REPO_ROOT = STEP3_ROOT.parent
SOURCE_PATH = REPO_ROOT / "sskg_sample_5000.jsonl"
DEFAULT_GRAPHS = STEP3_ROOT / "results" / "stage1_625_graphs.pt"
DEFAULT_OUTPUT = STEP3_ROOT / "results" / "stage1_625_gnn_metrics.json"

# Evaluation settings and helpers match Step 2's evaluate_modalities.py, so
# results are scored the same way as Step 2's 109-report comparison.
MODEL_NAME = "minishlab/potion-base-8M"
MIN_CLASS_SUPPORT = 15
N_SPLITS = 5
N_REPEATS = 10
SEED = 4200


def load_jsonl(path: pathlib.Path) -> list[dict[str, Any]]:
    with path.open(encoding="utf-8") as source:
        rows = [json.loads(line) for line in source if line.strip()]
    if not rows:
        raise ValueError(f"No records found in {path}.")
    return rows


def score_predictions(y: np.ndarray, probabilities: np.ndarray) -> dict[str, float]:
    predictions = probabilities >= 0.5
    return {
        "macro_f1": float(f1_score(y, predictions, average="macro", zero_division=0)),
        "micro_f1": float(f1_score(y, predictions, average="micro", zero_division=0)),
        "macro_average_precision": float(average_precision_score(y, probabilities, average="macro")),
        "hamming_loss": float(hamming_loss(y, predictions)),
        "exact_match_accuracy": float(accuracy_score(y, predictions)),
    }


def summarize(values: list[float]) -> dict[str, float]:
    return {
        "mean": float(np.mean(values)),
        "std": float(np.std(values, ddof=1)) if len(values) > 1 else 0.0,
    }

# Fixed R-GCN settings: a simple baseline with no hyperparameter or threshold tuning.
HIDDEN_DIM = 64
NUM_BASES = 4
DROPOUT = 0.3
EPOCHS = 40
BATCH_SIZE = 64
LEARNING_RATE = 0.01
WEIGHT_DECAY = 5e-4
# Small graph batches run faster on a few CPU threads than on all of them.
TORCH_THREADS = 4


class RGCN(torch.nn.Module):
    """Two relational graph convolutions, mean pooling, and one output per tactic.

    With report_dim > 0 the pooled graph vector is concatenated with the
    narrative embedding before the output layer (the rgcn_plus_report model).
    """

    def __init__(self, in_dim: int, num_relations: int, num_labels: int, report_dim: int = 0):
        super().__init__()
        bases = min(NUM_BASES, num_relations)
        self.conv1 = RGCNConv(in_dim, HIDDEN_DIM, num_relations, num_bases=bases)
        self.conv2 = RGCNConv(HIDDEN_DIM, HIDDEN_DIM, num_relations, num_bases=bases)
        self.report_dim = report_dim
        self.output = torch.nn.Linear(HIDDEN_DIM + report_dim, num_labels)

    def forward(self, batch: Data) -> torch.Tensor:
        x = F.relu(self.conv1(batch.x, batch.edge_index, batch.edge_type))
        x = F.dropout(x, DROPOUT, self.training)
        x = F.relu(self.conv2(x, batch.edge_index, batch.edge_type))
        pooled = global_mean_pool(x, batch.batch)
        if self.report_dim:
            pooled = torch.cat((pooled, batch.report), dim=1)
        return self.output(F.dropout(pooled, DROPOUT, self.training))


def train_and_predict(
    graphs: list[Data],
    train_indices: np.ndarray,
    test_indices: np.ndarray,
    num_relations: int,
    report_dim: int,
    seed: int,
) -> np.ndarray:
    torch.manual_seed(seed)
    y_train = torch.cat([graphs[index].y for index in train_indices])
    positives = y_train.sum(dim=0)
    pos_weight = (len(y_train) - positives) / positives.clamp(min=1)

    model = RGCN(graphs[0].x.shape[1], num_relations, y_train.shape[1], report_dim)
    optimizer = torch.optim.Adam(model.parameters(), lr=LEARNING_RATE, weight_decay=WEIGHT_DECAY)
    loader = DataLoader(
        [graphs[index] for index in train_indices],
        batch_size=BATCH_SIZE,
        shuffle=True,
        generator=torch.Generator().manual_seed(seed),
    )
    model.train()
    for _ in range(EPOCHS):
        for batch in loader:
            optimizer.zero_grad()
            loss = F.binary_cross_entropy_with_logits(model(batch), batch.y, pos_weight=pos_weight)
            loss.backward()
            optimizer.step()

    model.eval()
    test_loader = DataLoader([graphs[index] for index in test_indices], batch_size=len(test_indices))
    with torch.no_grad():
        return torch.sigmoid(model(next(iter(test_loader)))).numpy()


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Cross-validate an R-GCN on Step 3 graphs against a narrative-only baseline."
    )
    parser.add_argument("--graphs", type=pathlib.Path, default=DEFAULT_GRAPHS)
    parser.add_argument("--output", type=pathlib.Path, default=DEFAULT_OUTPUT)
    parser.add_argument(
        "--repeats", type=int, default=N_REPEATS, help="Use 1 for a quick check; reported results use the default."
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if args.repeats < 1:
        raise SystemExit("--repeats must be at least 1.")
    torch.set_num_threads(TORCH_THREADS)

    dataset = torch.load(args.graphs.resolve(), weights_only=True)
    graph_rows = dataset["graphs"]
    report_ids = [row["report_id"] for row in graph_rows]
    if len(report_ids) != len(set(report_ids)):
        raise ValueError("Graph file contains duplicate report IDs.")

    source_rows = load_jsonl(SOURCE_PATH)
    source_by_id = {str(row["scam_id"]): row for row in source_rows}
    if any(report_id not in source_by_id for report_id in report_ids):
        raise ValueError("Some graph IDs do not match source report IDs.")

    # Same label selection as Step 2.
    all_labels = sorted(
        {label for report_id in report_ids for label in source_by_id[report_id].get("psychological_tactics", [])}
    )
    label_counts = {
        label: sum(label in source_by_id[report_id].get("psychological_tactics", []) for report_id in report_ids)
        for label in all_labels
    }
    selected_labels = [
        label
        for label in all_labels
        if label_counts[label] >= MIN_CLASS_SUPPORT and len(report_ids) - label_counts[label] >= MIN_CLASS_SUPPORT
    ]
    if not selected_labels:
        raise ValueError("No target labels meet the minimum positive and negative support.")
    y = np.asarray(
        [
            [int(label in source_by_id[report_id].get("psychological_tactics", [])) for label in selected_labels]
            for report_id in report_ids
        ],
        dtype=int,
    )

    from model2vec import StaticModel

    encoder = StaticModel.from_pretrained(MODEL_NAME, force_download=False)
    report_vectors = encoder.encode([source_by_id[report_id]["narrative"] for report_id in report_ids], normalize=True)

    graphs = [
        Data(
            x=row["x"],
            edge_index=row["edge_index"],
            edge_type=row["edge_type"],
            y=torch.tensor(y[index : index + 1], dtype=torch.float32),
            report=torch.tensor(report_vectors[index : index + 1], dtype=torch.float32),
        )
        for index, row in enumerate(graph_rows)
    ]
    num_relations = dataset["num_relations"]
    report_dim = int(report_vectors.shape[1])

    model_names = ("report_embedding", "rgcn", "rgcn_plus_report")
    result_names = ("majority_baseline", *model_names)
    metric_names = ("macro_f1", "micro_f1", "macro_average_precision", "hamming_loss", "exact_match_accuracy")
    scores = {name: {metric: [] for metric in metric_names} for name in result_names}
    per_label_values = {
        name: {label: {"f1": [], "precision": [], "recall": []} for label in selected_labels} for name in model_names
    }
    macro_f1_by_repeat = {name: [] for name in model_names}

    started = time.monotonic()
    for repeat in range(args.repeats):
        splitter = KFold(n_splits=N_SPLITS, shuffle=True, random_state=SEED + repeat)
        probabilities = {name: np.zeros_like(y, dtype=float) for name in result_names}
        for fold, (train_indices, test_indices) in enumerate(splitter.split(y)):
            y_train = y[train_indices]
            probabilities["majority_baseline"][test_indices] = y_train.mean(axis=0)

            # Step 2's narrative-only baseline, unchanged.
            classifier = OneVsRestClassifier(
                LogisticRegression(C=1.0, class_weight="balanced", max_iter=2000, solver="liblinear")
            )
            classifier.fit(report_vectors[train_indices], y_train)
            probabilities["report_embedding"][test_indices] = classifier.predict_proba(report_vectors[test_indices])

            fold_seed = SEED + repeat * N_SPLITS + fold
            probabilities["rgcn"][test_indices] = train_and_predict(
                graphs, train_indices, test_indices, num_relations, 0, fold_seed
            )
            probabilities["rgcn_plus_report"][test_indices] = train_and_predict(
                graphs, train_indices, test_indices, num_relations, report_dim, fold_seed
            )
            elapsed = (time.monotonic() - started) / 60
            print(
                f"  repeat {repeat + 1}/{args.repeats}, fold {fold + 1}/{N_SPLITS} done ({elapsed:.1f} min elapsed)",
                flush=True,
            )
        print(f"Finished repeat {repeat + 1}/{args.repeats}", flush=True)

        for name, predicted_probabilities in probabilities.items():
            for metric, value in score_predictions(y, predicted_probabilities).items():
                scores[name][metric].append(value)
        for name in model_names:
            predictions = probabilities[name] >= 0.5
            macro_f1_by_repeat[name].append(float(f1_score(y, predictions, average="macro", zero_division=0)))
            for label_index, label in enumerate(selected_labels):
                actual = y[:, label_index]
                predicted = predictions[:, label_index]
                per_label_values[name][label]["f1"].append(float(f1_score(actual, predicted, zero_division=0)))
                per_label_values[name][label]["precision"].append(
                    float(precision_score(actual, predicted, zero_division=0))
                )
                per_label_values[name][label]["recall"].append(float(recall_score(actual, predicted, zero_division=0)))

    def label_rows(labels: list[str]) -> list[dict[str, object]]:
        return [
            {"label": label, "positive": label_counts[label], "negative": len(report_ids) - label_counts[label]}
            for label in labels
        ]

    report = {
        "task": f"multi-label prediction of source psychological_tactics from graphs in {dataset.get('input', 'unknown')}",
        "sample_size": len(report_ids),
        "target_labels": label_rows(selected_labels),
        "excluded_labels": label_rows([label for label in all_labels if label not in selected_labels]),
        "feature_models": {
            "report_embedding": "Model2Vec embedding of source narrative with logistic regression (Step 2 baseline)",
            "rgcn": "2-layer R-GCN over typed SSKG edges, mean-pooled graph vector",
            "rgcn_plus_report": "R-GCN pooled graph vector concatenated with the narrative embedding",
        },
        "graph_input": {
            "node_features": "Model2Vec label+description embedding plus one-hot categorical node attributes",
            "categories": dataset["categories"],
            "relations": dataset["relations"],
            "reverse_edges": "each relation has a separate reverse type",
            "skipped_empty_reports": dataset.get("skipped_empty_reports", 0),
        },
        "embedding_model": MODEL_NAME,
        "gnn": {
            "hidden_dim": HIDDEN_DIM,
            "num_bases": NUM_BASES,
            "dropout": DROPOUT,
            "epochs": EPOCHS,
            "batch_size": BATCH_SIZE,
            "learning_rate": LEARNING_RATE,
            "weight_decay": WEIGHT_DECAY,
            "loss": "binary cross-entropy with per-tactic pos_weight from the training fold, threshold=0.5",
        },
        "cross_validation": {
            "method": f"{args.repeats} repeats of shuffled {N_SPLITS}-fold CV",
            "seeds": f"{SEED}-{SEED + args.repeats - 1}",
            "training": "out-of-fold predictions only",
        },
        "metrics": f"mean and standard deviation across {args.repeats} complete out-of-fold repetitions",
        "scores": {
            name: {metric: summarize(values) for metric, values in metric_rows.items()}
            for name, metric_rows in scores.items()
        },
        "per_label_scores": {
            name: {
                label: {metric: summarize(values) for metric, values in label_metrics.items()}
                for label, label_metrics in labels.items()
            }
            for name, labels in per_label_values.items()
        },
        "paired_macro_f1_differences_vs_report": {
            name: summarize(
                [
                    value - report_value
                    for value, report_value in zip(
                        macro_f1_by_repeat[name], macro_f1_by_repeat["report_embedding"], strict=True
                    )
                ]
            )
            for name in ("rgcn", "rgcn_plus_report")
        },
        "caveats": [
            "Exploratory only: small graph sets are too small for a reliable generalization claim.",
            f"Only labels with at least {MIN_CLASS_SUPPORT} positive and negative examples were scored.",
            "Labels are inherited from the source dataset and were not independently validated here.",
            "Node features are text embeddings derived from the same narrative, so graph and report signals overlap.",
            "Relations and categories outside the most frequent set are grouped as OTHER; graphs are LLM-generated and not human-verified.",
            "Stage 1 graphs are unrefined extraction output; most are marked partial.",
        ],
    }

    output_path = args.output.resolve()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"Evaluated {len(report_ids)} reports; target labels: {', '.join(selected_labels)}")
    print("macro-F1 (mean ± std across repeats):")
    for name, metric_rows in report["scores"].items():
        metric = metric_rows["macro_f1"]
        print(f"  {name}: {metric['mean']:.3f} ± {metric['std']:.3f}")
    print(f"Saved metrics to {output_path}")


if __name__ == "__main__":
    main()
