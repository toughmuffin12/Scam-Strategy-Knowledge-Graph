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
    roc_auc_score,
)
from sklearn.model_selection import KFold, train_test_split
from sklearn.multiclass import OneVsRestClassifier
from torch_geometric.data import Data
from torch_geometric.loader import DataLoader
from torch_geometric.nn import RGCNConv, global_mean_pool


STEP3_ROOT = pathlib.Path(__file__).resolve().parents[1]
REPO_ROOT = STEP3_ROOT.parent
SOURCE_PATH = REPO_ROOT / "sskg_sample_5000.jsonl"
DEFAULT_GRAPHS = STEP3_ROOT / "results" / "stage1_2238_graphs.pt"

# Evaluation settings and helpers match Step 2's evaluate_modalities.py, so
# results are scored the same way as Step 2.
MODEL_NAME = "minishlab/potion-base-8M"
MIN_CLASS_SUPPORT = 15
N_SPLITS = 5
N_REPEATS = 10
SEED = 4200

# --target tactics predicts the nine psychological tactics (Q3); --target
# lost_money predicts whether the victim lost money (Q4) with the models the
# Q4 question compares: text only, graph only, and text + graph.
TACTIC_MODELS = (
    "report_embedding",
    "node_average",
    "rgcn",
    "rgcn_plus_report",
    "rgcn_early_stop",
    "rgcn_early_stop_thresholds",
    "late_fusion",
)
LOSS_MODELS = ("scam_type_only", "report_embedding", "node_average", "rgcn_early_stop", "late_fusion")
LOST_MONEY_LABEL = "Lost money"


def load_jsonl(path: pathlib.Path) -> list[dict[str, Any]]:
    with path.open(encoding="utf-8") as source:
        rows = [json.loads(line) for line in source if line.strip()]
    if not rows:
        raise ValueError(f"No records found in {path}.")
    return rows


def score_predictions(
    y: np.ndarray, probabilities: np.ndarray, thresholds: np.ndarray | float = 0.5
) -> dict[str, float]:
    """Step 2's metrics. thresholds is 0.5 or an array shaped like y (one threshold per report and label).

    F1 is computed per label column (the positive class) and then averaged, or
    pooled over all cells for micro-F1. This matches scikit-learn's multi-label
    averages, and with a single label (lost money) it scores that label
    instead of averaging its yes and no classes.
    """
    predictions = probabilities >= thresholds
    return {
        "macro_f1": float(
            np.mean([f1_score(y[:, label], predictions[:, label], zero_division=0) for label in range(y.shape[1])])
        ),
        "micro_f1": float(f1_score(y.ravel(), predictions.ravel(), zero_division=0)),
        "macro_average_precision": float(average_precision_score(y, probabilities, average="macro")),
        "macro_auc": float(roc_auc_score(y, probabilities, average="macro")),
        "hamming_loss": float(hamming_loss(y, predictions)),
        "exact_match_accuracy": float(accuracy_score(y, predictions)),
    }


def logistic_regression(
    features: np.ndarray, y: np.ndarray, train_indices: np.ndarray, test_indices: np.ndarray
) -> np.ndarray:
    """Step 2's classifier; returns one probability column per label.

    With a single label scikit-learn treats the task as binary and returns
    probabilities for both classes, so only the positive class is kept.
    """
    classifier = OneVsRestClassifier(
        LogisticRegression(C=1.0, class_weight="balanced", max_iter=2000, solver="liblinear")
    )
    classifier.fit(features[train_indices], y[train_indices])
    probabilities = classifier.predict_proba(features[test_indices])
    return probabilities[:, 1:] if y.shape[1] == 1 else probabilities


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

# Early-stopping variant: hold out part of each training fold, keep the epoch
# with the lowest validation loss, and pick each tactic's threshold on the
# same validation reports.
VALIDATION_FRACTION = 0.2
MAX_EPOCHS = 100
PATIENCE = 10
THRESHOLD_GRID = np.round(np.arange(0.05, 0.951, 0.05), 2)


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

    def strategy_vector(self, batch: Data) -> torch.Tensor:
        """The mean-pooled graph vector: one HIDDEN_DIM vector per report."""
        x = F.relu(self.conv1(batch.x, batch.edge_index, batch.edge_type))
        x = F.dropout(x, DROPOUT, self.training)
        x = F.relu(self.conv2(x, batch.edge_index, batch.edge_type))
        return global_mean_pool(x, batch.batch)

    def forward(self, batch: Data) -> torch.Tensor:
        pooled = self.strategy_vector(batch)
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

    return predict(model, graphs, test_indices)


def predict(model: RGCN, graphs: list[Data], indices: np.ndarray) -> np.ndarray:
    model.eval()
    loader = DataLoader([graphs[index] for index in indices], batch_size=len(indices))
    with torch.no_grad():
        return torch.sigmoid(model(next(iter(loader)))).numpy()


def tune_thresholds(y_true: np.ndarray, probabilities: np.ndarray) -> np.ndarray:
    """Per tactic, the grid threshold with the best F1; ties go to the value closest to 0.5.

    A tactic with no positive validation examples keeps 0.5.
    """
    thresholds = np.full(y_true.shape[1], 0.5)
    for label in range(y_true.shape[1]):
        if not y_true[:, label].any():
            continue
        thresholds[label] = max(
            THRESHOLD_GRID,
            key=lambda value: (
                f1_score(y_true[:, label], probabilities[:, label] >= value, zero_division=0),
                -abs(value - 0.5),
            ),
        )
    return thresholds


def train_with_early_stopping(
    graphs: list[Data],
    train_indices: np.ndarray,
    test_indices: np.ndarray,
    num_relations: int,
    seed: int,
) -> tuple[np.ndarray, np.ndarray, int]:
    """Train the graph-only R-GCN on 80% of the training fold, stop on the other 20%.

    Returns test probabilities, per-tactic thresholds tuned on the validation
    reports, and the epoch that was kept.
    """
    model, validation_indices, best_epoch = fit_with_early_stopping(graphs, train_indices, num_relations, seed)
    y_validation = torch.cat([graphs[index].y for index in validation_indices]).numpy().astype(int)
    thresholds = tune_thresholds(y_validation, predict(model, graphs, validation_indices))
    return predict(model, graphs, test_indices), thresholds, best_epoch


def fit_with_early_stopping(
    graphs: list[Data], train_indices: np.ndarray, num_relations: int, seed: int
) -> tuple[RGCN, np.ndarray, int]:
    """The early-stopped graph-only R-GCN, the validation indices it stopped on, and the kept epoch."""
    fit_indices, validation_indices = train_test_split(
        train_indices, test_size=VALIDATION_FRACTION, random_state=seed
    )
    torch.manual_seed(seed)
    y_fit = torch.cat([graphs[index].y for index in fit_indices])
    positives = y_fit.sum(dim=0)
    pos_weight = (len(y_fit) - positives) / positives.clamp(min=1)

    model = RGCN(graphs[0].x.shape[1], num_relations, y_fit.shape[1])
    optimizer = torch.optim.Adam(model.parameters(), lr=LEARNING_RATE, weight_decay=WEIGHT_DECAY)
    loader = DataLoader(
        [graphs[index] for index in fit_indices],
        batch_size=BATCH_SIZE,
        shuffle=True,
        generator=torch.Generator().manual_seed(seed),
    )
    validation_batch = next(
        iter(DataLoader([graphs[index] for index in validation_indices], batch_size=len(validation_indices)))
    )

    best_loss, best_epoch, best_state, epochs_without_improvement = float("inf"), 0, None, 0
    for epoch in range(1, MAX_EPOCHS + 1):
        model.train()
        for batch in loader:
            optimizer.zero_grad()
            loss = F.binary_cross_entropy_with_logits(model(batch), batch.y, pos_weight=pos_weight)
            loss.backward()
            optimizer.step()

        model.eval()
        with torch.no_grad():
            validation_loss = F.binary_cross_entropy_with_logits(
                model(validation_batch), validation_batch.y, pos_weight=pos_weight
            ).item()
        if validation_loss < best_loss:
            best_loss, best_epoch, epochs_without_improvement = validation_loss, epoch, 0
            best_state = {name: value.clone() for name, value in model.state_dict().items()}
        else:
            epochs_without_improvement += 1
            if epochs_without_improvement >= PATIENCE:
                break

    model.load_state_dict(best_state)
    return model, validation_indices, best_epoch


def default_output(graphs: pathlib.Path, target: str) -> pathlib.Path:
    """Results are named after the graph file, so runs on different graphs never overwrite each other."""
    return STEP3_ROOT / "results" / f"{graphs.stem}_{target}_metrics.json"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Cross-validate an R-GCN on Step 3 graphs against a narrative-only baseline."
    )
    parser.add_argument("--graphs", type=pathlib.Path, default=DEFAULT_GRAPHS)
    parser.add_argument(
        "--output",
        type=pathlib.Path,
        help="Default: results/<graphs file name>_<target>_metrics.json.",
    )
    parser.add_argument(
        "--repeats", type=int, default=N_REPEATS, help="Use 1 for a quick check; reported results use the default."
    )
    parser.add_argument("--target", choices=("tactics", "lost_money"), default="tactics")
    parser.add_argument(
        "--loss-csv",
        type=pathlib.Path,
        help="BBB export with scam_id and dollars_lost_num (required for --target lost_money; kept outside the repository).",
    )
    args = parser.parse_args()
    if args.target == "lost_money" and args.loss_csv is None:
        parser.error("--target lost_money requires --loss-csv.")
    return args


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

    if args.target == "tactics":
        labels_by_report = {
            report_id: set(source_by_id[report_id].get("psychological_tactics", [])) for report_id in report_ids
        }
    else:
        from loss_by_cluster import load_bbb

        amounts, scam_types = load_bbb(args.loss_csv.resolve(), set(report_ids))
        labels_by_report = {
            report_id: {LOST_MONEY_LABEL} if amounts[report_id] > 0 else set() for report_id in report_ids
        }
        # Scam-type-only baseline input: one column per BBB scam type.
        type_names = sorted(set(scam_types.values()))
        scam_type_vectors = np.asarray(
            [[float(scam_types[report_id] == name) for name in type_names] for report_id in report_ids]
        )

    # Same label selection as Step 2.
    all_labels = sorted({label for labels in labels_by_report.values() for label in labels})
    label_counts = {
        label: sum(label in labels_by_report[report_id] for report_id in report_ids) for label in all_labels
    }
    selected_labels = [
        label
        for label in all_labels
        if label_counts[label] >= MIN_CLASS_SUPPORT and len(report_ids) - label_counts[label] >= MIN_CLASS_SUPPORT
    ]
    if not selected_labels:
        raise ValueError("No target labels meet the minimum positive and negative support.")
    y = np.asarray(
        [[int(label in labels_by_report[report_id]) for label in selected_labels] for report_id in report_ids],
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
    # Node-average baseline input: the mean of each graph's node features (text
    # embedding plus the share of nodes in each categorical value), no message passing.
    node_average_vectors = np.stack([row["x"].mean(dim=0).numpy() for row in graph_rows])

    model_names = TACTIC_MODELS if args.target == "tactics" else LOSS_MODELS
    result_names = ("majority_baseline", *model_names)
    metric_names = (
        "macro_f1",
        "micro_f1",
        "macro_average_precision",
        "macro_auc",
        "hamming_loss",
        "exact_match_accuracy",
    )
    scores = {name: {metric: [] for metric in metric_names} for name in result_names}
    per_label_values = {
        name: {label: {"f1": [], "precision": [], "recall": []} for label in selected_labels} for name in model_names
    }
    kept_epochs: list[int] = []

    started = time.monotonic()
    for repeat in range(args.repeats):
        splitter = KFold(n_splits=N_SPLITS, shuffle=True, random_state=SEED + repeat)
        probabilities = {name: np.zeros_like(y, dtype=float) for name in result_names}
        thresholds = {name: np.full_like(y, 0.5, dtype=float) for name in result_names}
        for fold, (train_indices, test_indices) in enumerate(splitter.split(y)):
            probabilities["majority_baseline"][test_indices] = y[train_indices].mean(axis=0)
            probabilities["report_embedding"][test_indices] = logistic_regression(
                report_vectors, y, train_indices, test_indices
            )
            probabilities["node_average"][test_indices] = logistic_regression(
                node_average_vectors, y, train_indices, test_indices
            )
            if "scam_type_only" in model_names:
                probabilities["scam_type_only"][test_indices] = logistic_regression(
                    scam_type_vectors, y, train_indices, test_indices
                )

            fold_seed = SEED + repeat * N_SPLITS + fold
            if "rgcn" in model_names:
                probabilities["rgcn"][test_indices] = train_and_predict(
                    graphs, train_indices, test_indices, num_relations, 0, fold_seed
                )
            if "rgcn_plus_report" in model_names:
                probabilities["rgcn_plus_report"][test_indices] = train_and_predict(
                    graphs, train_indices, test_indices, num_relations, report_dim, fold_seed
                )

            early_probabilities, tuned_thresholds, kept_epoch = train_with_early_stopping(
                graphs, train_indices, test_indices, num_relations, fold_seed
            )
            kept_epochs.append(kept_epoch)
            probabilities["rgcn_early_stop"][test_indices] = early_probabilities
            if "rgcn_early_stop_thresholds" in model_names:
                probabilities["rgcn_early_stop_thresholds"][test_indices] = early_probabilities
                thresholds["rgcn_early_stop_thresholds"][test_indices] = tuned_thresholds
            # Late fusion: the narrative model and the early-stopped R-GCN are
            # trained separately; their probabilities are averaged.
            probabilities["late_fusion"][test_indices] = (
                probabilities["report_embedding"][test_indices] + early_probabilities
            ) / 2
            elapsed = (time.monotonic() - started) / 60
            print(
                f"  repeat {repeat + 1}/{args.repeats}, fold {fold + 1}/{N_SPLITS} done ({elapsed:.1f} min elapsed)",
                flush=True,
            )
        print(f"Finished repeat {repeat + 1}/{args.repeats}", flush=True)

        for name, predicted_probabilities in probabilities.items():
            for metric, value in score_predictions(y, predicted_probabilities, thresholds[name]).items():
                scores[name][metric].append(value)
        for name in model_names:
            predictions = probabilities[name] >= thresholds[name]
            for label_index, label in enumerate(selected_labels):
                actual = y[:, label_index]
                predicted = predictions[:, label_index]
                per_label_values[name][label]["f1"].append(float(f1_score(actual, predicted, zero_division=0)))
                per_label_values[name][label]["precision"].append(
                    float(precision_score(actual, predicted, zero_division=0))
                )
                per_label_values[name][label]["recall"].append(float(recall_score(actual, predicted, zero_division=0)))

    def paired_differences(metric: str) -> dict[str, list[float]]:
        """Per repeat, each model's score minus the narrative baseline's on the same folds."""
        return {
            name: [
                value - report_value
                for value, report_value in zip(
                    scores[name][metric], scores["report_embedding"][metric], strict=True
                )
            ]
            for name in model_names
            if name != "report_embedding"
        }

    f1_differences = paired_differences("macro_f1")
    auc_differences = paired_differences("macro_auc")
    model_descriptions = {
        "scam_type_only": "BBB scam type (one column per type) with the same logistic regression",
        "report_embedding": "Model2Vec embedding of source narrative with logistic regression (Step 2 baseline)",
        "node_average": "mean of each graph's node features with the same logistic regression (no message passing)",
        "rgcn": "2-layer R-GCN over typed SSKG edges, mean-pooled graph vector, fixed epochs",
        "rgcn_plus_report": "R-GCN pooled graph vector concatenated with the narrative embedding, trained jointly",
        "rgcn_early_stop": "graph-only R-GCN trained on 80% of each training fold, stopped on the other 20%",
        "rgcn_early_stop_thresholds": "rgcn_early_stop with per-tactic thresholds tuned on the same 20%",
        "late_fusion": "average of report_embedding and rgcn_early_stop probabilities, threshold 0.5",
    }
    if args.target == "tactics":
        task = "multi-label prediction of source psychological_tactics"
        target_caveats = [
            "Tactic labels are inherited from the source dataset and were not independently validated here.",
            "Tuned thresholds use a validation set of about 100 reports, which has only a few examples of the rarest tactics.",
        ]
    else:
        task = "prediction of whether the victim lost money (BBB dollars_lost_num > 0)"
        target_caveats = [
            "A blank dollars_lost is read as no money lost; it may also mean the amount was not reported.",
            "The narrative is not masked and usually states the outcome, so report_embedding and late_fusion see it.",
            f"Outcome events removed from the graphs: {dataset.get('dropped_outcome_events', 0)} "
            "(0 means unmasked graphs; see build_graphs.py --drop-outcome-events).",
        ]

    def label_rows(labels: list[str]) -> list[dict[str, object]]:
        return [
            {"label": label, "positive": label_counts[label], "negative": len(report_ids) - label_counts[label]}
            for label in labels
        ]

    report = {
        "task": f"{task} from graphs in {args.graphs.name}",
        "target": args.target,
        "sample_size": len(report_ids),
        "target_labels": label_rows(selected_labels),
        "excluded_labels": label_rows([label for label in all_labels if label not in selected_labels]),
        "feature_models": {name: model_descriptions[name] for name in model_names},
        "graph_input": {
            "node_features": "Model2Vec label+description embedding plus one-hot categorical node attributes",
            "categories": dataset["categories"],
            "relations": dataset["relations"],
            "reverse_edges": "each relation has a separate reverse type",
            "skipped_empty_reports": dataset.get("skipped_empty_reports", 0),
            "dropped_outcome_events": dataset.get("dropped_outcome_events", 0),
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
            "early_stopping": {
                "validation_fraction": VALIDATION_FRACTION,
                "max_epochs": MAX_EPOCHS,
                "patience": PATIENCE,
                "criterion": "lowest validation loss",
                "threshold_grid": f"{THRESHOLD_GRID[0]}-{THRESHOLD_GRID[-1]} in steps of 0.05, best F1 per tactic",
                "kept_epoch": summarize(kept_epochs),
            },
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
        "paired_macro_f1_differences_vs_report": {name: summarize(values) for name, values in f1_differences.items()},
        "paired_macro_auc_differences_vs_report": {name: summarize(values) for name, values in auc_differences.items()},
        "per_repeat": {
            "macro_f1": {name: scores[name]["macro_f1"] for name in result_names},
            "macro_average_precision": {name: scores[name]["macro_average_precision"] for name in result_names},
            "macro_auc": {name: scores[name]["macro_auc"] for name in result_names},
            "paired_macro_f1_differences_vs_report": f1_differences,
            "paired_macro_auc_differences_vs_report": auc_differences,
        },
        "caveats": [
            "Exploratory only: small graph sets are too small for a reliable generalization claim.",
            f"Only labels with at least {MIN_CLASS_SUPPORT} positive and negative examples were scored.",
            *target_caveats,
            "Node features are text embeddings derived from the same narrative, so graph and report signals overlap.",
            "Relations and categories outside the most frequent set are grouped as OTHER; graphs are LLM-generated and not human-verified.",
            "Stage 1 graphs are unrefined extraction output; most are marked partial.",
        ],
    }

    output_path = (args.output or default_output(args.graphs, args.target)).resolve()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"Evaluated {len(report_ids)} reports; target labels: {', '.join(selected_labels)}")
    print("Mean ± std across repeats; in brackets, paired difference vs report_embedding:")
    for name, metric_rows in report["scores"].items():
        line = f"  {name}:"
        for metric, label in (("macro_f1", "macro-F1"), ("macro_auc", "AUC")):
            value = metric_rows[metric]
            line += f"  {label} {value['mean']:.3f} ± {value['std']:.3f}"
            difference = report[f"paired_{metric}_differences_vs_report"].get(name)
            if difference:
                line += f" ({difference['mean']:+.3f})"
        print(line)
    print(f"Early stopping kept epoch {report['gnn']['early_stopping']['kept_epoch']['mean']:.1f} on average.")
    print(f"Saved metrics to {output_path}")


if __name__ == "__main__":
    main()
