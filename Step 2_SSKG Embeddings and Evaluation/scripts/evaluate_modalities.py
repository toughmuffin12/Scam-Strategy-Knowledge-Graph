from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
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


STEP2_ROOT = Path(__file__).resolve().parents[1]
REPO_ROOT = STEP2_ROOT.parent
STEP1_DATA = REPO_ROOT / "Step 1_SSKG Construction" / "sample_release" / "data"
SOURCE_PATH = STEP1_DATA / "sskg_sample_5000.jsonl"
EMBEDDINGS_PATH = STEP2_ROOT / "results" / "refined_sskg_109_embeddings.jsonl"
OUTPUT_PATH = STEP2_ROOT / "results" / "refined_sskg_109_modality_metrics.json"
MODEL_NAME = "minishlab/potion-base-8M"
MIN_CLASS_SUPPORT = 15
N_SPLITS = 5
N_REPEATS = 10
SEED = 4200


def load_jsonl(path: Path) -> list[dict[str, Any]]:
    with path.open(encoding="utf-8") as source:
        rows = [json.loads(line) for line in source if line.strip()]
    if not rows:
        raise ValueError(f"No records found in {path}.")
    if not all(isinstance(row, dict) for row in rows):
        raise ValueError(f"Expected JSON objects in {path}.")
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


def main() -> None:
    source_rows = load_jsonl(SOURCE_PATH)
    source_by_id = {str(row["scam_id"]): row for row in source_rows}
    if len(source_by_id) != len(source_rows):
        raise ValueError("Source dataset contains duplicate scam_id values.")

    graph_rows = load_jsonl(EMBEDDINGS_PATH)
    report_ids = [str(row["graph"]["report_id"]) for row in graph_rows]
    if len(report_ids) != len(set(report_ids)):
        raise ValueError("Embedding file contains duplicate report IDs.")
    if any(report_id not in source_by_id for report_id in report_ids):
        raise ValueError("Some embedded graph IDs do not match source report IDs.")
    if any("narrative" not in source_by_id[report_id] for report_id in report_ids):
        raise ValueError("A matched source report is missing its narrative.")

    all_labels = sorted(
        {
            label
            for report_id in report_ids
            for label in source_by_id[report_id].get("psychological_tactics", [])
        }
    )
    label_counts = {
        label: sum(label in source_by_id[report_id].get("psychological_tactics", []) for report_id in report_ids)
        for label in all_labels
    }
    selected_labels = [
        label
        for label in all_labels
        if label_counts[label] >= MIN_CLASS_SUPPORT
        and len(report_ids) - label_counts[label] >= MIN_CLASS_SUPPORT
    ]
    if not selected_labels:
        raise ValueError("No target labels meet the minimum positive and negative support.")

    y = np.asarray(
        [
            [
                int(label in source_by_id[report_id].get("psychological_tactics", []))
                for label in selected_labels
            ]
            for report_id in report_ids
        ],
        dtype=int,
    )
    narratives = [source_by_id[report_id]["narrative"] for report_id in report_ids]
    from model2vec import StaticModel

    encoder = StaticModel.from_pretrained(MODEL_NAME, force_download=False)
    report_vectors = encoder.encode(narratives, normalize=True)
    graph_vectors = np.asarray(
        [row["embedding"]["vector"] for row in graph_rows], dtype=np.float32
    )
    if report_vectors.shape != graph_vectors.shape:
        raise ValueError(
            f"Embedding dimension mismatch: report={report_vectors.shape}, "
            f"graph={graph_vectors.shape}."
        )

    features = {
        "report_embedding": report_vectors,
        "kg_embedding": graph_vectors,
        "report_plus_kg": np.concatenate(
            (report_vectors / np.sqrt(2), graph_vectors / np.sqrt(2)), axis=1
        ),
    }
    result_names = ("majority_baseline", *features)
    metric_names = (
        "macro_f1",
        "micro_f1",
        "macro_average_precision",
        "hamming_loss",
        "exact_match_accuracy",
    )
    scores = {
        name: {metric: [] for metric in metric_names} for name in result_names
    }
    per_label_values = {
        name: {
            label: {"f1": [], "precision": [], "recall": []}
            for label in selected_labels
        }
        for name in features
    }
    macro_f1_by_repeat = {name: [] for name in features}

    for repeat in range(N_REPEATS):
        splitter = KFold(
            n_splits=N_SPLITS, shuffle=True, random_state=SEED + repeat
        )
        probabilities = {
            name: np.zeros_like(y, dtype=float) for name in result_names
        }
        for train_indices, test_indices in splitter.split(y):
            y_train = y[train_indices]
            probabilities["majority_baseline"][test_indices] = y_train.mean(axis=0)
            for name, matrix in features.items():
                classifier = OneVsRestClassifier(
                    LogisticRegression(
                        C=1.0,
                        class_weight="balanced",
                        max_iter=2000,
                        solver="liblinear",
                    )
                )
                classifier.fit(matrix[train_indices], y_train)
                probabilities[name][test_indices] = classifier.predict_proba(
                    matrix[test_indices]
                )

        for name, predicted_probabilities in probabilities.items():
            for metric, value in score_predictions(y, predicted_probabilities).items():
                scores[name][metric].append(value)

        for name in features:
            predictions = probabilities[name] >= 0.5
            macro_f1_by_repeat[name].append(
                float(f1_score(y, predictions, average="macro", zero_division=0))
            )
            for label_index, label in enumerate(selected_labels):
                actual = y[:, label_index]
                predicted = predictions[:, label_index]
                per_label_values[name][label]["f1"].append(
                    float(f1_score(actual, predicted, zero_division=0))
                )
                per_label_values[name][label]["precision"].append(
                    float(precision_score(actual, predicted, zero_division=0))
                )
                per_label_values[name][label]["recall"].append(
                    float(recall_score(actual, predicted, zero_division=0))
                )

    report = {
        "task": "multi-label prediction of source psychological_tactics from the refined report subset",
        "sample_size": len(report_ids),
        "target_labels": [
            {
                "label": label,
                "positive": label_counts[label],
                "negative": len(report_ids) - label_counts[label],
            }
            for label in selected_labels
        ],
        "excluded_labels": [
            {
                "label": label,
                "positive": label_counts[label],
                "negative": len(report_ids) - label_counts[label],
            }
            for label in all_labels
            if label not in selected_labels
        ],
        "feature_models": {
            "report_embedding": "Model2Vec embedding of source narrative",
            "kg_embedding": "Model2Vec embedding of node and edge text units",
            "report_plus_kg": "equal-weight L2-normalized concatenation of both vectors",
        },
        "embedding_model": MODEL_NAME,
        "classifier": "OneVsRest LogisticRegression(C=1, class_weight=balanced, threshold=0.5)",
        "cross_validation": {
            "method": f"{N_REPEATS} repeats of shuffled {N_SPLITS}-fold CV",
            "seeds": f"{SEED}-{SEED + N_REPEATS - 1}",
            "training": "out-of-fold predictions only",
        },
        "metrics": f"mean and standard deviation across {N_REPEATS} complete out-of-fold repetitions",
        "scores": {
            name: {
                metric: summarize(values)
                for metric, values in metric_rows.items()
            }
            for name, metric_rows in scores.items()
        },
        "per_label_scores": {
            name: {
                label: {
                    metric: summarize(values)
                    for metric, values in label_metrics.items()
                }
                for label, label_metrics in labels.items()
            }
            for name, labels in per_label_values.items()
        },
        "paired_macro_f1_differences_vs_report": {
            name: summarize(
                [
                    value - report_value
                    for value, report_value in zip(
                        macro_f1_by_repeat[name],
                        macro_f1_by_repeat["report_embedding"],
                        strict=True,
                    )
                ]
            )
            for name in ("kg_embedding", "report_plus_kg")
        },
        "caveats": [
            "Exploratory only: this selected subset of 109 reports is too small for a reliable generalization claim.",
            f"Only labels with at least {MIN_CLASS_SUPPORT} positive and negative examples were scored; rarer and near-constant labels were excluded.",
            "Labels are inherited from the source dataset and were not independently validated here.",
            "KG features are text embeddings of extracted nodes and edges, not graph-native or GNN embeddings.",
            "Report and graph vectors share source information; their combination is not independent evidence.",
        ],
    }

    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    OUTPUT_PATH.write_text(
        json.dumps(report, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    print(f"Evaluated {len(report_ids)} reports; target labels: {', '.join(selected_labels)}")
    print("macro-F1 (mean ± std across repeats):")
    for name, metric_rows in report["scores"].items():
        metric = metric_rows["macro_f1"]
        print(f"  {name}: {metric['mean']:.3f} ± {metric['std']:.3f}")
    print(f"Saved metrics to {OUTPUT_PATH}")


if __name__ == "__main__":
    main()
