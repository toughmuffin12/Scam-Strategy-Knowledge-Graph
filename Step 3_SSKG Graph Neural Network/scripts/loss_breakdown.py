"""How well do text and the SSKG predict scam success (money lost)?

Models, scored on the same 5 x 5-fold splits as train_gnn.py:
- scam type only: logistic regression on the BBB scam type;
- text: Model2Vec embedding of the narrative with the evidence of every removed
  payment event cut out (so text and graph lose exactly the same facts),
  logistic regression;
- SSKG: the graph-only R-GCN on outcome-masked graphs (payment events removed);
- text + SSKG: the average of the two probabilities.

For each, out-of-fold predictions give the AUC over all reports and the AUC
within each large scam type, per test fold and then averaged (scam type alone
gives one score per type in a fold, so it is 0.5 there by construction).
"""

from __future__ import annotations

import argparse
import json
import pathlib
import re
from typing import Any

import numpy as np
import torch
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import KFold
from torch_geometric.data import Data

from build_graphs import DEFAULT_INPUT, is_outcome_event, load_graphs
from loss_by_cluster import load_bbb
from train_gnn import (
    MODEL_NAME,
    N_SPLITS,
    SEED,
    SOURCE_PATH,
    STEP3_ROOT,
    TORCH_THREADS,
    load_jsonl,
    logistic_regression,
    summarize,
    train_with_early_stopping,
)

DEFAULT_GRAPHS = STEP3_ROOT / "results" / "stage1_2238_graphs_outcome_masked.pt"
DEFAULT_OUTPUT = STEP3_ROOT / "results" / "loss_breakdown.json"
MODELS = ("scam_type_only", "masked_text", "sskg", "masked_text_plus_sskg")
MIN_TYPE_REPORTS = 100  # scam types scored on their own
DOLLAR_AMOUNT = re.compile(r"\$\s?\d")


def mask_narrative(narrative: str, nodes: list[dict[str, Any]]) -> tuple[str, int]:
    """The narrative with the evidence text of every outcome event replaced by a space.

    Returns the masked text and the number of evidence spans cut. Spans whose
    offsets do not match their quote are located by the quote instead, or skipped.
    """
    spans = []
    for node in nodes:
        if not is_outcome_event(node):
            continue
        for evidence in node.get("evidence") or []:
            quote, start, end = evidence.get("quote", ""), evidence.get("start_char"), evidence.get("end_char")
            if quote and start is not None and narrative[start:end] == quote:
                spans.append((start, end))
            elif quote and quote in narrative:
                start = narrative.index(quote)
                spans.append((start, start + len(quote)))
    merged: list[list[int]] = []
    for start, end in sorted(spans):
        if merged and start <= merged[-1][1]:
            merged[-1][1] = max(merged[-1][1], end)
        else:
            merged.append([start, end])
    for start, end in reversed(merged):
        narrative = narrative[:start] + " " + narrative[end:]
    return narrative, len(spans)


def score_repeat(
    lost: np.ndarray,
    probabilities: np.ndarray,
    scam_types: list[str],
    large_types: list[str],
    folds: list[np.ndarray],
) -> dict[str, object]:
    by_type = {}
    for name in large_types:
        fold_scores = []
        for test in folds:
            rows = test[[scam_types[i] == name for i in test]]
            if 0 < lost[rows].sum() < len(rows):  # a fold needs both outcomes to score
                fold_scores.append(roc_auc_score(lost[rows], probabilities[rows]))
        by_type[name] = float(np.mean(fold_scores))
    return {"auc": float(roc_auc_score(lost, probabilities)), "auc_within_type": by_type}


def main() -> None:
    parser = argparse.ArgumentParser(description="Scam type, text and SSKG for predicting money lost.")
    parser.add_argument("--loss-csv", type=pathlib.Path, required=True, help="BBB export (kept outside the repository).")
    parser.add_argument("--graphs", type=pathlib.Path, default=DEFAULT_GRAPHS)
    parser.add_argument("--records", type=pathlib.Path, default=DEFAULT_INPUT,
                        help="The unmasked graph records (build_graphs.py --input), whose evidence spans mask the text.")
    parser.add_argument("--repeats", type=int, default=5)
    parser.add_argument("--output", type=pathlib.Path, default=DEFAULT_OUTPUT)
    args = parser.parse_args()
    torch.set_num_threads(TORCH_THREADS)

    dataset = torch.load(args.graphs.resolve(), weights_only=True)
    report_ids = [row["report_id"] for row in dataset["graphs"]]
    amounts, types_by_id = load_bbb(args.loss_csv.resolve(), set(report_ids))
    lost = np.array([amounts[r] > 0 for r in report_ids], dtype=int)
    scam_types = [types_by_id[r] for r in report_ids]
    y = lost.reshape(-1, 1)
    type_names = sorted(set(scam_types))
    type_vectors = np.array([[float(t == name) for name in type_names] for t in scam_types])
    large_types = [
        name for name in type_names
        if scam_types.count(name) >= MIN_TYPE_REPORTS
        and 0 < lost[[t == name for t in scam_types]].mean() < 1
    ]
    graphs = [
        Data(x=row["x"], edge_index=row["edge_index"], edge_type=row["edge_type"],
             y=torch.tensor([[float(lost[i])]]))
        for i, row in enumerate(dataset["graphs"])
    ]

    # Text with the evidence of the removed payment events cut out
    narratives = {str(row["scam_id"]): row["narrative"] for row in load_jsonl(SOURCE_PATH)}
    nodes_by_id = {str(record["report_id"]): record["nodes"] for record in load_graphs(args.records.resolve())}
    full_texts = [narratives[r] for r in report_ids]
    masked = [mask_narrative(narratives[r], nodes_by_id.get(r, [])) for r in report_ids]
    masked_texts = [text for text, _ in masked]
    from model2vec import StaticModel

    encoder = StaticModel.from_pretrained(MODEL_NAME, force_download=False)
    masked_vectors = encoder.encode(masked_texts, normalize=True)
    masking = {
        "evidence_spans_removed": sum(count for _, count in masked),
        "reports_with_text_removed": sum(count > 0 for _, count in masked),
        "share_of_characters_removed": 1 - sum(map(len, masked_texts)) / sum(map(len, full_texts)),
        "reports_mentioning_a_dollar_amount": {
            "before": sum(bool(DOLLAR_AMOUNT.search(t)) for t in full_texts),
            "after": sum(bool(DOLLAR_AMOUNT.search(t)) for t in masked_texts),
        },
    }

    per_repeat = {name: [] for name in MODELS}
    for repeat in range(args.repeats):
        probabilities = {name: np.zeros(len(report_ids)) for name in MODELS}
        splitter = KFold(n_splits=N_SPLITS, shuffle=True, random_state=SEED + repeat)
        folds = []
        for fold, (train, test) in enumerate(splitter.split(y)):
            folds.append(test)
            probabilities["scam_type_only"][test] = logistic_regression(type_vectors, y, train, test)[:, 0]
            probabilities["masked_text"][test] = logistic_regression(masked_vectors, y, train, test)[:, 0]
            graph_probabilities, _, _ = train_with_early_stopping(
                graphs, train, test, dataset["num_relations"], SEED + repeat * N_SPLITS + fold
            )
            probabilities["sskg"][test] = graph_probabilities[:, 0]
        probabilities["masked_text_plus_sskg"] = (probabilities["masked_text"] + probabilities["sskg"]) / 2
        for name in MODELS:
            per_repeat[name].append(score_repeat(lost, probabilities[name], scam_types, large_types, folds))
        print(f"Finished repeat {repeat + 1}/{args.repeats}", flush=True)

    summary = {
        name: {
            "auc": summarize([r["auc"] for r in rows]),
            "auc_within_type": {t: summarize([r["auc_within_type"][t] for r in rows]) for t in large_types},
        }
        for name, rows in per_repeat.items()
    }
    sskg_minus_masked_text = [s["auc"] - t["auc"] for s, t in zip(per_repeat["sskg"], per_repeat["masked_text"])]
    report = {
        "task": "predict whether the victim lost money (BBB dollars_lost_num > 0)",
        "graphs": args.graphs.name,
        "dropped_outcome_events": dataset.get("dropped_outcome_events", 0),
        "reports": len(report_ids),
        "overall_loss_rate": float(lost.mean()),
        "scam_type_reports": {t: scam_types.count(t) for t in large_types},
        "scam_type_loss_rate": {t: float(lost[[s == t for s in scam_types]].mean()) for t in large_types},
        "text_masking": masking,
        "models": {
            "scam_type_only": "logistic regression on the BBB scam type",
            "masked_text": "Model2Vec embedding of the narrative with the evidence text of every removed payment "
                           "event cut out, logistic regression",
            "sskg": "graph-only R-GCN (train_gnn.py rgcn_early_stop) on outcome-masked graphs",
            "masked_text_plus_sskg": "average of the masked_text and sskg probabilities",
        },
        "cross_validation": f"{args.repeats} repeats of shuffled {N_SPLITS}-fold CV, same seeds as train_gnn.py",
        "scores": summary,
        "sskg_minus_masked_text_auc": {**summarize(sskg_minus_masked_text),
                                       "repeats_sskg_ahead": sum(d > 0 for d in sskg_minus_masked_text)},
        "per_repeat": per_repeat,
        "notes": [
            "Within-type AUC is computed per test fold and averaged, so scam_type_only scores 0.5 there.",
            "Text masking cuts only what the graph masking removed; outcome words outside those events stay.",
            "A blank dollars_lost is read as no money lost; it may also mean the amount was not reported.",
        ],
    }
    args.output.resolve().write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")

    print(f"{len(report_ids)} reports, {lost.mean():.0%} lost money. Text masking: {masking}")
    print(f"Mean over {args.repeats} repeats:")
    for name, scores in summary.items():
        within = ", ".join(f"{t} {s['mean']:.3f}" for t, s in scores["auc_within_type"].items())
        print(f"  {name}: AUC {scores['auc']['mean']:.3f} | within type: {within}")
    difference = report["sskg_minus_masked_text_auc"]
    print(f"SSKG minus masked text: {difference['mean']:+.3f} AUC, SSKG ahead in "
          f"{difference['repeats_sskg_ahead']}/{args.repeats} repeats")
    print(f"Saved {args.output.resolve()}")


if __name__ == "__main__":
    main()
