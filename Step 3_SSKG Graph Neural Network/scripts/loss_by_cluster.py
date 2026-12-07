"""Q2, preliminary: cluster whole SSKGs into types and compare how often each type loses money.

Each graph becomes one vector: the mean of its nodes' Model2Vec text
embeddings (from build_graphs.py), normalized to unit length. The vectors are
clustered with k-means and with hierarchical (Ward) clustering; k is chosen
by silhouette score. Each report belongs to exactly one cluster.

Q2 asks whether some strategies cost victims more than simpler explanations
predict. For every cluster the script compares the share of reports that lost
money with two expectations:
- from tactic count: each report gets the loss rate of reports with the same
  number of tactics;
- from scam type: each report gets the loss rate of reports with the same
  BBB scam type (for example, Online Purchase).
A cluster that differs from both is evidence that the graph captures strategy
beyond tactic count and scam category.

Only scam_id, dollars_lost_num and scam_type are read from the BBB export;
the output holds aggregates and report IDs only.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import pathlib
import statistics
from collections import Counter
from typing import Any

import numpy as np
from sklearn.cluster import AgglomerativeClustering, KMeans
from sklearn.metrics import silhouette_score


STEP3_ROOT = pathlib.Path(__file__).resolve().parents[1]
REPO_ROOT = STEP3_ROOT.parent
# Outcome-masked graphs, so clusters are not formed around whether the victim paid.
DEFAULT_GRAPHS = STEP3_ROOT / "results" / "stage1_2238_graphs_outcome_masked.pt"
SOURCE_PATH = REPO_ROOT / "sskg_sample_5000.jsonl"
CLUSTER_METHODS = ("kmeans", "hierarchical")
K_RANGE = range(4, 13)
SEED = 4200
# Reports with this many tactics or more share one tactic-count group.
MAX_TACTIC_GROUP = 5
TOP_VALUES = 3


def graph_vectors(dataset: dict[str, Any]) -> tuple[list[str], np.ndarray]:
    """One unit-length vector per graph: the mean of its nodes' text embeddings.

    The categorical one-hot columns are left out, so realization status
    (performed / not performed) does not drive the clusters.
    """
    text_dimension = dataset["text_dimension"]
    report_ids = [row["report_id"] for row in dataset["graphs"]]
    vectors = np.stack([row["x"][:, :text_dimension].mean(dim=0).numpy() for row in dataset["graphs"]])
    norms = np.linalg.norm(vectors, axis=1, keepdims=True)
    return report_ids, vectors / np.where(norms > 0, norms, 1)


def strategy_vectors(path: pathlib.Path) -> tuple[list[str], np.ndarray]:
    """Vectors saved by strategy_vectors.py (the tactic-trained R-GCN), normalized to unit length."""
    import torch

    saved = torch.load(path.resolve(), weights_only=True)
    vectors = saved["vectors"].numpy()
    norms = np.linalg.norm(vectors, axis=1, keepdims=True)
    return list(saved["report_ids"]), vectors / np.where(norms > 0, norms, 1)


def cluster(vectors: np.ndarray, method: str, k: int) -> np.ndarray:
    if method == "kmeans":
        return KMeans(n_clusters=k, random_state=SEED, n_init=10).fit_predict(vectors)
    return AgglomerativeClustering(n_clusters=k, linkage="ward").fit_predict(vectors)


def choose_k(vectors: np.ndarray, method: str, k_values: range = K_RANGE) -> tuple[int, dict[int, float]]:
    """The k with the highest silhouette score, and every score tried."""
    scores = {k: float(silhouette_score(vectors, cluster(vectors, method, k))) for k in k_values}
    return max(scores, key=scores.get), scores


def load_tactics(path: pathlib.Path, report_ids: set[str]) -> dict[str, list[str]]:
    tactics = {}
    with path.open(encoding="utf-8") as source:
        for line in source:
            if line.strip():
                row = json.loads(line)
                if str(row["scam_id"]) in report_ids:
                    tactics[str(row["scam_id"])] = row.get("psychological_tactics", [])
    if report_ids - tactics.keys():
        raise ValueError("Some graph reports are not in sskg_sample_5000.jsonl.")
    return tactics


def load_bbb(path: pathlib.Path, report_ids: set[str]) -> tuple[dict[str, float], dict[str, str]]:
    """Dollars lost and scam type per report; a blank amount is read as no money lost (0)."""
    csv.field_size_limit(2**31 - 1)
    amounts: dict[str, float] = {}
    scam_types: dict[str, str] = {}
    with path.open(encoding="utf-8", errors="replace", newline="") as source:
        reader = csv.DictReader(source)
        missing = {"scam_id", "dollars_lost_num", "scam_type"} - set(reader.fieldnames or [])
        if missing:
            raise ValueError(f"BBB file is missing columns: {', '.join(sorted(missing))}.")
        for row in reader:
            report_id = row["scam_id"].strip()
            if report_id in report_ids:
                value = row["dollars_lost_num"].strip()
                amounts[report_id] = float(value) if value else 0.0
                scam_types[report_id] = row["scam_type"].strip() or "Unknown"
    absent = report_ids - amounts.keys()
    if absent:
        raise ValueError(f"{len(absent)} graph reports have no row in the BBB file.")
    return amounts, scam_types


def tactic_group(tactics: list[str]) -> str:
    count = min(len(tactics), MAX_TACTIC_GROUP)
    return f"{count}+" if count == MAX_TACTIC_GROUP else str(count)


def expected_loss(report_ids: list[str], lost: dict[str, bool], group_of: dict[str, str]) -> dict[str, float]:
    """Each report's expected chance of loss: the loss rate of all reports in its group."""
    outcomes: dict[str, list[bool]] = {}
    for report_id in report_ids:
        outcomes.setdefault(group_of[report_id], []).append(lost[report_id])
    rates = {group: sum(values) / len(values) for group, values in outcomes.items()}
    return {report_id: rates[group_of[report_id]] for report_id in report_ids}


def compare(members: list[str], lost: dict[str, bool], expected: dict[str, float]) -> dict[str, float]:
    """A cluster's loss count against an expectation; z treats reports as independent yes/no outcomes."""
    observed = sum(lost[report_id] for report_id in members)
    predicted = sum(expected[report_id] for report_id in members)
    variance = sum(expected[report_id] * (1 - expected[report_id]) for report_id in members)
    return {
        "expected_rate": predicted / len(members),
        "difference": (observed - predicted) / len(members),
        "z_score": (observed - predicted) / math.sqrt(variance) if variance > 0 else 0.0,
    }


def summarize_cluster(
    members: list[str],
    lost: dict[str, bool],
    amounts: dict[str, float],
    tactics: dict[str, list[str]],
    scam_types: dict[str, str],
    expectations: dict[str, dict[str, float]],
) -> dict[str, Any]:
    count = len(members)
    amounts_lost = [amounts[report_id] for report_id in members if lost[report_id]]
    tactic_counts = Counter(tactic for report_id in members for tactic in tactics[report_id])
    type_counts = Counter(scam_types[report_id] for report_id in members)
    return {
        "reports": count,
        "lost_money_rate": sum(lost[report_id] for report_id in members) / count,
        **{f"vs_{name}": compare(members, lost, expected) for name, expected in expectations.items()},
        "median_loss_usd": statistics.median(amounts_lost) if amounts_lost else None,
        "mean_tactic_count": sum(len(tactics[report_id]) for report_id in members) / count,
        "top_scam_types": {name: value / count for name, value in type_counts.most_common(TOP_VALUES)},
        "top_tactics": {name: value / count for name, value in tactic_counts.most_common(TOP_VALUES)},
    }


def group_table(
    report_ids: list[str], lost: dict[str, bool], amounts: dict[str, float], group_of: dict[str, str]
) -> list[dict[str, Any]]:
    """Loss rate and median loss per group, largest group first."""
    rows = []
    for group, size in Counter(group_of[report_id] for report_id in report_ids).most_common():
        members = [report_id for report_id in report_ids if group_of[report_id] == group]
        amounts_lost = [amounts[report_id] for report_id in members if lost[report_id]]
        rows.append(
            {
                "group": group,
                "reports": size,
                "lost_money_rate": sum(lost[report_id] for report_id in members) / size,
                "median_loss_usd": statistics.median(amounts_lost) if amounts_lost else None,
            }
        )
    return rows


def analyze(
    report_ids: list[str],
    labels_by_method: dict[str, np.ndarray],
    lost: dict[str, bool],
    amounts: dict[str, float],
    tactics: dict[str, list[str]],
    scam_types: dict[str, str],
) -> dict[str, Any]:
    tactic_groups = {report_id: tactic_group(tactics[report_id]) for report_id in report_ids}
    expectations = {
        "tactic_count": expected_loss(report_ids, lost, tactic_groups),
        "scam_type": expected_loss(report_ids, lost, scam_types),
    }
    methods = {}
    for method, labels in labels_by_method.items():
        rows = []
        for label in sorted(set(labels.tolist())):
            members = [report_id for report_id, value in zip(report_ids, labels) if value == label]
            rows.append(
                {"cluster": label, **summarize_cluster(members, lost, amounts, tactics, scam_types, expectations)}
            )
        observed = [row["lost_money_rate"] for row in rows]
        methods[method] = {
            "k": len(rows),
            "observed_rate_range": [min(observed), max(observed)],
            "clusters": rows,
            "assignments": dict(zip(report_ids, labels.tolist())),
        }

    amounts_lost = [amounts[report_id] for report_id in report_ids if lost[report_id]]
    return {
        "reports": len(report_ids),
        "lost_money_rate": sum(lost[report_id] for report_id in report_ids) / len(report_ids),
        "median_loss_usd": statistics.median(amounts_lost) if amounts_lost else None,
        "by_tactic_count": sorted(group_table(report_ids, lost, amounts, tactic_groups), key=lambda row: row["group"]),
        "by_scam_type": group_table(report_ids, lost, amounts, scam_types),
        "methods": methods,
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Q2 (preliminary): cluster whole SSKGs and compare loss rates with tactic count and scam type."
    )
    parser.add_argument(
        "--loss-csv",
        type=pathlib.Path,
        required=True,
        help="BBB export with scam_id, dollars_lost_num and scam_type columns (kept outside the repository).",
    )
    parser.add_argument("--graphs", type=pathlib.Path, default=DEFAULT_GRAPHS)
    parser.add_argument(
        "--vectors",
        type=pathlib.Path,
        help="Cluster these strategy vectors (from strategy_vectors.py) instead of averaged node text.",
    )
    parser.add_argument(
        "--output", type=pathlib.Path, help="Default: results/<graphs file name>_q2_loss_by_cluster.json."
    )
    parser.add_argument("--k", type=int, help="Use this number of clusters instead of choosing k by silhouette.")
    return parser.parse_args()


def print_summary(analysis: dict[str, Any]) -> None:
    print(
        f"{analysis['reports']} reports; {analysis['lost_money_rate']:.0%} lost money "
        f"(median ${analysis['median_loss_usd']:,.0f} among those who lost)."
    )
    print("\nLoss rate by number of tactics:")
    for row in analysis["by_tactic_count"]:
        print(f"  {row['group']:>2} tactics: {row['reports']:5d} reports, {row['lost_money_rate']:.0%} lost money")
    print("\nLoss rate by BBB scam type (largest 8):")
    for row in analysis["by_scam_type"][:8]:
        print(f"  {row['group'][:30]:30s} {row['reports']:5d} reports, {row['lost_money_rate']:.0%} lost money")

    for method, result in analysis["methods"].items():
        silhouette = result["silhouette_by_k"][result["k"]]
        print(
            f"\n{method}: k={result['k']} (silhouette {silhouette:.3f}), loss rate across clusters "
            f"{result['observed_rate_range'][0]:.0%}-{result['observed_rate_range'][1]:.0%}"
        )
        print("  Expected = the loss rate if only tactic count, or only scam type, mattered.")
        print("  cluster  reports  lost | expected: tactics  type | z vs type  median $  top scam type")
        for row in sorted(result["clusters"], key=lambda item: item["lost_money_rate"], reverse=True):
            median = f"{row['median_loss_usd']:,.0f}" if row["median_loss_usd"] is not None else "-"
            scam_type, share = next(iter(row["top_scam_types"].items()))
            print(
                f"  {row['cluster']:7d}  {row['reports']:7d}  {row['lost_money_rate']:4.0%} | "
                f"{row['vs_tactic_count']['expected_rate']:16.0%}  {row['vs_scam_type']['expected_rate']:4.0%} | "
                f"{row['vs_scam_type']['z_score']:+9.1f}  {median:>8}  {scam_type[:22]} {share:.0%}"
            )
    print("\n|z vs type| of 3 or more: the cluster's loss rate differs from what its scam types predict.")


def main() -> None:
    args = parse_args()
    if args.k is not None and args.k < 2:
        raise SystemExit("--k must be at least 2.")
    if args.vectors:
        report_ids, vectors = strategy_vectors(args.vectors)
        vector_description = "strategy vector: mean-pooled hidden layer of the R-GCN trained on tactics, unit length"
        input_name = args.vectors
    else:
        import torch

        report_ids, vectors = graph_vectors(torch.load(args.graphs.resolve(), weights_only=True))
        vector_description = "mean of node text embeddings (Model2Vec), unit length; categorical attributes excluded"
        input_name = args.graphs
    id_set = set(report_ids)
    tactics = load_tactics(SOURCE_PATH, id_set)
    amounts, scam_types = load_bbb(args.loss_csv.resolve(), id_set)
    lost = {report_id: amount > 0 for report_id, amount in amounts.items()}

    labels_by_method = {}
    silhouettes = {}
    for method in CLUSTER_METHODS:
        if args.k is None:
            k, silhouettes[method] = choose_k(vectors, method)
        else:
            k = args.k
            silhouettes[method] = {k: float(silhouette_score(vectors, cluster(vectors, method, k)))}
        labels_by_method[method] = cluster(vectors, method, k)

    analysis = analyze(report_ids, labels_by_method, lost, amounts, tactics, scam_types)
    for method in CLUSTER_METHODS:
        analysis["methods"][method]["silhouette_by_k"] = silhouettes[method]
    analysis["graphs"] = input_name.name
    analysis["graph_vector"] = vector_description
    analysis["notes"] = [
        "A blank dollars_lost is read as no money lost; it may also mean the amount was not reported.",
        "Expected rates: the overall loss rate of reports with the same number of tactics, or the same scam type.",
        "z-scores treat reports as independent and are not corrected for testing many clusters; treat |z| < 3 as weak.",
        "Unless the graphs were built with --drop-outcome-events, node text includes the victim's own payments.",
    ]
    output_path = (args.output or STEP3_ROOT / "results" / f"{input_name.stem}_q2_loss_by_cluster.json").resolve()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(analysis, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print_summary(analysis)
    print(f"\nSaved {output_path}")


if __name__ == "__main__":
    main()
