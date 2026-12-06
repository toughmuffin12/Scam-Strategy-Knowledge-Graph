from __future__ import annotations

import argparse
import json
import pathlib
import re
from collections import Counter
from typing import Any


STEP3_ROOT = pathlib.Path(__file__).resolve().parents[1]
REPO_ROOT = STEP3_ROOT.parent
DISCOVERY_DATA = REPO_ROOT / "SSKG-based Scam Strategy Discovery" / "data"
# The 2,238-graph snapshot shared by the strategy-discovery framework.
DEFAULT_INPUT = DISCOVERY_DATA / "stage1_graph_learning" / "graphs"
RESULTS = STEP3_ROOT / "results"
DEFAULT_MODEL = "minishlab/potion-base-8M"
TOP_RELATIONS = 10
TOP_CATEGORIES = 8
OTHER = "OTHER"
NONE = "none"

# Categorical node attributes used as one-hot features. Each entry lists the
# field names to try in order: the current Stage 1 name first, then the name
# used by the earlier refined sskg_graph_v1 graphs.
CATEGORICAL_FIELDS = {
    "node_class": ("node_class", "entity_type"),
    "realization_status": ("realization_status", "status"),
    "modality": ("modality",),
    "polarity": ("polarity",),
    "speech_act": ("speech_act", "speech_act_kind"),
}


# Payment words that mark an event as the victim paying (or not paying), which
# is the outcome Q4 predicts.
PAYMENT_PATTERN = re.compile(
    r"\b(pa(y|ys|id|ying|yment|yments)|wire[ds]?|wiring|gift ?cards?|bitcoin|crypto\w*|zelle|venmo|cash ?app"
    r"|paypal|money ?orders?|deposit(ed|ing)?|purchas(e|ed|es|ing)|bought|refund\w*|charged)\b|\$\d",
    re.IGNORECASE,
)


def report_id(record: dict[str, Any]) -> str:
    """Current graphs store report_id at the top level; earlier graphs under graph.report_id."""
    value = record.get("report_id") or (record.get("graph") or {}).get("report_id")
    if not value:
        raise ValueError("Graph record has no report_id.")
    return str(value)


def load_graph_learning_file(path: pathlib.Path) -> dict[str, Any]:
    """One graph from the strategy-discovery graph-learning snapshot (a PyTorch Geometric file).

    Those files keep the original Stage 1 node and edge records in
    node_attributes and edge_attributes; only those records are used, so the
    graph is converted exactly like a raw_graph.json file. They are pickled
    objects, so load them only from the project's own repository.
    """
    import torch

    graph = torch.load(path, map_location="cpu", weights_only=False)
    return {"report_id": graph.report_id, "nodes": graph.node_attributes, "edges": graph.edge_attributes}


def load_graphs(path: pathlib.Path) -> list[dict[str, Any]]:
    """Load a folder of <report_id>/raw_graph.json files, a folder of graph-learning
    <report_id>.pt files, or a JSONL file with one graph per line."""
    if path.is_dir():
        json_files = sorted(path.glob("*/raw_graph.json"))
        if json_files:
            records = [json.loads(file.read_text(encoding="utf-8")) for file in json_files]
        else:
            records = [load_graph_learning_file(file) for file in sorted(path.glob("*.pt"))]
    else:
        with path.open(encoding="utf-8") as source:
            records = [json.loads(line) for line in source if line.strip()]
    if not records:
        raise ValueError(f"No graphs found in {path}.")
    for record in records:
        if not isinstance(record.get("nodes"), list) or not isinstance(record.get("edges"), list):
            raise ValueError(f"Graph {report_id(record)} must contain node and edge lists.")
    ids = [report_id(record) for record in records]
    if len(ids) != len(set(ids)):
        raise ValueError("Input contains duplicate report IDs.")
    return records


def node_value(node: dict[str, Any], feature: str) -> str:
    for field in CATEGORICAL_FIELDS[feature]:
        value = node.get(field)
        if isinstance(value, str) and value.strip():
            return value.strip().lower()
    return NONE


def is_outcome_event(node: dict[str, Any]) -> bool:
    """An event about money changing hands that is not a request, offer or promise.

    "Paid 720 USD by Western Union" is an outcome; "caller asks for payment"
    (a request) and "will receive a refund" (promised) are kept as strategy.
    """
    return (
        node_value(node, "node_class") == "event"
        and node_value(node, "modality") in ("actual", "unknown", NONE)
        and node_value(node, "speech_act") == NONE
        and bool(PAYMENT_PATTERN.search(str(node.get("label") or "")))
    )


def drop_outcome_events(record: dict[str, Any]) -> tuple[dict[str, Any], int]:
    """A copy of the graph without outcome events and the edges that touch them."""
    removed = {node["node_id"] for node in record["nodes"] if is_outcome_event(node)}
    masked = {
        **record,
        "nodes": [node for node in record["nodes"] if node["node_id"] not in removed],
        "edges": [
            edge
            for edge in record["edges"]
            if edge.get("source_id") not in removed and edge.get("target_id") not in removed
        ],
    }
    return masked, len(removed)


def relation_name(edge: dict[str, Any]) -> str:
    """Use the broad relation family when present; otherwise fall back to the relation name.

    Current Stage 1 graphs have seven relation families (semantic_role,
    interaction, temporal, ...). Earlier refined graphs only have
    relation_normalized / relation_type.
    """
    for field in ("relation_family", "relation_normalized", "relation_type", "predicate_raw"):
        value = edge.get(field)
        if isinstance(value, str) and value.strip() and value != "UNMAPPED":
            return value.strip().upper()
    return OTHER


def top_values(values: Counter, limit: int) -> list[str]:
    ranked = sorted(values.items(), key=lambda item: (-item[1], item[0]))
    return [name for name, _ in ranked if name not in (OTHER, NONE)][:limit]


def build_vocabularies(
    records: list[dict[str, Any]],
    top_relations: int = TOP_RELATIONS,
    top_categories: int = TOP_CATEGORIES,
) -> tuple[dict[str, list[str]], list[str]]:
    """Per-feature category lists (most frequent values + OTHER + none) and relation list (+ OTHER)."""
    categories = {}
    for feature in CATEGORICAL_FIELDS:
        counts = Counter(node_value(node, feature) for record in records for node in record["nodes"])
        categories[feature] = [*top_values(counts, top_categories), OTHER, NONE]
    relation_counts = Counter(relation_name(edge) for record in records for edge in record["edges"])
    return categories, [*top_values(relation_counts, top_relations), OTHER]


def node_text(node: dict[str, Any]) -> str:
    label = str(node.get("label") or "").strip()
    description = str(node.get("description") or "").strip()
    return f"{label}. {description}".strip(" .") or "unlabeled node"


def category_index(value: str, options: list[str]) -> int:
    return options.index(value) if value in options else options.index(OTHER)


def graph_structure(
    record: dict[str, Any], categories: dict[str, list[str]], relations: list[str]
) -> dict[str, Any]:
    """Convert one graph record into plain lists: node texts, categorical ids and typed edges.

    Each edge is stored twice: forward with its relation id, and reversed with
    relation id + len(relations), so messages flow in both directions.
    """
    nodes = record["nodes"]
    if not nodes:
        raise ValueError("Cannot build a graph with no nodes.")
    index_by_id = {node["node_id"]: index for index, node in enumerate(nodes)}

    sources: list[int] = []
    targets: list[int] = []
    edge_types: list[int] = []
    skipped_edges = 0
    for edge in record["edges"]:
        source = index_by_id.get(edge.get("source_id"))
        target = index_by_id.get(edge.get("target_id"))
        if source is None or target is None:
            skipped_edges += 1
            continue
        relation = category_index(relation_name(edge), relations)
        sources += [source, target]
        targets += [target, source]
        edge_types += [relation, relation + len(relations)]

    return {
        "report_id": report_id(record),
        "node_texts": [node_text(node) for node in nodes],
        "categorical_ids": {
            feature: [category_index(node_value(node, feature), options) for node in nodes]
            for feature, options in categories.items()
        },
        "edge_index": [sources, targets],
        "edge_type": edge_types,
        "skipped_edges": skipped_edges,
    }


def build_graphs(
    records: list[dict[str, Any]], model_name: str, top_relations: int, top_categories: int
) -> dict[str, Any]:
    import torch
    from model2vec import StaticModel

    categories, relations = build_vocabularies(records, top_relations, top_categories)
    structures = [graph_structure(record, categories, relations) for record in records]

    model = StaticModel.from_pretrained(model_name, force_download=False)
    all_texts = [text for structure in structures for text in structure["node_texts"]]
    text_vectors = torch.as_tensor(model.encode(all_texts, normalize=True), dtype=torch.float32)

    graphs: list[dict[str, Any]] = []
    offset = 0
    for structure in structures:
        count = len(structure["node_texts"])
        one_hots = [
            torch.nn.functional.one_hot(
                torch.tensor(structure["categorical_ids"][feature]), num_classes=len(options)
            ).float()
            for feature, options in categories.items()
        ]
        graphs.append(
            {
                "report_id": structure["report_id"],
                "x": torch.cat((text_vectors[offset : offset + count], *one_hots), dim=1),
                "edge_index": torch.tensor(structure["edge_index"], dtype=torch.long).reshape(2, -1),
                "edge_type": torch.tensor(structure["edge_type"], dtype=torch.long),
            }
        )
        offset += count

    return {
        "graphs": graphs,
        "categories": categories,
        "relations": relations,
        "num_relations": 2 * len(relations),
        "embedding_model": model_name,
        "text_dimension": int(text_vectors.shape[1]),
        "skipped_edges": sum(structure["skipped_edges"] for structure in structures),
    }


def default_output(graph_count: int, masked: bool) -> pathlib.Path:
    """Name outputs by graph count, so different inputs never overwrite each other."""
    suffix = "_outcome_masked" if masked else ""
    return RESULTS / f"stage1_{graph_count}_graphs{suffix}.pt"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Convert SSKG graphs into typed graphs for the Step 3 R-GCN."
    )
    parser.add_argument(
        "--input",
        type=pathlib.Path,
        default=DEFAULT_INPUT,
        help=(
            "A folder of graph-learning <report_id>.pt files (default: the 2,238-graph snapshot), "
            "a folder of <report_id>/raw_graph.json files, or a JSONL file with one graph per line."
        ),
    )
    parser.add_argument(
        "--output",
        type=pathlib.Path,
        help="Default: results/stage1_<graph count>_graphs.pt, with _outcome_masked added by --drop-outcome-events.",
    )
    parser.add_argument(
        "--drop-outcome-events",
        action="store_true",
        help="Remove events where money was or was not paid (not requests or promises), for loss prediction.",
    )
    parser.add_argument("--model", default=DEFAULT_MODEL)
    parser.add_argument("--top-relations", type=int, default=TOP_RELATIONS)
    parser.add_argument("--top-categories", type=int, default=TOP_CATEGORIES)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if args.top_relations < 1 or args.top_categories < 1:
        raise SystemExit("--top-relations and --top-categories must be at least 1.")

    import torch

    records = load_graphs(args.input.resolve())
    dropped_events = 0
    if args.drop_outcome_events:
        masked = [drop_outcome_events(record) for record in records]
        records = [record for record, _ in masked]
        dropped_events = sum(count for _, count in masked)
    usable = [record for record in records if record["nodes"]]
    skipped_reports = len(records) - len(usable)
    if not usable:
        raise SystemExit("No graphs with nodes were found in the input.")

    dataset = build_graphs(usable, args.model, args.top_relations, args.top_categories)
    dataset["input"] = args.input.name
    dataset["skipped_empty_reports"] = skipped_reports
    dataset["dropped_outcome_events"] = dropped_events

    output_path = (args.output or default_output(len(dataset["graphs"]), args.drop_outcome_events)).resolve()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(dataset, output_path)
    print(f"Built {len(dataset['graphs'])} graphs from {args.input.name} -> {output_path}")
    print(f"Skipped {skipped_reports} empty reports and {dataset['skipped_edges']} edges with unknown endpoints.")
    if args.drop_outcome_events:
        print(f"Removed {dropped_events} outcome events (money paid or not paid) and their edges.")
    for feature, options in dataset["categories"].items():
        print(f"{feature}: {', '.join(options)}")
    print(f"Relations: {', '.join(dataset['relations'])} (each also has a reverse type)")


if __name__ == "__main__":
    main()
