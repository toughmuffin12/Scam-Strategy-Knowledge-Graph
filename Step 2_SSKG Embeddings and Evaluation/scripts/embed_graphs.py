from __future__ import annotations

import argparse
import json
import os
import pathlib
import tempfile
from collections.abc import Iterable
from typing import Any


STEP2_ROOT = pathlib.Path(__file__).resolve().parents[1]
REPO_ROOT = STEP2_ROOT.parent
STEP1_DATA = REPO_ROOT / "Step 1_SSKG Construction" / "sample_release" / "data"
DEFAULT_INPUT = STEP1_DATA / "refined_sskg_109.jsonl"
DEFAULT_OUTPUT = STEP2_ROOT / "results" / "refined_sskg_109_embeddings.jsonl"
DEFAULT_MODEL = "minishlab/potion-base-8M"


def graph_text_units(record: dict[str, Any]) -> list[str]:
    nodes = record.get("nodes")
    edges = record.get("edges")
    if not isinstance(nodes, list) or not isinstance(edges, list):
        raise ValueError("Each record must contain node and edge lists.")

    node_labels: dict[str, str] = {}
    units: list[str] = []
    for node in nodes:
        if not isinstance(node, dict):
            raise ValueError("Each node must be a JSON object.")
        node_id = node.get("node_id")
        label = node.get("label")
        if isinstance(node_id, str) and isinstance(label, str):
            node_labels[node_id] = label

        parts = [
            f"Node type: {node.get('entity_type', '')}.",
            f"Label: {label or ''}.",
            f"Description: {node.get('description', '')}.",
        ]
        for field, title in (
            ("actor_or_speaker", "Actor or speaker"),
            ("assertion_source", "Assertion source"),
            ("assertion_mode", "Assertion mode"),
            ("status", "Status"),
            ("speech_act_kind", "Speech act"),
        ):
            value = node.get(field)
            if value:
                parts.append(f"{title}: {value}.")
        evidence = node.get("evidence")
        if isinstance(evidence, dict) and evidence.get("quote"):
            parts.append(f"Evidence: {evidence['quote']}")
        unit = " ".join(parts).strip()
        if unit.strip(" ."):
            units.append(unit)

    for edge in edges:
        if not isinstance(edge, dict):
            raise ValueError("Each edge must be a JSON object.")
        source = node_labels.get(edge.get("source_id"), "unknown source")
        target = node_labels.get(edge.get("target_id"), "unknown target")
        relation = edge.get("relation_type", "")
        normalized = edge.get("relation_normalized")
        parts = [
            f"Directed relation: {source} --[{relation}]--> {target}.",
        ]
        if normalized and normalized != relation:
            parts.append(f"Normalized relation: {normalized}.")
        if edge.get("description"):
            parts.append(f"Description: {edge['description']}.")
        evidence = edge.get("evidence")
        if isinstance(evidence, dict) and evidence.get("quote"):
            parts.append(f"Evidence: {evidence['quote']}")
        units.append(" ".join(parts))

    if not units:
        raise ValueError("Cannot create an embedding for a graph with no nodes or edges.")
    return units


def load_records(path: pathlib.Path) -> list[dict[str, Any]]:
    records: list[dict[str, Any]] = []
    with path.open(encoding="utf-8") as source:
        for line_number, line in enumerate(source, start=1):
            try:
                record = json.loads(line)
            except json.JSONDecodeError as error:
                raise ValueError(f"Invalid JSON on line {line_number}: {error.msg}") from error
            if not isinstance(record, dict):
                raise ValueError(f"Expected a JSON object on line {line_number}.")
            graph = record.get("graph")
            if not isinstance(graph, dict) or not graph.get("report_id"):
                raise ValueError(f"Missing graph.report_id on line {line_number}.")
            records.append(record)
    if not records:
        raise ValueError(f"No records found in {path}.")
    return records


def embed_records(
    records: list[dict[str, Any]],
    model_name: str,
    batch_size: int,
) -> list[dict[str, Any]]:
    from model2vec import StaticModel

    units_by_record = [graph_text_units(record) for record in records]
    all_units = [unit for units in units_by_record for unit in units]
    model = StaticModel.from_pretrained(model_name, force_download=False)
    batches = [
        model.encode(all_units[start : start + batch_size], normalize=True)
        for start in range(0, len(all_units), batch_size)
    ]

    import numpy as np

    embeddings = np.concatenate(batches, axis=0)
    dimension = int(embeddings.shape[1])
    output: list[dict[str, Any]] = []
    offset = 0
    for record, units in zip(records, units_by_record, strict=True):
        graph_vectors = embeddings[offset : offset + len(units)]
        offset += len(units)
        vector = np.mean(graph_vectors, axis=0)
        norm = float(np.linalg.norm(vector))
        if norm == 0:
            raise RuntimeError(f"Embedding aggregation produced a zero vector for report {record['graph']['report_id']}.")
        vector = (vector / norm).tolist()
        output.append(
            {
                **record,
                "embedding": {
                    "model": model_name,
                    "dimension": dimension,
                    "aggregation": "mean of normalized node and edge embeddings, then normalized",
                    "vector": vector,
                },
            }
        )
    return output


def write_jsonl_atomic(path: pathlib.Path, records: Iterable[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary_path: pathlib.Path | None = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="w", encoding="utf-8", newline="\n", dir=path.parent, delete=False
        ) as temporary:
            temporary_path = pathlib.Path(temporary.name)
            for record in records:
                temporary.write(json.dumps(record, ensure_ascii=False, separators=(",", ":")) + "\n")
        os.replace(temporary_path, path)
    finally:
        if temporary_path is not None and temporary_path.exists():
            temporary_path.unlink()


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Create local Model2Vec embeddings for SSKG JSONL graphs."
    )
    parser.add_argument("--input", type=pathlib.Path, default=DEFAULT_INPUT)
    parser.add_argument("--output", type=pathlib.Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--model", default=DEFAULT_MODEL)
    parser.add_argument("--batch-size", type=int, default=32)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    input_path = args.input.resolve()
    output_path = args.output.resolve()
    if input_path == output_path:
        raise SystemExit("Input and output paths must be different.")
    if args.batch_size < 1:
        raise SystemExit("--batch-size must be at least 1.")

    records = load_records(input_path)
    embedded_records = embed_records(records, args.model, args.batch_size)
    write_jsonl_atomic(output_path, embedded_records)
    print(f"Embedded {len(embedded_records)} graphs with {args.model} -> {output_path}")


if __name__ == "__main__":
    main()
