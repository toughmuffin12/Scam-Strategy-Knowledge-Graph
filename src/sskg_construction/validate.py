"""Complete structural validation; semantic entailment remains a separate review."""
from __future__ import annotations
from collections import defaultdict
from pathlib import Path
from .schema_io import validator_for


_SCHEMA_DIR = Path(__file__).resolve().parents[2] / "schemas"


def validate_graph(graph: dict, narrative: str, schema_dir: Path | None = None) -> list[dict]:
    errors: list[dict] = []
    schema_dir = Path(schema_dir) if schema_dir else _SCHEMA_DIR
    try:
        v = validator_for(schema_dir, "incident_graph.schema.json")
        for err in v.iter_errors(graph):
            errors.append({"code": "incident_schema", "path": list(err.absolute_path), "message": err.message})
    except Exception as exc:
        return [{"code": "validator_unavailable", "detail": type(exc).__name__}]
    nodes = graph.get("nodes", []) if isinstance(graph, dict) else []
    edges = graph.get("edges", []) if isinstance(graph, dict) else []
    node_ids = [n.get("node_id") for n in nodes if isinstance(n, dict)]
    if len(node_ids) != len(set(node_ids)): errors.append({"code": "duplicate_node_id"})
    by_id = {n.get("node_id"): n for n in nodes if isinstance(n, dict)}
    local_ids=[n.get("local_id") for n in nodes if isinstance(n,dict) and n.get("local_id")]
    if len(local_ids)!=len(set(local_ids)): errors.append({"code":"duplicate_node_local_id"})
    for node in nodes:
        if not isinstance(node, dict): continue
        cls = node.get("node_class")
        if cls not in {"Event", "Entity"}: continue
        spans = node.get("evidence", [])
        if not spans: errors.append({"code": "missing_node_evidence", "node_id": node.get("node_id")})
        for span in spans:
            if not _valid_span(narrative, span): errors.append({"code": "invalid_node_evidence", "node_id": node.get("node_id")})
        if cls == "Event":
            for span in node.get("temporal_mentions",[]):
                if not _valid_span(narrative,span): errors.append({"code":"invalid_temporal_mention_evidence","node_id":node.get("node_id")})
            assertion = node.get("assertion") or {}
            src = assertion.get("source_entity_id")
            if src is not None and src not in by_id:
                errors.append({"code": "invalid_assertion_source_reference", "node_id": node.get("node_id"), "source_id": src})
            speaker=node.get("speaker_id")
            if speaker is not None and (speaker not in by_id or by_id[speaker].get("node_class")!="Entity"):
                errors.append({"code":"invalid_speaker_reference","node_id":node.get("node_id"),"source_id":speaker})
            if node.get("modality") in {"requested", "promised", "intended", "conditional", "hypothetical", "possible"} and node.get("realization_status") == "performed":
                errors.append({"code": "nonactual_modality_marked_performed", "node_id": node.get("node_id")})
    edge_ids = [e.get("edge_id") for e in edges if isinstance(e, dict)]
    if len(edge_ids) != len(set(edge_ids)): errors.append({"code": "duplicate_edge_id"})
    temporal = defaultdict(set)
    for edge in edges:
        if not isinstance(edge, dict): continue
        src, dst = by_id.get(edge.get("source_id")), by_id.get(edge.get("target_id"))
        if src is None or dst is None:
            errors.append({"code": "invalid_endpoint", "edge_id": edge.get("edge_id")}); continue
        for span in edge.get("evidence", []):
            if not _valid_span(narrative, span): errors.append({"code": "invalid_edge_evidence", "edge_id": edge.get("edge_id")})
        fam = edge.get("relation_family")
        expected = {"temporal": ("Event", "Event"), "interaction": ("Event", "Event"),
                    "dependency": ("Event", "Event"), "causal": ("Event", "Event"),
                    "semantic_role": ("Event", "Entity"), "entity_relation": ("Entity", "Entity")}.get(fam)
        if expected and (src.get("node_class"), dst.get("node_class")) != expected:
            errors.append({"code": "relation_family_endpoint_classes", "edge_id": edge.get("edge_id"), "expected": expected})
        predicate = str(edge.get("predicate_raw", "")).upper().replace(" ", "_")
        if fam == "temporal":
            kind = edge.get("temporal_kind")
            strict = kind in {"precedence", "immediate_precedence"}
            immediate_labels={"IMMEDIATELY_PRECEDES","IMMEDIATE_PRECEDES","IMMEDIATELY_FOLLOWS","IMMEDIATE_FOLLOWS"}
            strict_labels={"BEFORE","PRECEDES","OCCURS_BEFORE","EARLIER_THAN","AFTER","FOLLOWS","SUCCEEDS","OCCURS_AFTER"}
            overlap_labels={"OVERLAPS","CO_OCCURS_WITH","DURING"}
            expected_kind="immediate_precedence" if predicate in immediate_labels else "precedence" if predicate in strict_labels else "overlap" if predicate in overlap_labels else None
            if expected_kind and kind not in {None,"unknown",expected_kind}:
                errors.append({"code":"temporal_kind_predicate_conflict","edge_id":edge.get("edge_id"),"predicate":predicate,"temporal_kind":kind})
            inverse = predicate in {"AFTER", "FOLLOWS", "SUCCEEDS", "OCCURS_AFTER"}
            label_order=predicate in strict_labels|immediate_labels
            if strict or (kind in {None,"unknown"} and label_order):
                temporal[edge["target_id"] if inverse else edge["source_id"]].add(edge["source_id"] if inverse else edge["target_id"])
        if predicate == "REQUESTS_CONTENT":
            if not (src.get("event_kind") == "communication" and str(src.get("speech_act") or "").lower() == "request" and src.get("realization_status") == "performed" and dst.get("event_kind") == "proposition" and dst.get("modality") == "requested" and dst.get("realization_status") in {"unknown", "not_performed"}):
                errors.append({"code": "requests_content_contract", "edge_id": edge.get("edge_id")})
        if predicate == "PROMISES_CONTENT":
            if not (src.get("event_kind") == "communication" and str(src.get("speech_act") or "").lower() == "promise" and src.get("realization_status") == "performed" and dst.get("event_kind") == "proposition" and dst.get("modality") == "promised" and dst.get("realization_status") in {"unknown", "not_performed"}):
                errors.append({"code": "promises_content_contract", "edge_id": edge.get("edge_id")})
    if _has_cycle(temporal): errors.append({"code": "strict_precedence_cycle"})
    return errors


def _valid_span(text: str, span: dict) -> bool:
    return bool(isinstance(span, dict) and isinstance(span.get("quote"), str) and span["quote"].strip()
        and isinstance(span.get("start_char"), int) and isinstance(span.get("end_char"), int)
        and span.get("offset_unit") == "unicode_codepoint" and span.get("end_inclusive") is False
        and 0 <= span["start_char"] < span["end_char"] <= len(text)
        and text[span["start_char"]:span["end_char"]] == span["quote"])


def _has_cycle(adjacency: dict[str, set[str]]) -> bool:
    visiting: set[str] = set(); visited: set[str] = set()
    def visit(node: str) -> bool:
        if node in visiting: return True
        if node in visited: return False
        visiting.add(node)
        if any(visit(child) for child in adjacency.get(node, set())): return True
        visiting.remove(node); visited.add(node); return False
    return any(visit(node) for node in adjacency)
