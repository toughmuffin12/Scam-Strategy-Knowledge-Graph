"""Stage 2 context construction and definition checks; no early canonicalization."""
from __future__ import annotations
from collections import defaultdict


def collect_definition_contexts(graphs: list[dict]) -> dict[str, list[dict]]:
    contexts: dict[str, list[dict]] = defaultdict(list)
    for graph in graphs:
        rid = graph["report_id"]
        for node in graph["nodes"]:
            if node["node_class"] == "Event":
                label = node["event_type_raw"]
                contexts[f"event_type::{label}::"].append({"report_id": rid, "instance_id": node["node_id"], "description": node["description"], "evidence": [s["quote"] for s in node["evidence"]]})
            else:
                label = node["entity_type_raw"]
                contexts[f"entity_type::{label}::"].append({"report_id": rid, "instance_id": node["node_id"], "description": node["description"], "evidence": [s["quote"] for s in node["evidence"]]})
        for edge in graph["edges"]:
            label = edge["predicate_raw"]
            semantic_class = "semantic_role" if edge["relation_family"] == "semantic_role" else "relation_predicate"
            domain, range_ = _node_class(graph, edge["source_id"]), _node_class(graph, edge["target_id"])
            signature=f"{domain}>{range_}"
            contexts[f"{semantic_class}::{label}::{signature}"].append({"report_id": rid, "instance_id": edge["edge_id"], "description": edge["description"], "domain_class": domain, "range_class": range_, "evidence": [s["quote"] for s in edge["evidence"]]})
    return dict(contexts)


def _node_class(graph: dict, node_id: str) -> str:
    return next((n["node_class"] for n in graph["nodes"] if n["node_id"] == node_id), "UNKNOWN")


def validate_definition(definition: dict, contexts: dict[str, list[dict]]) -> list[str]:
    errors = []
    key = definition.get("context_key") or f"{definition.get('semantic_class')}::{definition.get('raw_label')}::"
    expected_prefix=f"{definition.get('semantic_class')}::{definition.get('raw_label')}::"
    if not key.startswith(expected_prefix): errors.append("context_key_label_or_class_mismatch")
    if key not in contexts:
        errors.append("definition_has_no_observed_instance")
    if definition.get("semantic_class") in {"relation_predicate","semantic_role"}:
        observed = {(x["domain_class"], x["range_class"]) for x in contexts.get(key, [])}
        declared = {(d, r) for d in definition.get("domain", []) for r in definition.get("range", [])}
        if observed - declared:
            errors.append("declared_domain_range_excludes_observed_use")
    if not definition.get("near_miss_distinctions"):
        errors.append("missing_distinctions_from_related_terms")
    valid_ids={x["instance_id"] for x in contexts.get(key, [])}
    if not definition.get("evidence_context_ids"): errors.append("missing_evidence_context_ids")
    if not set(definition.get("evidence_context_ids", [])) <= valid_ids:
        errors.append("unknown_evidence_context_id")
    return errors


def prompt_context_sample(contexts: dict[str, list[dict]], max_per_key: int = 8,
                          max_excerpt_chars: int = 500) -> dict[str, list[dict]]:
    """Deterministic hash-ranked and character-bounded context; full records remain saved."""
    import hashlib
    result={}
    for key, rows in contexts.items():
        picked=sorted(rows,key=lambda x:hashlib.sha256(x["instance_id"].encode()).hexdigest())[:max_per_key]
        result[key]=[]
        for row in picked:
            excerpts=[q[:max_excerpt_chars] for q in row.get("evidence",[])[:2]]
            result[key].append({**row,"description":row.get("description","")[:max_excerpt_chars],"evidence":excerpts,
                                "context_excerpt_note":"description and exact quote prefixes are capped for prompt size; complete source context is retained in definition_contexts_full.json"})
    return result
