"""Conservative retrieval and traceable type mappings; never merges instances."""
from __future__ import annotations
import re
from .validate import validate_graph


def _tokens(text: str) -> set[str]:
    return {x for x in re.findall(r"[a-z0-9]+", text.lower()) if len(x) > 1}


def lexical_score(a: str, b: str) -> float:
    aa, bb = _tokens(a), _tokens(b)
    return len(aa & bb) / len(aa | bb) if aa and bb else 0.0


def retrieve_candidates(query: str, candidates: list[dict], top_k: int = 5, embed_fn=None) -> list[dict]:
    """Embeddings may propose candidates; lexical overlap is a no-dependency baseline."""
    scored = []
    qvec = embed_fn([query])[0] if embed_fn else None
    for candidate in candidates:
        text = candidate.get("raw_label", "") + " " + candidate.get("definition", "")
        if embed_fn:
            import math
            cvec = embed_fn([text])[0]
            dot = sum(x*y for x, y in zip(qvec, cvec)); den = math.sqrt(sum(x*x for x in qvec)*sum(y*y for y in cvec))
            score = dot / den if den else 0.0
            method = "embedding_candidate_only"
        else:
            score, method = lexical_score(query, text), "lexical_candidate_only"
        scored.append({"candidate": candidate, "score": score, "retrieval_method": method})
    return sorted(scored, key=lambda x: (-x["score"], x["candidate"].get("canonical_id", "")))[:top_k]


def apply_mappings(graph: dict, mappings: list[dict], narrative: str) -> dict:
    """Assign canonical IDs only for explicit equivalence decisions; raw semantics survive."""
    by_key = {(m["semantic_class"], m["raw_label"], m.get("context_key", "")): m for m in mappings}
    canonical_ids={m.get("canonical_id") for m in mappings if m.get("canonical_id")}
    out = {**graph, "nodes": [dict(n) for n in graph["nodes"]], "edges": [dict(e) for e in graph["edges"]]}
    for node in out["nodes"]:
        cls = "event_type" if node["node_class"] == "Event" else "entity_type"
        raw = node.get("event_type_raw" if cls == "event_type" else "entity_type_raw")
        node["canonical_type_id"] = None
        mapping = by_key.get((cls, raw, f"{cls}::{raw}::"))
        if mapping and mapping.get("decision") not in {"uncertain", "unmapped"} and mapping.get("canonical_id"):
            if mapping["canonical_id"] not in canonical_ids: raise ValueError("canonical_mapping_target_missing")
            node["canonical_type_id"] = mapping["canonical_id"]
    for edge in out["edges"]:
        edge["canonical_predicate_id"] = None
        node_by_id={n["node_id"]:n for n in out["nodes"]}
        sig=f"{node_by_id[edge['source_id']]['node_class']}>{node_by_id[edge['target_id']]['node_class']}"
        cls = "semantic_role" if edge["relation_family"] == "semantic_role" else "relation_predicate"
        mapping = by_key.get((cls, edge["predicate_raw"], f"{cls}::{edge['predicate_raw']}::{sig}"))
        if mapping and mapping.get("decision") not in {"uncertain", "unmapped"} and mapping.get("canonical_id"):
            if mapping["canonical_id"] not in canonical_ids: raise ValueError("canonical_mapping_target_missing")
            edge["canonical_predicate_id"] = mapping["canonical_id"]
    errors = validate_graph(out, narrative)
    if errors:
        raise ValueError(f"Canonicalization changed graph integrity: {errors}")
    return out
