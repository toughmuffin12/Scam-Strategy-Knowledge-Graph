from __future__ import annotations
import json
from pathlib import Path
from jsonschema import Draft202012Validator

ROOT = Path(__file__).resolve().parents[2]
SCHEMA = json.loads((ROOT / "schemas" / "sskg_graph_v1.schema.json").read_text(encoding="utf-8"))
VALIDATOR = Draft202012Validator(SCHEMA)

def validate_graph(graph: dict, narrative: str) -> list[dict]:
    errors = [{"kind":"schema", "path":list(e.absolute_path), "message":e.message}
              for e in VALIDATOR.iter_errors(graph)]
    nodes = graph.get("nodes", [])
    ids = [n.get("node_id") for n in nodes]
    if len(ids) != len(set(ids)):
        errors.append({"kind":"duplicate_node_id", "ids":ids})
    by_id = {n.get("node_id"):n for n in nodes}
    for i, node in enumerate(nodes):
        if node.get("entity_type") in {"Event","Action"}:
            if node.get("status") not in {"performed","requested","promised","negated","unknown","expected"}:
                errors.append({"kind":"event_or_action_missing_valid_status","node_id":node.get("node_id")})
            if node.get("speech_act_kind") not in {"request","promise","statement","refusal","threat","offer","none","unknown"}:
                errors.append({"kind":"event_or_action_missing_valid_speech_act","node_id":node.get("node_id")})
            if node.get("assertion_mode") not in {"asserted","reported","alleged","believed","unknown"}:
                errors.append({"kind":"event_or_action_missing_valid_assertion_mode","node_id":node.get("node_id")})
            if node.get("status") in {"requested","promised"} and not (node.get("entity_type")=="Action" and node.get("speech_act_kind")=="none"):
                errors.append({"kind":"requested_or_promised_action_contract","node_id":node.get("node_id")})
            if node.get("speech_act_kind") in {"request","promise","refusal","threat","offer"} and not (node.get("entity_type")=="Event" and node.get("status")=="performed"):
                errors.append({"kind":"performed_speech_act_contract","node_id":node.get("node_id")})
        ev = node.get("evidence", {})
        quote, start, end = ev.get("quote"), ev.get("start_char"), ev.get("end_char")
        if not isinstance(quote,str) or not quote:
            errors.append({"kind":"missing_evidence_quote","node_index":i}); continue
        if not isinstance(start,int) or not isinstance(end,int) or start < 0 or end <= start or narrative[start:end] != quote:
            errors.append({"kind":"invalid_evidence_span","node_id":node.get("node_id"),"quote":quote,"start_char":start,"end_char":end})
    edge_ids=[]
    for i, edge in enumerate(graph.get("edges", [])):
        edge_ids.append(edge.get("edge_id"))
        src, dst = by_id.get(edge.get("source_id")), by_id.get(edge.get("target_id"))
        if src is None or dst is None:
            errors.append({"kind":"invalid_endpoint","edge_id":edge.get("edge_id"),"source_id":edge.get("source_id"),"target_id":edge.get("target_id")}); continue
        ev=edge.get("evidence",{});q,s,e=ev.get("quote"),ev.get("start_char"),ev.get("end_char")
        if not isinstance(q,str) or not q or not isinstance(s,int) or not isinstance(e,int) or s<0 or e<=s or narrative[s:e]!=q:
            errors.append({"kind":"invalid_edge_evidence_span","edge_id":edge.get("edge_id"),"quote":q,"start_char":s,"end_char":e})
        rel=edge.get("relation_type")
        if rel=="REQUESTS_ACTION" and not (src.get("entity_type")=="Event" and src.get("status")=="performed" and src.get("speech_act_kind")=="request" and dst.get("entity_type")=="Action" and dst.get("status")=="requested"):
            errors.append({"kind":"requests_action_endpoint_rule","edge_id":edge.get("edge_id")})
        if rel=="PROMISES_ACTION" and not (src.get("entity_type")=="Event" and src.get("status")=="performed" and src.get("speech_act_kind")=="promise" and dst.get("entity_type")=="Action" and dst.get("status")=="promised"):
            errors.append({"kind":"promises_action_endpoint_rule","edge_id":edge.get("edge_id")})
        if rel=="ASSERTS_CLAIM" and dst.get("entity_type")!="Claim":
            errors.append({"kind":"asserts_claim_endpoint_rule","edge_id":edge.get("edge_id")})
    if len(edge_ids)!=len(set(edge_ids)):
        errors.append({"kind":"duplicate_edge_id","ids":edge_ids})
    return errors

def locate_unique(narrative: str, quote: str) -> tuple[int,int] | None:
    if not isinstance(quote,str) or not quote: return None
    first=narrative.find(quote)
    if first<0 or narrative.find(quote,first+1)>=0: return None
    return first, first+len(quote)
