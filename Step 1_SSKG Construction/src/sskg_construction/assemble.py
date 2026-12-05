"""Deterministic two-pass assembly into a directed Event/Entity graph."""
from __future__ import annotations
import hashlib
from collections import Counter
from typing import Any
from .evidence import EvidenceError, locate_quote
from .ids import stable_id, edge_id
from .schema_io import validator_for
from .validate import validate_graph


def _schema_errors(payload: dict, schema_dir, filename: str) -> list[dict]:
    validator = validator_for(schema_dir, filename)
    return [{"path": list(e.absolute_path), "message": e.message} for e in validator.iter_errors(payload)]


def assemble_report(report_id: str, narrative: str, pass1: dict, pass2: dict | None,
                    schema_dir, pass1_response_sha256: str | None = None,
                    pass2_response_sha256: str | None = None,
                    pass1_response_attempt: int | None = None,
                    pass2_response_attempt: int | None = None) -> dict:
    """Assemble accepted records; rejected source records are retained verbatim."""
    digest = hashlib.sha256(narrative.encode("utf-8")).hexdigest()
    graph = {"report_id": str(report_id), "narrative_sha256": digest,
             "schema_version": "sskg_event_graph_v0.1", "status": "partial",
             "nodes": [], "edges": [], "unresolved": []}
    if pass1.get("report_id") != str(report_id) or pass1.get("narrative_sha256") != digest:
        graph["status"] = "failed"
        graph["unresolved"].append({"stage": "pass1", "record_type": "response", "reason": "report_or_narrative_hash_mismatch", "raw_record": pass1})
        return graph
    errors = _schema_errors(pass1, schema_dir, "pass1_output.schema.json")
    if errors:
        graph["status"] = "failed"
        graph["unresolved"].append({"stage": "pass1", "record_type": "response", "reason": "schema_validation_failed", "raw_record": {"errors": errors, "payload": pass1}})
        return graph
    if pass2 is not None:
        errors2 = _schema_errors(pass2, schema_dir, "pass2_output.schema.json")
        if pass2.get("report_id") != str(report_id) or pass2.get("narrative_sha256") != digest or errors2:
            graph["unresolved"].append({"stage": "pass2", "record_type": "response", "reason": "report_hash_or_schema_validation_failed", "raw_record": {"errors": errors2, "payload": pass2}})
            pass2 = None
    else:
        graph["unresolved"].append({"stage": "pass2", "record_type": "stage", "reason": "pass2_missing_or_failed", "raw_record": {"pass1_preserved": True}, "related_ids": []})
    entity_records = pass1["entities"]
    event_records = pass1["events"]
    all_records = [("Entity", x) for x in entity_records] + [("Event", x) for x in event_records]
    ids = [rec["local_id"] for _, rec in all_records]
    duplicates = {k for k, v in Counter(ids).items() if v > 1}
    accepted_entity_refs: dict[str, str] = {}
    accepted_event_refs: dict[str, str] = {}
    accepted_local: dict[str, str] = {}

    for kind, rec in all_records:
        local = rec["local_id"]
        if local in duplicates:
            graph["unresolved"].append({"stage": "pass1", "record_type": kind, "reason": "duplicate_local_id_ambiguous", "raw_record": rec, "related_ids": [local]})
            continue
        try:
            source_spans = [rec["evidence"]] if kind == "Entity" else rec["evidence"]
            spans = [locate_quote(narrative, s["quote"]) for s in source_spans]
        except EvidenceError as exc:
            graph["unresolved"].append({"stage": "pass1", "record_type": kind, "reason": exc.reason, "raw_record": rec, "related_ids": [local]})
            continue
        nid = stable_id(str(report_id), digest, kind, local)
        if kind == "Entity":
            node = {"node_id": nid, "node_class": "Entity", "local_id": local,
                    "label": rec["name"], "description": rec["description"],
                    "entity_type_raw": rec["entity_type"], "canonical_type_id": None,
                    "claimed_identity": rec.get("claimed_identity"), "evidence": spans,
                    "provenance": {"stage": "pass1", "source_local_id": local, "response_sha256": pass1_response_sha256,"response_attempt":pass1_response_attempt}}
            accepted_entity_refs[local] = nid
        else:
            assertion = dict(rec["assertion"])
            source_local = assertion.get("source_entity_ref")
            if source_local:
                assertion["source_entity_local_id"] = source_local
                assertion["source_entity_id"] = accepted_entity_refs.get(source_local)
                if source_local not in accepted_entity_refs:
                    graph["unresolved"].append({"stage": "pass1", "record_type": "event_source", "reason": "unresolved_assertion_source_reference", "raw_record": rec, "related_ids": [local, source_local]})
            else:
                assertion["source_entity_local_id"] = None; assertion["source_entity_id"] = None
            assertion.pop("source_entity_ref", None)
            speaker_local=rec.get("speaker_ref")
            speaker_id=accepted_entity_refs.get(speaker_local) if speaker_local else None
            if speaker_local and not speaker_id:
                graph["unresolved"].append({"stage":"pass1","record_type":"event_speaker","reason":"unresolved_speaker_reference","raw_record":rec,"related_ids":[local,speaker_local]})
            node = {"node_id": nid, "node_class": "Event", "local_id": local,
                    "label": rec["label"], "description": rec["description"],
                    "event_type_raw": rec["event_type"], "canonical_type_id": None,
                    "event_kind": rec["event_kind"], "realization_status": rec["realization_status"],
                    "modality": rec["modality"], "assertion": assertion, "polarity": rec["polarity"],
                    "speech_act": rec.get("speech_act"), "speaker_local_id":speaker_local,"speaker_id":speaker_id,"temporal_mentions": [],
                    "duration_text": rec.get("duration_text"), "frequency_text": rec.get("frequency_text"),
                    "evidence": spans,
                    "provenance": {"stage": "pass1", "source_local_id": local, "response_sha256": pass1_response_sha256,"response_attempt":pass1_response_attempt}}
            for mention in rec.get("temporal_mentions", []):
                try: node["temporal_mentions"].append(locate_quote(narrative, mention["quote"]))
                except EvidenceError as exc:
                    graph["unresolved"].append({"stage": "pass1", "record_type": "temporal_mention", "reason": exc.reason, "raw_record": mention, "related_ids": [local]})
            accepted_event_refs[local] = nid
        graph["nodes"].append(node)
        accepted_local[local] = nid

    # Argument edges are sourced from Pass 1 and never infer missing entities.
    for rec in event_records:
        src = accepted_event_refs.get(rec["local_id"])
        if not src: continue
        for idx, arg in enumerate(rec.get("arguments", []), 1):
            dst = accepted_entity_refs.get(arg.get("entity_ref"))
            if not dst:
                graph["unresolved"].append({"stage": "pass1", "record_type": "argument", "reason": "unresolved_entity_reference", "raw_record": arg, "related_ids": [rec["local_id"], str(arg.get("entity_ref"))]})
                continue
            try: ev = [locate_quote(narrative, arg["evidence"]["quote"])]
            except (EvidenceError, KeyError, TypeError) as exc:
                reason = exc.reason if isinstance(exc, EvidenceError) else "missing_argument_evidence"
                graph["unresolved"].append({"stage": "pass1", "record_type": "argument", "reason": reason, "raw_record": arg, "related_ids": [rec["local_id"], arg["entity_ref"]]})
                continue
            raw_role = arg["role"].strip()
            graph["edges"].append({"edge_id": edge_id(str(report_id), digest, "pass1-role", f"{rec['local_id']}:{idx}:{raw_role}"),
                "source_id": src, "target_id": dst, "relation_family": "semantic_role",
                "predicate_raw": raw_role, "canonical_predicate_id": None, "temporal_kind": None,
                "description": f"Role '{raw_role}' linking this event to its entity argument.", "certainty": "explicit",
                "evidence": ev, "provenance": {"stage": "pass1", "source_local_id": f"{rec['local_id']}:{idx}", "response_sha256": pass1_response_sha256,"response_attempt":pass1_response_attempt}})
        # A performed communication event is distinct from its proposition frame.
        for ref_field, predicate in (("speaker_ref", "speaker"),):
            ref = rec.get(ref_field)
            if ref:
                target = accepted_entity_refs.get(ref)
                if not target:
                    graph["unresolved"].append({"stage": "pass1", "record_type": "event_reference", "reason": "unresolved_entity_reference", "raw_record": {"field": ref_field, "value": ref}, "related_ids": [rec["local_id"], ref]})
                elif rec.get("evidence"):
                    try: ev = [locate_quote(narrative, rec["evidence"][0]["quote"])]
                    except EvidenceError: ev = []
                    if ev:
                        graph["edges"].append({"edge_id": edge_id(str(report_id), digest, "pass1-role", f"{rec['local_id']}:{ref_field}"),
                            "source_id": src, "target_id": target, "relation_family": "semantic_role", "predicate_raw": predicate,
                            "canonical_predicate_id": None, "temporal_kind": None, "description": f"Entity identified as {predicate.replace('_',' ')} for this event.",
                            "certainty": "explicit", "evidence": ev,
                            "provenance": {"stage": "pass1", "source_local_id": f"{rec['local_id']}:{ref_field}", "response_sha256": pass1_response_sha256,"response_attempt":pass1_response_attempt}})

    if pass2 is not None:
        if pass2.get("report_id") == str(report_id) and pass2.get("narrative_sha256") == digest:
            for issue in pass2.get("event_inventory_issues", []):
                graph["unresolved"].append({"stage": "pass2", "record_type": "event_inventory_issue", "reason": "pass2_cannot_rewrite_event_inventory", "raw_record": issue})
            seen: set[tuple] = set()
            relation_records=pass2.get("relations", [])
            relation_id_counts=Counter(x.get("local_id") for x in relation_records)
            duplicate_relation_ids={key for key,count in relation_id_counts.items() if key is not None and count>1}
            for rec in relation_records:
                if rec.get("local_id") in duplicate_relation_ids:
                    graph["unresolved"].append({"stage":"pass2","record_type":"relation","reason":"duplicate_relation_local_id_ambiguous","raw_record":rec,"related_ids":[rec.get("local_id","")]})
            for rec in relation_records:
                if rec.get("local_id") in duplicate_relation_ids: continue
                if rec.get("certainty") == "ambiguous":
                    graph["unresolved"].append({"stage": "pass2", "record_type": "relation", "reason": "ambiguous_relation_abstained", "raw_record": rec, "related_ids": [rec.get("source_ref", ""), rec.get("target_ref", "")]})
                    continue
                src = accepted_local.get(rec.get("source_ref")); dst = accepted_local.get(rec.get("target_ref"))
                if not src or not dst:
                    graph["unresolved"].append({"stage": "pass2", "record_type": "relation", "reason": "unknown_or_rejected_endpoint", "raw_record": rec, "related_ids": [rec.get("source_ref", ""), rec.get("target_ref", "")]})
                    continue
                try: evidence = [locate_quote(narrative, span["quote"]) for span in rec["evidence"]]
                except (EvidenceError, KeyError, TypeError) as exc:
                    reason = exc.reason if isinstance(exc, EvidenceError) else "missing_relation_evidence"
                    graph["unresolved"].append({"stage": "pass2", "record_type": "relation", "reason": reason, "raw_record": rec})
                    continue
                key = (src, dst, rec["relation_family"], rec["predicate_raw"], tuple(x["quote"] for x in evidence))
                if key in seen:
                    graph["unresolved"].append({"stage": "pass2", "record_type": "relation", "reason": "exact_duplicate_relation", "raw_record": rec})
                    continue
                src_node = next(n for n in graph["nodes"] if n["node_id"] == src)
                dst_node = next(n for n in graph["nodes"] if n["node_id"] == dst)
                expected = {"temporal": ("Event", "Event"), "interaction": ("Event", "Event"), "dependency": ("Event", "Event"), "causal": ("Event", "Event"), "semantic_role": ("Event", "Entity"), "entity_relation": ("Entity", "Entity")}.get(rec["relation_family"])
                if expected and (src_node["node_class"], dst_node["node_class"]) != expected:
                    graph["unresolved"].append({"stage": "pass2", "record_type": "relation", "reason": "relation_family_endpoint_classes", "raw_record": rec, "related_ids": [rec.get("source_ref", ""), rec.get("target_ref", "")]})
                    continue
                predicate = rec["predicate_raw"].upper()
                if predicate == "REQUESTS_CONTENT" and not (src_node.get("event_kind") == "communication" and str(src_node.get("speech_act") or "").lower() == "request" and src_node.get("realization_status") == "performed" and dst_node.get("event_kind") == "proposition" and dst_node.get("modality") == "requested" and dst_node.get("realization_status") in {"unknown", "not_performed"}):
                    graph["unresolved"].append({"stage": "pass2", "record_type": "relation", "reason": "requests_content_contract", "raw_record": rec})
                    continue
                if predicate == "PROMISES_CONTENT" and not (src_node.get("event_kind") == "communication" and str(src_node.get("speech_act") or "").lower() == "promise" and src_node.get("realization_status") == "performed" and dst_node.get("event_kind") == "proposition" and dst_node.get("modality") == "promised" and dst_node.get("realization_status") in {"unknown", "not_performed"}):
                    graph["unresolved"].append({"stage": "pass2", "record_type": "relation", "reason": "promises_content_contract", "raw_record": rec})
                    continue
                seen.add(key)
                candidate_edge = {"edge_id": edge_id(str(report_id), digest, "pass2-relation", rec["local_id"]),
                    "source_id": src, "target_id": dst, "relation_family": rec["relation_family"],
                    "predicate_raw": rec["predicate_raw"], "canonical_predicate_id": None,
                    "temporal_kind": rec.get("temporal_kind"), "description": rec["description"],
                    "certainty": rec["certainty"], "evidence": evidence,
                    "provenance": {"stage": "pass2", "source_local_id": rec["local_id"], "response_sha256": pass2_response_sha256,"response_attempt":pass2_response_attempt}}
                if rec["relation_family"] == "temporal":
                    check_graph = {**graph, "edges": graph["edges"] + [candidate_edge]}
                    if any(e["code"] == "strict_precedence_cycle" for e in validate_graph(check_graph, narrative)):
                        graph["unresolved"].append({"stage": "pass2", "record_type": "relation", "reason": "strict_precedence_cycle_rejected", "raw_record": rec})
                        continue
                graph["edges"].append(candidate_edge)
    if graph["nodes"] and not any(n.get("node_class")=="Event" for n in graph["nodes"]):
        graph["unresolved"].append({"stage":"pass1","record_type":"report","reason":"entity_only_graph_no_event_frames","raw_record":{"entity_count":len(graph["nodes"])},"related_ids":[]})
    for item in graph["unresolved"]:
        item.setdefault("related_ids", [])
        if "raw_record" not in item: item["raw_record"] = None
    errors = validate_graph(graph, narrative, schema_dir)
    if errors:
        graph["unresolved"].append({"stage": "assembly", "record_type": "graph", "reason": "post_assembly_validation_failed", "raw_record": errors})
        graph["status"] = "partial"
    elif not graph["nodes"] and graph["unresolved"]:
        graph["status"] = "failed"
    elif not graph["nodes"]:
        graph["status"] = "empty"
    elif graph["unresolved"]:
        graph["status"] = "partial"
    else:
        graph["status"] = "complete"
    return graph
