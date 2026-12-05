"""Isolated EventRAG-to-SSKG v2 registry with separated model-local/stable IDs."""
from __future__ import annotations

import copy
import hashlib
import json
import re
from collections import Counter
from typing import Any

import jsonschema
import networkx as nx

ENTITY_TYPES = {"Actor", "Result", "Tool"}
EVENT_TYPES = {"Event", "Action"}
ALL_TYPES = ENTITY_TYPES | EVENT_TYPES
STATUS = {"performed", "requested", "promised", "negated", "unknown"}
ASSERTION_MODE = {"asserted", "reported", "alleged", "believed", "unknown"}
SPEECH_ACT = {"request", "promise", "statement", "refusal", "threat", "none", "unknown"}
TEMPORAL = "TEMPORAL_PRECEDENCE"
REQUESTS_ACTION = "REQUESTS_ACTION"
PROMISES_ACTION = "PROMISES_ACTION"


class ValidationError(ValueError):
    pass


def _hash(value: Any, size: int = 12) -> str:
    raw = json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()[:size]


def normalize_name(value: str) -> str:
    return re.sub(r"\s+", " ", value.strip()).casefold()


def _record_refs(record: Any) -> list[Any]:
    if not isinstance(record, dict):
        return []
    keys = ("local_id", "existing_event_instance_id", "existing_entity_id", "event_instance_id",
            "source_id", "target_id")
    return [record[k] for k in keys if record.get(k) is not None]


def _surface_tokens(text: str):
    """Tokenize on whitespace and Unicode punctuation only; preserve symbols and word order."""
    import unicodedata
    out=[]; start=None
    for i,ch in enumerate(text):
        separator=ch.isspace() or unicodedata.category(ch).startswith("P")
        if separator:
            if start is not None:
                out.append((text[start:i].casefold(),start,i)); start=None
        elif start is None:
            start=i
    if start is not None:
        out.append((text[start:].casefold(),start,len(text)))
    return out


def locate_evidence(narrative: str, evidence: Any):
    """Exact quote first; optionally localize one complete token sequence with surface-only differences."""
    if not isinstance(evidence, dict) or "quote" not in evidence:
        return None, None, "evidence_missing_quote"
    if set(evidence) - {"quote", "start_char", "end_char"}:
        return None, None, "evidence_unsupported_fields"
    quote = evidence.get("quote")
    if not isinstance(quote, str) or not quote.strip():
        return None, None, "evidence_empty_quote"
    start, end = evidence.get("start_char"), evidence.get("end_char")
    if type(start) is int and type(end) is int and 0 <= start <= end <= len(narrative) and narrative[start:end] == quote:
        return {**copy.deepcopy(evidence), "start_char": start, "end_char": end}, None, None
    hits, cursor = [], 0
    while True:
        pos = narrative.find(quote, cursor)
        if pos < 0: break
        hits.append(pos); cursor = pos + 1
    if len(hits) == 1:
        pos=hits[0]
        return {**copy.deepcopy(evidence), "start_char": pos, "end_char": pos + len(quote)}, "offsets_localized_by_unique_exact_match", None
    if len(hits) > 1:
        return None, None, "evidence_ambiguous_exact_match"

    qtokens=[x[0] for x in _surface_tokens(quote)]
    ntokens=_surface_tokens(narrative)
    if not qtokens:
        return None, None, "evidence_empty_after_surface_tokenization"
    matches=[]
    for i in range(0,len(ntokens)-len(qtokens)+1):
        if [x[0] for x in ntokens[i:i+len(qtokens)]] == qtokens:
            matches.append((ntokens[i][1],ntokens[i+len(qtokens)-1][2]))
    if len(matches)>1:
        return None, None, "evidence_ambiguous_surface_match"
    if not matches:
        return None, None, "evidence_quote_not_found"
    pos,finish=matches[0]
    source_quote=narrative[pos:finish]
    localized={"quote":source_quote,"start_char":pos,"end_char":finish,"model_quote":quote,
               "localization_method":"unique_contiguous_token_match_ignoring_only_whitespace_unicode_punctuation_and_case"}
    return localized, "localized_with_audited_surface_only_match", None


def validate_stage_schema(payload: Any, stage: str, schemas: dict[str, dict[str, Any]]) -> list[dict[str, Any]]:
    schema_key = "gleaning" if stage.casefold() in {"gleaning", "continue_extraction"} else "initial"
    validator = jsonschema.Draft202012Validator(schemas[schema_key])
    rows = []
    for error in sorted(validator.iter_errors(payload), key=lambda e: (list(map(str, e.absolute_path)), e.message)):
        rows.append({"path": "/" + "/".join(str(x) for x in error.absolute_path), "message": error.message})
    return rows


def initial_stage_passed(stage_result: dict[str, Any]) -> bool:
    """Fail closed: no gleaning after any schema, quote, or registry rejection."""
    return (stage_result.get("schema_errors", 0) == 0
            and stage_result.get("quote_errors", 0) == 0
            and stage_result.get("rejection_count", 0) == 0
            and stage_result.get("parsed") is True)


class ReportRegistryV2:
    def __init__(self, report_id: str, narrative: str):
        self.report_id = str(report_id)
        self.narrative = narrative
        self.narrative_sha256 = hashlib.sha256(narrative.encode("utf-8")).hexdigest()
        self.entities: dict[str, dict[str, Any]] = {}
        self.events: dict[str, dict[str, Any]] = {}
        self.relations: list[dict[str, Any]] = []
        self.rejection_audit: list[dict[str, Any]] = []
        self.localization_audit: list[dict[str, Any]] = []
        self.stage_mappings: list[dict[str, Any]] = []
        self._ordinal = 1
        self._entity_index: dict[tuple[Any, ...], str] = {}
        self._event_index: dict[tuple[Any, ...], str] = {}
        self._relation_index: set[tuple[Any, ...]] = set()

    def _stable_id(self, kind: str, fingerprint: Any) -> str:
        ident = f"{self.report_id}:{kind}:{self._ordinal:04d}:{_hash(fingerprint)}"
        self._ordinal += 1
        return ident

    def _reject(self, stage: str, record: Any, kind: str, ordinal: int, reason: str,
                reasons: list[str] | None = None, **extra):
        self.rejection_audit.append({"stage": stage, "record_kind": kind, "record_ordinal": ordinal,
            "original_reference_ids": _record_refs(record), "raw_record": copy.deepcopy(record),
            "reason": reason, "all_reasons": reasons or [reason], **copy.deepcopy(extra)})

    def visible_registry_ids(self) -> set[str]:
        return set(self.entities) | set(self.events)

    def snapshot(self) -> dict[str, Any]:
        return {"report_id": self.report_id, "narrative_sha256": self.narrative_sha256,
                "entities": copy.deepcopy(list(self.entities.values())),
                "events": copy.deepcopy(list(self.events.values())),
                "relations": copy.deepcopy(self.relations)}

    def accept_stage(self, stage: str, raw_response: str | dict[str, Any],
                     visible_registry_ids: set[str] | None = None) -> dict[str, Any]:
        try:
            payload = json.loads(raw_response) if isinstance(raw_response, str) else copy.deepcopy(raw_response)
        except json.JSONDecodeError as exc:
            raise ValidationError(f"invalid_json:{exc.msg}") from exc
        if not isinstance(payload, dict):
            raise ValidationError("stage_response_must_be_object")
        visible = set(visible_registry_ids or set())
        stage_lower = stage.casefold()
        is_glean = stage_lower in {"gleaning", "continue_extraction"}
        rows_before = len(self.rejection_audit)
        top_errors = []
        if set(payload) != {"entities", "events", "relations"}:
            top_errors.append("unsupported_or_missing_top_level_fields")
        for field in ("entities", "events", "relations"):
            if not isinstance(payload.get(field), list):
                top_errors.append(f"invalid_or_missing_array:{field}")
        if top_errors:
            self._reject(stage, payload, "stage", 0, top_errors[0], reasons=top_errors)
            mapping = {"stage": stage, "local_to_stable_id": {}, "accepted_graph_node_ids": [],
                       "accepted_graph_edge_ids": [], "rejections_added": len(self.rejection_audit) - rows_before}
            self.stage_mappings.append(mapping)
            return mapping

        entity_rows, event_rows, relation_rows = payload["entities"], payload["events"], payload["relations"]
        all_nodes = [("entity", i, r) for i, r in enumerate(entity_rows, 1)] + [("event", i, r) for i, r in enumerate(event_rows, 1)]
        local_occurrences: Counter[str] = Counter()
        for _kind, _ordinal, row in all_nodes:
            if isinstance(row, dict) and isinstance(row.get("local_id"), str):
                local_occurrences[row["local_id"]] += 1
        ambiguous_local_ids = {k for k, v in local_occurrences.items() if v > 1}
        local_to_stable: dict[str, str] = {}
        accepted_nodes: list[str] = []
        blocked_local_ids: set[str] = set(ambiguous_local_ids)
        existing_ids = self.visible_registry_ids()

        # Nodes enter the registry before any relation endpoint is resolved.
        for kind, ordinal, raw in all_nodes:
            reasons = []
            if not isinstance(raw, dict):
                self._reject(stage, raw, kind, ordinal, "record_not_object")
                continue
            local_id = raw.get("local_id")
            if not isinstance(local_id, str) or not local_id.strip():
                reasons.append("missing_or_invalid_local_id")
            if isinstance(local_id, str) and local_id in ambiguous_local_ids:
                reasons.append("duplicate_local_id")
            if isinstance(local_id, str) and local_id in existing_ids:
                reasons.append("ambiguous_local_id_collides_with_registry_id")
            if "event_instance_id" in raw:
                claimed = raw.get("event_instance_id")
                reasons.append("model_supplied_registry_owned_event_instance_id")
                if claimed not in visible:
                    reasons.append("claimed_event_instance_id_not_in_prompt_context")
            allowed = ({"local_id", "label", "entity_type", "description", "evidence"}
                       | ({"existing_entity_id"} if is_glean else set())) if kind == "entity" else (
                       {"local_id", "label", "entity_type", "description", "actor_or_speaker", "assertion_source",
                        "assertion_mode", "status", "speech_act_kind", "evidence"}
                       | ({"existing_event_instance_id"} if is_glean else set()))
            extra_fields = set(raw) - allowed
            if extra_fields:
                reasons.append("unsupported_fields:" + ",".join(sorted(extra_fields)))
            typ, label = raw.get("entity_type"), raw.get("label")
            permitted_types = ENTITY_TYPES if kind == "entity" else EVENT_TYPES
            if typ not in permitted_types or not isinstance(label, str) or not label.strip() or not isinstance(raw.get("description"), str):
                reasons.append("invalid_type_or_label_or_description")
            if kind == "event":
                if raw.get("status") not in STATUS:
                    reasons.append("invalid_status")
                if raw.get("assertion_mode") not in ASSERTION_MODE:
                    reasons.append("invalid_assertion_mode")
                if raw.get("speech_act_kind") not in SPEECH_ACT:
                    reasons.append("invalid_speech_act_kind")
                for field in ("actor_or_speaker", "assertion_source"):
                    if field in raw and raw[field] is not None and not isinstance(raw[field], str):
                        reasons.append(f"invalid_{field}_type")
            evidence, note, evidence_error = locate_evidence(self.narrative, raw.get("evidence"))
            if evidence_error:
                reasons.append(evidence_error)
            if note:
                self.localization_audit.append({"stage": stage, "record_kind": kind, "record_ordinal": ordinal,
                    "local_id": local_id, "quote": raw.get("evidence", {}).get("quote"), "note": note,
                    "evidence": copy.deepcopy(evidence)})
            existing_ref_field = "existing_entity_id" if kind == "entity" else "existing_event_instance_id"
            existing_ref = raw.get(existing_ref_field)
            if existing_ref is not None:
                if not is_glean:
                    reasons.append("existing_registry_id_not_allowed_initial")
                elif existing_ref not in visible:
                    reasons.append(f"{existing_ref_field}_not_in_prompt_context")
                elif (existing_ref not in self.entities if kind == "entity" else existing_ref not in self.events):
                    reasons.append(f"unknown_{existing_ref_field}")
                else:
                    existing_node = (self.entities if kind == "entity" else self.events)[existing_ref]
                    same = (existing_node.get("entity_type") == typ
                            and normalize_name(existing_node.get("label", "")) == normalize_name(label or ""))
                    if kind == "event":
                        old_ev = existing_node.get("evidence", {})
                        overlap = max(old_ev.get("start_char", -1), (evidence or {}).get("start_char", -1)) < min(old_ev.get("end_char", -1), (evidence or {}).get("end_char", -1))
                        same = same and overlap and all(existing_node.get(f) == raw.get(f) for f in
                            ("status", "assertion_mode", "assertion_source", "actor_or_speaker", "speech_act_kind"))
                    if not same:
                        reasons.append("existing_registry_reference_conflicts_with_record")
            if reasons:
                if isinstance(local_id, str):
                    blocked_local_ids.add(local_id)
                self._reject(stage, raw, kind, ordinal, reasons[0], reasons=reasons)
                continue

            if kind == "entity":
                index_key = (typ, normalize_name(label), evidence["start_char"], evidence["end_char"], evidence["quote"])
                target = existing_ref
                if target is None:
                    target = self._entity_index.get(index_key)
                if target is None:
                    target = self._stable_id("entity", [kind, index_key])
                    node = {**copy.deepcopy(raw), "local_id": local_id, "entity_id": target,
                            "evidence": evidence, "source_stage": stage, "source_stages": [stage],
                            "review_status": "unreviewed"}
                    self.entities[target] = node
                    self._entity_index[index_key] = target
                    status = "new"
                else:
                    node = self.entities[target]
                    node.setdefault("source_stages", [])
                    if stage not in node["source_stages"]:
                        node["source_stages"].append(stage)
                    status = "referenced_existing" if existing_ref else "duplicate_extraction_reused"
            else:
                index_key = (typ, normalize_name(label), evidence["start_char"], evidence["end_char"], evidence["quote"])
                target = existing_ref
                if target is None:
                    target = self._event_index.get(index_key)
                if target is None:
                    overlaps = [n for n, node in self.events.items()
                        if node.get("entity_type") == typ and normalize_name(node.get("label", "")) == normalize_name(label)
                        and max(node.get("evidence", {}).get("start_char", -1), evidence["start_char"])
                            < min(node.get("evidence", {}).get("end_char", -1), evidence["end_char"])]
                    if overlaps:
                        blocked_local_ids.add(local_id)
                        self._reject(stage, raw, kind, ordinal, "overlapping_evidence_possible_duplicate_requires_existing_id")
                        continue
                    target = self._stable_id("event", [kind, index_key, stage, ordinal, raw.get("status"), raw.get("speech_act_kind")])
                    node = {**copy.deepcopy(raw), "local_id": local_id, "event_instance_id": target,
                            "evidence": evidence, "source_stage": stage, "source_stages": [stage],
                            "review_status": "unreviewed", "actor_id": None, "actor_resolution": "unresolved"}
                    self.events[target] = node
                    self._event_index[index_key] = target
                    status = "new"
                else:
                    node = self.events[target]
                    node.setdefault("source_stages", [])
                    if stage not in node["source_stages"]:
                        node["source_stages"].append(stage)
                    status = "referenced_existing" if existing_ref else "duplicate_extraction_reused"
            local_to_stable[local_id] = target
            accepted_nodes.append(target)
            node.setdefault("local_id_aliases", [])
            if local_id not in node["local_id_aliases"]:
                node["local_id_aliases"].append(local_id)
            self._resolve_actor(node)
            self.stage_mappings.append({"_partial": True}) if False else None

        # Expose an accepted-node map first; relations can then resolve local IDs.
        relation_map = []
        accepted_edges = []
        for ordinal, raw in enumerate(relation_rows, 1):
            reasons = []
            if not isinstance(raw, dict):
                self._reject(stage, raw, "relation", ordinal, "record_not_object")
                continue
            allowed = {"source_id", "target_id", "relation_type", "description", "evidence", "temporal_kind"}
            extra = set(raw) - allowed
            if extra:
                reasons.append("unsupported_fields:" + ",".join(sorted(extra)))
            if not {"source_id", "target_id", "relation_type", "description", "evidence"}.issubset(raw):
                reasons.append("missing_required_relation_fields")
            def resolve(ref):
                if not isinstance(ref, str) or not ref:
                    return None, "invalid_relation_reference_type"
                if ref in ambiguous_local_ids or ref in blocked_local_ids and ref not in local_to_stable:
                    return None, "ambiguous_local_reference"
                if ref in local_to_stable:
                    return local_to_stable[ref], None
                if ref in visible:
                    if ref in self.entities or ref in self.events:
                        return ref, None
                    return None, "unknown_reference"
                if ref in self.entities or ref in self.events:
                    return None, "existing_reference_not_in_prompt_context"
                return None, "unknown_reference"
            source, sr = resolve(raw.get("source_id"))
            target, tr = resolve(raw.get("target_id"))
            if sr: reasons.append("source_" + sr)
            if tr: reasons.append("target_" + tr)
            evidence, note, evidence_error = locate_evidence(self.narrative, raw.get("evidence"))
            if evidence_error: reasons.append(evidence_error)
            if note:
                self.localization_audit.append({"stage": stage, "record_kind": "relation", "record_ordinal": ordinal,
                    "quote": raw.get("evidence", {}).get("quote"), "note": note, "evidence": copy.deepcopy(evidence)})
            if not isinstance(raw.get("relation_type"), str) or not raw.get("relation_type", "").strip() or not isinstance(raw.get("description"), str):
                reasons.append("missing_relation_type_or_description")
            if not reasons:
                src_event, tgt_event = self.events.get(source), self.events.get(target)
                rtype = raw["relation_type"]
                if rtype == TEMPORAL and (not src_event or not tgt_event or raw.get("temporal_kind") not in {"precedence", "adjacency"}):
                    reasons.append("temporal_relation_requires_event_endpoints_and_kind")
                if rtype == REQUESTS_ACTION and not (src_event and tgt_event and src_event.get("status") == "performed"
                    and src_event.get("speech_act_kind") == "request" and tgt_event.get("status") == "requested"
                    and tgt_event.get("entity_type") == "Action"):
                    reasons.append("requests_action_requires_performed_request_to_requested_action")
                if rtype == PROMISES_ACTION and not (src_event and tgt_event and src_event.get("status") == "performed"
                    and src_event.get("speech_act_kind") == "promise" and tgt_event.get("status") == "promised"
                    and tgt_event.get("entity_type") == "Action"):
                    reasons.append("promises_action_requires_performed_promise_to_promised_action")
            if reasons:
                self._reject(stage, raw, "relation", ordinal, reasons[0], reasons=reasons,
                             resolved_source_id=source, resolved_target_id=target)
                relation_map.append({"ordinal": ordinal, "source_local_or_existing": raw.get("source_id"),
                    "target_local_or_existing": raw.get("target_id"), "resolved_source_id": source,
                    "resolved_target_id": target, "status": "rejected", "reasons": reasons})
                continue
            key = (source, target, raw["relation_type"], evidence["start_char"], evidence["end_char"], evidence["quote"])
            if key in self._relation_index:
                relation_map.append({"ordinal": ordinal, "resolved_source_id": source,
                    "resolved_target_id": target, "status": "duplicate_extraction_reused"})
                continue
            self._relation_index.add(key)
            edge_id = self._stable_id("relation", [stage, ordinal, key])
            edge = {**copy.deepcopy(raw), "source_id": source, "target_id": target,
                    "edge_id": edge_id, "evidence": evidence, "source_stage": stage,
                    "review_status": "unreviewed"}
            self.relations.append(edge)
            accepted_edges.append(edge_id)
            relation_map.append({"ordinal": ordinal, "resolved_source_id": source,
                "resolved_target_id": target, "edge_id": edge_id, "status": "accepted"})

        # Cross-stage mapping is explicit and auditable.
        mapping = {"stage": stage, "visible_registry_ids": sorted(visible),
            "local_to_stable_id": dict(sorted(local_to_stable.items())),
            "relation_resolution": relation_map, "accepted_graph_node_ids": accepted_nodes,
            "accepted_graph_edge_ids": accepted_edges,
            "rejections_added": len(self.rejection_audit) - rows_before}
        self.stage_mappings.append(mapping)
        return mapping

    def _resolve_actor(self, node):
        if node.get("entity_type") not in EVENT_TYPES:
            return
        actor = node.get("actor_or_speaker")
        if not isinstance(actor, str) or not actor.strip() or actor.casefold() == "unknown":
            node["actor_id"] = None; node["actor_resolution"] = "unresolved"; return
        matches = [i for i, a in self.entities.items() if a.get("entity_type") == "Actor"
                   and normalize_name(a.get("label", "")) == normalize_name(actor)]
        if len(matches) == 1:
            node["actor_id"] = matches[0]; node["actor_resolution"] = "exact_unique"
        elif len(matches) > 1:
            node["actor_id"] = None; node["actor_resolution"] = "ambiguous"; node["actor_candidate_ids"] = sorted(matches)
        else:
            node["actor_id"] = None; node["actor_resolution"] = "unresolved"

    def build_graph(self):
        graph = nx.MultiDiGraph(report_id=self.report_id, narrative_sha256=self.narrative_sha256)
        for node_id, attrs in {**self.entities, **self.events}.items():
            graph.add_node(node_id, **copy.deepcopy(attrs))
        rejected = []
        for rel in self.relations:
            if rel["source_id"] not in graph or rel["target_id"] not in graph:
                rejected.append({**copy.deepcopy(rel), "reason": "invalid_endpoint_at_graph_build"})
            else:
                graph.add_edge(rel["source_id"], rel["target_id"], key=rel["edge_id"], **copy.deepcopy(rel))
        return graph, rejected


def export_graph(graph: nx.MultiDiGraph):
    return {"graph": dict(graph.graph),
            "nodes": [{"node_id": n, **copy.deepcopy(a)} for n, a in sorted(graph.nodes(data=True))],
            "edges": [{"source_id": s, "target_id": t, "edge_key": k, **copy.deepcopy(a)}
                      for s, t, k, a in sorted(graph.edges(keys=True, data=True), key=lambda r: (r[0], r[1], r[2]))]}
