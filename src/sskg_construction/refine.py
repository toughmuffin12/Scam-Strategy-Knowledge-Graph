"""Evidence-grounded Stage 4 transactions with deterministic IDs and atomic validation."""
from __future__ import annotations
import copy, hashlib
from .evidence import locate_quote
from .ids import stable_id, edge_id
from .schema_io import validator_for
from .validate import validate_graph


def _localize_evidence(value, narrative):
    if isinstance(value, dict):
        if "quote" in value: return locate_quote(narrative, value["quote"])
        return {k:_localize_evidence(v,narrative) for k,v in value.items()}
    if isinstance(value,list): return [_localize_evidence(v,narrative) for v in value]
    return value


def _find_id(graph: dict, value: str):
    return next((x for x in graph["nodes"] if x.get("node_id")==value),None) or next((x for x in graph["edges"] if x.get("edge_id")==value),None)


def apply_refinement(graph: dict, response: dict, narrative: str, schema_dir,
                     response_sha256: str | None = None, response_attempt: int | None = None) -> tuple[dict,list[dict]]:
    """Apply all operations to a copy; any invalid item rejects the entire transaction."""
    errs=list(validator_for(schema_dir,"refinement_response.schema.json").iter_errors(response))
    if errs: raise ValueError("refinement_response_schema_invalid:"+"; ".join(e.message for e in errs))
    out=copy.deepcopy(graph); log=[]; dirty=[]; seen_targets=set(); canonical_dirty=[]
    if validate_graph(out,narrative,schema_dir): raise ValueError("input_graph_invalid")
    for item in response["operations"]:
        target=item.get("target_id")
        if item["operation"]!="ADD":
            if not target: raise ValueError("target_id_required")
            if target in seen_targets: raise ValueError("conflicting_duplicate_operations_for_target")
            seen_targets.add(target)
    def sort_key(pair):
        idx,item=pair; op=item['operation']; target=item.get('target_id')
        obj=_find_id(out,target) if target else None
        if op=='DELETE': return 0 if obj and 'edge_id' in obj else 1
        if op=='ADD': return 2 if item.get('record',{}).get('node_class') else 3
        return 4
    for index,item in sorted(enumerate(response["operations"]),key=sort_key):
        op,target,record=item["operation"],item.get("target_id"),item.get("record")
        raw_evidence=item.get("evidence",[])
        if op in {"ADD","MODIFY","DELETE"}:
            if not raw_evidence: raise ValueError("operation_evidence_required")
            localized_op_evidence=[_localize_evidence(x,narrative) for x in raw_evidence]
        else: localized_op_evidence=[]
        if op=="NO_OP":
            if not target or _find_id(out,target) is None: raise ValueError("noop_target_missing")
            log.append({"operation":op,"target_id":target,"reason":item["reason"],"evidence":localized_op_evidence,"application":"applied"}); continue
        if op=="DELETE":
            obj=_find_id(out,target)
            if obj is None: raise ValueError("delete_target_missing")
            if "edge_id" in obj: out["edges"].remove(obj)
            else:
                if any(e["source_id"]==target or e["target_id"]==target for e in out["edges"]): raise ValueError("node_delete_requires_explicit_incident_edge_deletes")
                out["nodes"].remove(obj)
            log.append({"operation":op,"target_id":target,"reason":item["reason"],"evidence":localized_op_evidence,"application":"applied"}); continue
        if op not in {"ADD","MODIFY"} or not isinstance(record,dict): raise ValueError("record_required_for_add_or_modify")
        new=copy.deepcopy(record)
        # IDs are program-owned. A model-provided value is ignored and recorded.
        if "node_class" in new:
            if "local_id" not in new: raise ValueError("added_or_modified_node_requires_local_id")
            expected=stable_id(str(graph["report_id"]),graph["narrative_sha256"],new["node_class"],new["local_id"])
            id_field="node_id"
        else:
            expected=edge_id(str(graph["report_id"]),graph["narrative_sha256"],"refinement",str(index))
            id_field="edge_id"
        if op=="MODIFY":
            old=_find_id(out,target)
            if old is None: raise ValueError("modify_target_missing")
            if ("node_class" in old)!=("node_class" in new) or ("node_class" in old and old.get("node_class")!=new.get("node_class")):
                raise ValueError("modify_cannot_change_record_class")
            id_field="node_id" if "node_id" in old else "edge_id"
            if id_field=="node_id": expected=old[id_field]
            else: expected=old[id_field]
            merged={**old,**new}
            if id_field=="node_id":
                semantic_changed=any(old.get(k)!=merged.get(k) for k in ("event_type_raw","entity_type_raw","event_kind","realization_status","modality","polarity"))
                merged["canonical_type_id"]=None if semantic_changed else old.get("canonical_type_id")
            else:
                semantic_changed=any(old.get(k)!=merged.get(k) for k in ("predicate_raw","relation_family"))
                merged["canonical_predicate_id"]=None if semantic_changed else old.get("canonical_predicate_id")
            new=merged
        else:
            if _find_id(out,expected): raise ValueError("deterministic_added_id_collision")
        model_id=new.get(id_field)
        new[id_field]=expected
        new["provenance"]={"stage":"refinement","source_local_id":str(index),"response_sha256":response_sha256,"response_attempt":response_attempt}
        if "node_id" in new: new["canonical_type_id"]=None
        else: new["canonical_predicate_id"]=None
        new["evidence"]=[_localize_evidence(x,narrative) for x in new.get("evidence",[])]
        if "node_id" in new and new.get("node_class")=="Event":
            new["temporal_mentions"]=[_localize_evidence(x,narrative) for x in new.get("temporal_mentions",[])]
        if op=="MODIFY":
            old=_find_id(out,target); old.clear(); old.update(new)
        elif "node_id" in new: out["nodes"].append(new)
        elif "edge_id" in new: out["edges"].append(new)
        else: raise ValueError("record_must_be_node_or_edge")
        dirty.append(expected)
        if op=="ADD" or semantic_changed: canonical_dirty.append(expected)
        log.append({"operation":op,"target_id":target,"assigned_id":expected,"model_id_ignored":model_id!=expected,"reason":item["reason"],"evidence":localized_op_evidence,"application":"applied"})
    for idx,issue in enumerate(response.get("unresolved",[])):
        # Preserve model quotations as unlocalized source text; they are not graph evidence.
        out["unresolved"].append({"stage":"refinement","record_type":"issue","reason":"unresolved_review_item","raw_record":{"issue":issue["issue"],"evidence_quotes":[x["quote"] for x in issue.get("evidence",[])]},"related_ids":[]})
    if canonical_dirty:
        out["status"]="partial"
        out["unresolved"].append({"stage":"canonicalization","record_type":"closure","reason":"canonicalization_pending_for_refined_records","raw_record":{"affected_ids":canonical_dirty},"related_ids":canonical_dirty})
    errors=validate_graph(out,narrative,schema_dir)
    if errors: raise ValueError(f"refined_graph_invalid:{errors}")
    return out,log
