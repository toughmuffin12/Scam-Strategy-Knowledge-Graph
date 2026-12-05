"""Orchestrate the independent four-stage SSKG construction prototype."""
from __future__ import annotations
import hashlib, json, pathlib, re
from .assemble import assemble_report
from .canonicalize import apply_mappings, retrieve_candidates
from .definitions import collect_definition_contexts, prompt_context_sample, validate_definition
from .llm_client import LLMCallError
from .refine import apply_refinement
from .schema_io import validator_for
from .validate import validate_graph


def _write_text_exact(path: pathlib.Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as f: f.write(text)


def _write_json(path: pathlib.Path, value: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2)+"\n", encoding="utf-8")


def _sha_file(path: pathlib.Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _accepted_response_hash(call_dir: pathlib.Path) -> str | None:
    ledger=call_dir/"request_ledger.jsonl"
    if not ledger.exists(): return None
    rows=[json.loads(x) for x in ledger.read_text(encoding="utf-8").splitlines() if x.strip()]
    return next((x.get("response_sha256") for x in reversed(rows) if x.get("response_sha256")),None)


def _accepted_response_attempt(call_dir: pathlib.Path) -> int | None:
    ledger=call_dir/"request_ledger.jsonl"
    if not ledger.exists(): return None
    rows=[json.loads(x) for x in ledger.read_text(encoding="utf-8").splitlines() if x.strip()]
    return next((x.get("attempt") for x in reversed(rows) if x.get("response_sha256")),None)


def _call(client, prompt_dir: pathlib.Path, schema_dir: pathlib.Path, prompt_name: str,
          schema_name: str, schema_response_name: str, variables: dict, call_dir: pathlib.Path):
    template = (prompt_dir / prompt_name).read_text(encoding="utf-8")
    # One-pass substitution: placeholder-like text inside narrative data remains data.
    user = re.sub(r"\{\{([a-zA-Z0-9_]+)\}\}", lambda m: variables.get(m.group(1), m.group(0)), template)
    return client.complete_json(system="Follow the supplied task instructions exactly. Return only valid JSON matching the response schema.",
        user=user, schema_dir=schema_dir, schema_file=schema_name,
        schema_name=schema_response_name, output_dir=call_dir)


def run_stage1(report_id: str, narrative: str, client, project_root: pathlib.Path,
               output_root: pathlib.Path, arm: str = "two_pass") -> dict:
    """Run Pass 1 plus Pass 2, or the paired joint-extraction comparison arm."""
    report_id = str(report_id); digest = hashlib.sha256(narrative.encode("utf-8")).hexdigest()
    report_dir = pathlib.Path(output_root) / arm / report_id
    report_dir.mkdir(parents=True, exist_ok=True)
    existing=report_dir/"raw_graph.json"
    status_file=report_dir/"stage1_status.json"
    if existing.exists() and status_file.exists():
        try:
            old=json.loads(existing.read_text(encoding="utf-8")); status=json.loads(status_file.read_text(encoding="utf-8"))
            if old.get("narrative_sha256")==digest and status.get("status")=="complete": return old
        except Exception: pass
    _write_text_exact(report_dir / "input" / "narrative.txt", narrative)
    _write_json(report_dir / "input" / "manifest.json", {"report_id": report_id, "narrative_sha256": digest, "characters": len(narrative), "offset_unit": "unicode_codepoint", "newline_translation": False})
    schema_dir = pathlib.Path(project_root) / "schemas"; prompt_dir = pathlib.Path(project_root) / "prompts"
    try:
        if arm == "joint":
            call_dir=report_dir/"stage1_joint"
            saved=call_dir/"parsed.json"
            if saved.exists(): payload=json.loads(saved.read_text(encoding="utf-8")); joint_hash=_accepted_response_hash(call_dir);joint_attempt=_accepted_response_attempt(call_dir)
            else:
                result = _call(client, prompt_dir, schema_dir, "joint_extraction.txt", "joint_output.schema.json", "sskg_joint_extraction_v1",
                    {"report_id": report_id, "narrative_sha256": digest, "narrative": narrative}, call_dir)
                payload=result["payload"]; joint_hash=result["response_sha256"];joint_attempt=result["attempt"]
            errors = list(validator_for(schema_dir, "joint_output.schema.json").iter_errors(payload))
            if errors: raise ValueError("joint_schema:"+";".join(e.message for e in errors))
            p1 = {k: payload[k] for k in ("report_id", "narrative_sha256", "entities", "events")}
            p2 = {k: payload[k] for k in ("report_id", "narrative_sha256", "relations", "event_inventory_issues")}
            p1hash = joint_hash
            p2hash = p1hash
            p1attempt=joint_attempt;p2attempt=joint_attempt
        else:
            p1dir=report_dir/"stage1_pass1"; p1_saved=report_dir/"intermediate"/"pass1_output.json"
            if p1_saved.exists(): p1=json.loads(p1_saved.read_text(encoding="utf-8")); p1hash=_accepted_response_hash(p1dir);p1attempt=_accepted_response_attempt(p1dir)
            elif (p1dir/"parsed.json").exists(): p1=json.loads((p1dir/"parsed.json").read_text(encoding="utf-8")); p1hash=_accepted_response_hash(p1dir);p1attempt=_accepted_response_attempt(p1dir); _write_json(p1_saved,p1)
            else:
                p1res = _call(client, prompt_dir, schema_dir, "pass1_event_arguments.txt", "pass1_output.schema.json", "sskg_pass1_v1",
                    {"report_id": report_id, "narrative_sha256": digest, "narrative": narrative}, p1dir)
                p1=p1res["payload"]; p1hash=p1res["response_sha256"];p1attempt=p1res["attempt"]
            errors = list(validator_for(schema_dir, "pass1_output.schema.json").iter_errors(p1))
            if errors: raise ValueError("pass1_schema:"+";".join(e.message for e in errors))
            # Checkpoint accepted Pass 1 before starting Pass 2; an interrupted second call
            # must not erase recoverable event/entity extraction.
            _write_json(report_dir / "intermediate" / "pass1_output.json", p1)
            inventory = json.dumps({"entities": p1["entities"], "events": p1["events"]}, ensure_ascii=False, separators=(",", ":"))
            p2dir=report_dir/"stage1_pass2"
            if (p2dir/"parsed.json").exists(): p2=json.loads((p2dir/"parsed.json").read_text(encoding="utf-8")); p2hash=_accepted_response_hash(p2dir);p2attempt=_accepted_response_attempt(p2dir)
            else:
                p2res = _call(client, prompt_dir, schema_dir, "pass2_relations.txt", "pass2_output.schema.json", "sskg_pass2_v1",
                    {"report_id": report_id, "narrative_sha256": digest, "narrative": narrative, "inventory": inventory}, p2dir)
                p2=p2res["payload"]; p2hash=p2res["response_sha256"];p2attempt=p2res["attempt"]
        _write_json(report_dir / "intermediate" / "pass1_output.json", p1)
        _write_json(report_dir / "intermediate" / "pass2_output.json", p2)
        graph = assemble_report(report_id, narrative, p1, p2, schema_dir, p1hash, p2hash,p1attempt,p2attempt)
        _write_json(report_dir / "raw_graph.json", graph)
        _write_json(report_dir / "stage1_status.json", {"status": graph["status"], "node_count": len(graph["nodes"]), "edge_count": len(graph["edges"]), "unresolved_count": len(graph["unresolved"])})
        return graph
    except Exception as exc:
        if arm != "joint" and (report_dir / "intermediate" / "pass1_output.json").exists():
            p1 = json.loads((report_dir / "intermediate" / "pass1_output.json").read_text(encoding="utf-8"))
            p1hash = _accepted_response_hash(report_dir / "stage1_pass1"); p1attempt=_accepted_response_attempt(report_dir / "stage1_pass1")
            ledger = report_dir / "stage1_pass1" / "request_ledger.jsonl"
            if ledger.exists():
                rows=[json.loads(x) for x in ledger.read_text(encoding="utf-8").splitlines() if x.strip()]
                good=[x for x in rows if x.get("response_sha256")]
                if good: p1hash=good[-1]["response_sha256"];p1attempt=good[-1].get("attempt")
            graph = assemble_report(report_id,narrative,p1,None,schema_dir,p1hash,None,p1attempt,None)
            graph["unresolved"].append({"stage":"pass2","record_type":"stage","reason":type(exc).__name__,"raw_record":{"detail":str(exc)},"related_ids":[]})
            graph["status"] = "partial" if graph["nodes"] else "failed"
            _write_json(report_dir / "raw_graph.json", graph)
            _write_json(report_dir / "stage1_status.json", {"status":graph["status"],"failure_type":type(exc).__name__,"reason":str(exc),"pass1_preserved":True,"stage":"pass2"})
            return graph
        _write_json(report_dir / "stage1_status.json", {"status": "failed", "failure_type": type(exc).__name__, "reason": str(exc), "stage": "pass1_or_joint"})
        failed = {"report_id": report_id, "narrative_sha256": digest, "schema_version": "sskg_event_graph_v0.1", "status": "failed", "nodes": [], "edges": [], "unresolved": [{"stage": "stage1", "record_type": "report", "reason": type(exc).__name__, "raw_record": str(exc), "related_ids": []}]}
        _write_json(report_dir / "raw_graph.json", failed)
        return failed


def define_batch(graphs: list[dict], client, project_root: pathlib.Path, output_dir: pathlib.Path, chunk_size: int = 8) -> list[dict]:
    if any(g.get("status")!="complete" for g in graphs):
        raise ValueError("stage2_requires_complete_structurally_valid_graphs")
    schema_dir = pathlib.Path(project_root) / "schemas"; prompt_dir = pathlib.Path(project_root) / "prompts"
    contexts = collect_definition_contexts(graphs)
    terms = sorted(contexts)
    output_dir=pathlib.Path(output_dir); _write_json(output_dir / "definition_contexts_full.json", {"contexts":contexts,"context_sampling":{"method":"lowest SHA-256 rank of instance_id","max_per_key":8,"max_excerpt_chars":500,"evidence_excerpt":"exact quote prefix; full quote retained above"}})
    sampled=prompt_context_sample(contexts,8,500)
    all_defs = []
    for offset in range(0, len(terms), chunk_size):
        subset = {key: sampled[key] for key in terms[offset:offset+chunk_size]}
        call_dir=pathlib.Path(output_dir)/f"chunk_{offset//chunk_size+1:03d}"
        parsed=call_dir/"parsed.json"
        result={"payload":json.loads(parsed.read_text(encoding="utf-8"))} if parsed.exists() else _call(client, prompt_dir, schema_dir, "define_semantics.txt", "definition_batch.schema.json", "sskg_definitions_v1",
            {"contexts": json.dumps(subset, ensure_ascii=False, indent=2)}, call_dir)
        errors = list(validator_for(schema_dir, "definition_batch.schema.json").iter_errors(result["payload"]))
        if errors: raise ValueError("definition_schema:"+";".join(e.message for e in errors))
        all_defs.extend(result["payload"]["definitions"])
    expected=set(terms); got=[d.get("context_key") for d in all_defs]
    if len(got)!=len(set(got)) or set(got)!=expected: raise ValueError("definition_context_coverage_mismatch")
    definition_ids=[d.get("definition_id") for d in all_defs]
    if None in definition_ids or len(definition_ids)!=len(set(definition_ids)): raise ValueError("definition_id_missing_or_duplicate")
    from .definitions import validate_definition
    problems={d.get("context_key"):validate_definition(d,contexts) for d in all_defs}
    for d in all_defs:
        key=d.get("context_key"); allowed={x["instance_id"] for x in sampled.get(key,[])}
        if not set(d.get("evidence_context_ids",[]))<=allowed: problems.setdefault(key,[]).append("evidence_context_id_not_supplied_in_prompt")
    problems={k:v for k,v in problems.items() if v}
    if problems: raise ValueError("definition_validation_failed:"+json.dumps(problems,sort_keys=True))
    _write_json(output_dir / "definitions.json", {"definitions": all_defs, "contexts": contexts})
    return all_defs


def canonicalize_definitions(definitions: list[dict], client, project_root: pathlib.Path, output_dir: pathlib.Path, top_k: int = 5) -> dict:
    """Retrieve candidates, ask for equivalence, then preserve non-equivalent terms."""
    from .ids import NAMESPACE
    import uuid
    schema_dir = pathlib.Path(project_root) / "schemas"; prompt_dir = pathlib.Path(project_root) / "prompts"
    canonical: list[dict] = []; mappings: list[dict] = []
    definitions=sorted(definitions,key=lambda d:(d["semantic_class"],d.get("context_key", ""),d["raw_label"],d["definition"]))
    for idx, definition in enumerate(definitions):
        sem = definition["semantic_class"]
        signature=(definition.get("context_key", "").rsplit("::",1)[-1])
        pool = [x for x in canonical if x["semantic_class"] == sem and x.get("signature", "") == signature]
        query = definition["raw_label"] + " " + definition["definition"]
        candidates = retrieve_candidates(query, pool, top_k=top_k)
        for c in candidates: c["candidate"].setdefault("raw_label", c["candidate"].get("member_raw_labels",[""])[0])
        own_id = f"can:{uuid.uuid5(NAMESPACE, sem+'|'+definition.get('context_key','')+'|'+definition['raw_label']+'|'+definition['definition']).hex}"
        decision = "seed"; chosen = own_id; rationale = "First observed term in this semantic class; stored as its own canonical entry, not merged."
        if candidates:
            call_dir=pathlib.Path(output_dir)/f"decision_{idx+1:05d}"; parsed=call_dir/"parsed.json"
            payload=json.loads(parsed.read_text(encoding="utf-8")) if parsed.exists() else _call(client, prompt_dir, schema_dir, "canonicalization_judge.txt", "canonical_decision.schema.json", "sskg_canonical_decision_v1",
                {"raw_definition": json.dumps(definition, ensure_ascii=False), "candidates": json.dumps(candidates, ensure_ascii=False)}, call_dir)["payload"]
            errs = list(validator_for(schema_dir, "canonical_decision.schema.json").iter_errors(payload))
            if errs: raise ValueError("canonical_decision_schema:"+";".join(e.message for e in errs))
            decision, rationale = payload["decision"], payload["rationale"]
            requested = payload.get("chosen_canonical_id")
            allowed = {x["candidate"]["canonical_id"] for x in candidates}
            if decision == "equivalent" and requested in allowed:
                chosen = requested
            elif decision == "uncertain":
                chosen = None
            elif decision == "equivalent":
                decision = "unresolved_invalid_candidate"; chosen = None
            else:
                chosen = own_id
        if chosen == own_id:
            item = {"canonical_id": own_id, "semantic_class": sem, "definition": definition["definition"],
                    "raw_label":definition["raw_label"],"member_raw_labels": [definition["raw_label"]], "signature":signature}
            if sem == "relation_predicate": item.update({"domain": definition.get("domain", []), "range": definition.get("range", []), "direction_note": "Directed from source to target; original direction remains on every instance."})
            canonical.append(item)
        mappings.append({"context_key":definition.get("context_key", ""),"raw_label": definition["raw_label"], "semantic_class": sem, "decision": decision,
                         "canonical_id": chosen, "evidence": rationale, "review_status": "proposed"})
        if decision == "equivalent" and chosen:
            target = next(x for x in canonical if x["canonical_id"] == chosen)
            if definition["raw_label"] not in target["member_raw_labels"]: target["member_raw_labels"].append(definition["raw_label"])
    result = {"schema_version": "sskg_canonical_schema_v0.1", "types": [x for x in canonical if x["semantic_class"] != "relation_predicate"],
              "predicates": [x for x in canonical if x["semantic_class"] == "relation_predicate"], "mappings": mappings}
    ids=[x["canonical_id"] for x in canonical]
    if len(ids)!=len(set(ids)): raise ValueError("duplicate_canonical_id")
    context_keys=[m["context_key"] for m in mappings]
    if len(context_keys)!=len(set(context_keys)): raise ValueError("duplicate_canonical_mapping_key")
    by_id=set(ids)
    for m in mappings:
        if m["decision"]=="equivalent" and m.get("canonical_id") not in by_id: raise ValueError("equivalent_mapping_target_invalid")
    reg_errors=list(validator_for(schema_dir,"canonical_schema.schema.json").iter_errors(result))
    if reg_errors: raise ValueError("canonical_registry_invalid:"+";".join(e.message for e in reg_errors))
    _write_json(pathlib.Path(output_dir) / "canonical_schema.json", result)
    return result


def refine_graph(graph: dict, narrative: str, client, project_root: pathlib.Path, output_dir: pathlib.Path,
                 response_sha256: str | None = None, canonical_registry: dict | None = None) -> dict:
    schema_dir = pathlib.Path(project_root) / "schemas"; prompt_dir = pathlib.Path(project_root) / "prompts"
    pre_errors=validate_graph(graph,narrative,schema_dir)
    if pre_errors:
        _write_json(pathlib.Path(output_dir)/"validation.json",{"structural_valid":False,"semantic_reviewed_by_human":False,"errors":pre_errors})
        raise ValueError(f"refinement_input_invalid:{pre_errors}")
    request_dir=pathlib.Path(output_dir)/"request"; parsed=request_dir/"parsed.json"
    if parsed.exists():
        payload=json.loads(parsed.read_text(encoding="utf-8")); response_sha256=response_sha256 or _accepted_response_hash(request_dir); response_attempt=_accepted_response_attempt(request_dir)
    else:
        result = _call(client, prompt_dir, schema_dir, "refinement.txt", "refinement_response.schema.json", "sskg_refinement_v1",
            {"narrative": narrative, "graph": json.dumps(graph, ensure_ascii=False, indent=2)}, request_dir)
        payload=result["payload"]; response_sha256=response_sha256 or result.get("response_sha256"); response_attempt=result.get("attempt")
    try:
        refined, log = apply_refinement(graph, payload, narrative, schema_dir,response_sha256,response_attempt)
    except Exception as exc:
        _write_json(pathlib.Path(output_dir)/"validation.json",{"structural_valid":False,"semantic_reviewed_by_human":False,"errors":[{"code":"refinement_transaction_rejected","detail":str(exc)}]})
        raise
    errors=validate_graph(refined,narrative,schema_dir)
    if errors:
        _write_json(pathlib.Path(output_dir)/"validation.json",{"structural_valid":False,"semantic_reviewed_by_human":False,"errors":errors})
        raise ValueError(f"refined_graph_invalid:{errors}")
    if canonical_registry:
        valid={x["canonical_id"] for x in canonical_registry.get("types",[])+canonical_registry.get("predicates",[])}
        for e in refined["edges"]:
            if e.get("canonical_predicate_id") and e["canonical_predicate_id"] not in valid:
                _write_json(pathlib.Path(output_dir)/"validation.json",{"structural_valid":False,"semantic_reviewed_by_human":False,"errors":[{"code":"stale_canonical_predicate_id","edge_id":e["edge_id"]}]})
                raise ValueError("stale_canonical_predicate_id")
        for n in refined["nodes"]:
            if n.get("canonical_type_id") and n["canonical_type_id"] not in valid:
                _write_json(pathlib.Path(output_dir)/"validation.json",{"structural_valid":False,"semantic_reviewed_by_human":False,"errors":[{"code":"stale_canonical_type_id","node_id":n["node_id"]}]})
                raise ValueError("stale_canonical_type_id")
    _write_json(pathlib.Path(output_dir) / "refined_graph.json", refined)
    _write_json(pathlib.Path(output_dir) / "change_log.json", log)
    _write_json(pathlib.Path(output_dir) / "validation.json", {"structural_valid": True, "canonicalization_complete":not any(x['reason']=='canonicalization_pending_for_refined_records' for x in refined['unresolved']), "semantic_reviewed_by_human": False, "errors": []})
    return refined
