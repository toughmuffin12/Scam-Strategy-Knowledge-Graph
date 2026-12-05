from __future__ import annotations
import csv, hashlib, json, os, pathlib, sys, time

ROOT = pathlib.Path(__file__).resolve().parents[2]
EXP = pathlib.Path(__file__).resolve().parent
STAGE1 = ROOT / "outputs" / "pilot_A_process_aware_joint_v1_attempt02" / "gpt_6_luna" / "joint"
SOURCE_EXEC_MANIFEST = ROOT / "outputs" / "pilot_A_process_aware_joint_v1_attempt02" / "execution_manifest.json"
OUT = ROOT / "outputs" / "pilot_b_end_to_end_attempt10"
PRIOR_ATTEMPT = ROOT / "outputs" / "pilot_b_end_to_end_attempt09"
PILOT_A_CLIENT = ROOT / "experiments" / "01_model_architecture_comparison"
sys.path[:0] = [str(ROOT / "src"), str(EXP / "src"), str(PILOT_A_CLIENT)]

from pilot_b.embedding_cache import CachedSentenceEmbedder
from pilot_b.workflow import PilotBWorkflow
from sskg_construction.llm_client import BudgetGuard, LLMCallError
from sskg_construction.validate import validate_graph
from standard_client import StandardChatCompletionsClient

MODEL = "gpt-6-luna"
PRICES = {"input_usd_per_million": 0.10, "output_usd_per_million": 0.50}
REPORT_ORDER = ["395918", "1063136", "329894", "211509", "817746", "962349", "563227", "950555", "557279", "863563"]
TIMEOUT = {"connect": 10, "read": 180, "write": 60, "pool": 60}
MAX_ATTEMPTS = 100
MAX_SPEND = 1.00
NATIVE_OUTPUT_RESERVE = 128000  # accounting reserve only; no output-limit parameter is sent

def sha(data: bytes) -> str: return hashlib.sha256(data).hexdigest()
def write_json(path: pathlib.Path, obj):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
def read_exact_text(path: pathlib.Path) -> str:
    with path.open("r", encoding="utf-8", newline="") as f: return f.read()

def load_inputs():
    manifest = json.loads(SOURCE_EXEC_MANIFEST.read_text(encoding="utf-8"))
    expected = {str(x["report_id"]):x["narrative_sha256"] for x in manifest.get("results",[])}
    if set(expected) != set(REPORT_ORDER): raise RuntimeError("frozen_stage1_manifest_report_set_mismatch")
    graphs, narratives, rows = [], {}, []
    for rid in REPORT_ORDER:
        report_dir = STAGE1 / rid
        graph_path = report_dir / "raw_graph.json"
        narrative_path = report_dir / "input" / "narrative.txt"
        if not graph_path.is_file() or not narrative_path.is_file(): raise RuntimeError(f"frozen_stage1_input_missing:{rid}")
        graph_bytes = graph_path.read_bytes(); narrative_bytes = narrative_path.read_bytes()
        narrative = read_exact_text(narrative_path)
        digest = sha(narrative.encode("utf-8"))
        graph = json.loads(graph_bytes.decode("utf-8"))
        if digest != expected.get(rid) or graph.get("narrative_sha256") != digest:
            raise RuntimeError(f"frozen_stage1_hash_mismatch:{rid}")
        if str(graph.get("report_id")) != rid: raise RuntimeError(f"frozen_stage1_report_id_mismatch:{rid}")
        graphs.append(graph); narratives[rid] = narrative
        rows.append({"report_id":rid,"narrative_sha256":digest,"narrative_file_sha256":sha(narrative_bytes),"stage1_graph_sha256":sha(graph_bytes),"stage1_status":graph.get("status"),"nodes":len(graph.get("nodes",[])),"edges":len(graph.get("edges",[]))})
    return graphs, narratives, rows

def config_record(inputs):
    prompt_files = [ROOT/"prompts"/"define_semantics.txt", ROOT/"prompts"/"refinement.txt", EXP/"prompts_canonical_judgments_batch.txt"]
    schema_files = [ROOT/"schemas"/"definition_batch.schema.json", ROOT/"schemas"/"definition.schema.json", ROOT/"schemas"/"refinement_response.schema.json", EXP/"schemas_canonical_decisions_batch.schema.json"]
    code_files = [EXP/"src"/"pilot_b"/"workflow.py", EXP/"src"/"pilot_b"/"batching.py", EXP/"src"/"pilot_b"/"embedding_cache.py", EXP/"run_pilot_b.py", PILOT_A_CLIENT/"standard_client.py"]
    hashes = {str(p.relative_to(ROOT)):sha(p.read_bytes()) for p in prompt_files+schema_files+code_files}
    record = {"version":"pilot_b_end_to_end_v1","scope_report_ids":REPORT_ORDER,"frozen_stage1_inputs":inputs,
      "generation":{"provider":"OpenAI Chat Completions","endpoint":"https://api.openai.com/v1/chat/completions","model":MODEL,"reasoning_effort":"medium","service_tier":"default","temperature":"omitted","top_p":"omitted","max_tokens":"omitted","response_format":"strict_json_schema","timeout_seconds":TIMEOUT,"max_http_attempts_including_retries":MAX_ATTEMPTS,"max_attempts_per_logical_request":2,"transport_errors_retried":False},
      "budget":{"max_spend_usd":MAX_SPEND,"pricing_usd_per_million":PRICES,"cached_input_discount_assumed":False,"output_reserve_tokens_per_attempt":NATIVE_OUTPUT_RESERVE,"reserve_is_sent_as_request_limit":False},
      "embedding":{"model_id":"sentence-transformers/all-MiniLM-L6-v2","device":"cpu","local_only":True,"api_requests":0,"batch_size":32},
      "stages":{"stage2":"deduplicated contexts, up to 8 deterministic evidence-ranked instances per context in prompt; token-aware batches","stage3":"MiniLM top-5 retrieval within semantic class and endpoint signature; batched LLM judgments; only explicit equivalence maps; original predicates retained","stage4":"one evidence-grounded refinement request per report; incremental definitions/mappings only for semantic delta; final graph export"},
      "token_batch_budgets":{"stage2":18000,"stage2_fixed_overhead":2500,"stage3":12000,"stage3_fixed_overhead":2200},
      "continuation":{"source_attempt":str(PRIOR_ATTEMPT),"previous_http_attempts":31,"previous_known_cost_usd":0.1160234,"previous_unknown_reserved_cost_usd":0.0703803,"previous_unknown_usage_attempts":1,"reused_successful_calls":[f"stage2/definition_batch_{i:03d}" for i in range(1,6)]+[f"stage3/judgment_batch_{i:03d}" for i in range(1,21)]+[f"stage4/refinement_{rid}" for rid in ["395918","1063136","329894","211509","817746"]]},"artifact_hashes":hashes}
    record["configuration_sha256"] = sha(json.dumps(record,sort_keys=True,ensure_ascii=False,separators=(",",":")).encode("utf-8"))
    return record

def render(template: str, variables: dict) -> str:
    import re
    return re.sub(r"\{\{([a-zA-Z0-9_]+)\}\}",lambda m:str(variables.get(m.group(1),m.group(0))),template)

def make_provider(client, out):
    prompt_dir = ROOT / "prompts"
    templates = {
      "define": (prompt_dir/"define_semantics.txt").read_text(encoding="utf-8"),
      "canonicalize_batch": (EXP/"prompts_canonical_judgments_batch.txt").read_text(encoding="utf-8"),
      "refinement": (prompt_dir/"refinement.txt").read_text(encoding="utf-8")}
    def provider(stage,payload,key):
        call_dir = out / "requests" / key
        parsed_path = call_dir / "parsed.json"
        if parsed_path.is_file(): return json.loads(parsed_path.read_text(encoding="utf-8"))
        if stage == "define":
            user = render(templates[stage],{"contexts":payload["contexts"]}); schema_dir=ROOT/"schemas"; schema_file="definition_batch.schema.json"; schema_name="sskg_definitions_v1"
        elif stage == "canonicalize_batch":
            user = render(templates[stage],{"items":payload["items"]}); schema_dir=EXP; schema_file="schemas_canonical_decisions_batch.schema.json"; schema_name="sskg_canonical_decisions_batch_v1"
        elif stage == "refinement":
            user = render(templates[stage],{"narrative":payload["narrative"],"graph":payload["graph"]}); schema_dir=ROOT/"schemas"; schema_file="refinement_response.schema.json"; schema_name="sskg_refinement_v1"
        else: raise ValueError(f"unknown_stage:{stage}")
        result=client.complete_json(system="Follow the supplied task instructions exactly. Return only valid JSON matching the response schema.",user=user,schema_dir=schema_dir,schema_file=schema_file,schema_name=schema_name,output_dir=call_dir)
        return result["payload"]
    return provider

def summarize_usage(out, guard):
    rows=[]
    for p in (out/"requests").rglob("request_ledger.jsonl"):
        stage="incremental" if "incremental" in p.parts else ("stage2" if "stage2" in p.parts else "stage3" if "stage3" in p.parts else "stage4")
        for line in p.read_text(encoding="utf-8").splitlines():
            if line.strip(): rows.append((stage,json.loads(line)))
    by_stage={}
    for stage,row in rows:
        a=by_stage.setdefault(stage,{"http_attempts":0,"prompt_tokens":0,"completion_tokens":0,"known_usage_attempts":0,"unknown_usage_attempts":0,"estimated_cost_usd":0.0})
        a["http_attempts"]+=1;u=row.get("usage")
        if isinstance(u,dict) and isinstance(u.get("prompt_tokens"),int) and isinstance(u.get("completion_tokens"),int):
            a["known_usage_attempts"]+=1;a["prompt_tokens"]+=u["prompt_tokens"];a["completion_tokens"]+=u["completion_tokens"]
            a["estimated_cost_usd"]+=(u["prompt_tokens"]*PRICES["input_usd_per_million"]+u["completion_tokens"]*PRICES["output_usd_per_million"])/1_000_000
        else:a["unknown_usage_attempts"]+=1
    for a in by_stage.values(): a["estimated_cost_usd"]=round(a["estimated_cost_usd"],8)
    return {"stages":by_stage,"budget_guard":guard.snapshot(),"total_http_attempts":len(rows),"total_prompt_tokens":sum(x[1].get("usage",{}).get("prompt_tokens",0) for x in rows if isinstance(x[1].get("usage"),dict)),"total_completion_tokens":sum(x[1].get("usage",{}).get("completion_tokens",0) for x in rows if isinstance(x[1].get("usage"),dict))}

def main():
    if not os.environ.get("OPENAI_API_KEY"): raise RuntimeError("OPENAI_API_KEY is not set; value not displayed")
    graphs,narratives,input_rows=load_inputs()
    out=OUT;out.mkdir(parents=True,exist_ok=True)
    config=config_record(input_rows)
    config_path=out/"EXPERIMENT_CONFIGURATION.json"
    if config_path.exists() and json.loads(config_path.read_text(encoding="utf-8")) != config: raise RuntimeError("existing_output_configuration_mismatch")
    if not config_path.exists(): write_json(config_path,config)
    write_json(out/"frozen_input_manifest.json",{"source_execution_manifest":str(SOURCE_EXEC_MANIFEST),"report_order":REPORT_ORDER,"inputs":input_rows})
    usage_path=out/"usage_state.json"
    guard=BudgetGuard(MAX_SPEND,MAX_ATTEMPTS,PRICES["input_usd_per_million"],PRICES["output_usd_per_million"],usage_path)
    client=StandardChatCompletionsClient(model=MODEL,max_completion_tokens=None,cost_reserve_output_tokens=NATIVE_OUTPUT_RESERVE,reasoning_effort="medium",timeout=TIMEOUT,max_attempts=2,budget_guard=guard)
    embedder=CachedSentenceEmbedder("sentence-transformers/all-MiniLM-L6-v2",out/"cache"/"embedding_cache.json",batch_size=32,device="cpu")
    workflow=PilotBWorkflow(make_provider(client,out),embedder,ROOT/"schemas",out,definition_token_budget=18000,judgment_token_budget=12000)
    state_path=out/"execution_state.json"
    start=time.time();write_json(state_path,{"status":"running","started_unix":start,"configuration_sha256":config["configuration_sha256"],"completed_report_ids":[]})
    try:
        result=workflow.run(graphs,narratives)
        # Validate final graph count/order and each graph again before learning export.
        final=result["final_graphs"]
        if [str(g["report_id"]) for g in final] != REPORT_ORDER: raise RuntimeError("final_report_order_mismatch")
        report_rows=[]
        for g in final:
            rid=str(g["report_id"]);errs=validate_graph(g,narratives[rid],ROOT/"schemas")
            refinement_failure=out/"stage4"/"refinement_failures"/(rid+".json")
            refinement_state="not_applied" if refinement_failure.exists() else "applied"
            report_rows.append({"report_id":rid,"status":g.get("status"),"nodes":len(g.get("nodes",[])),"edges":len(g.get("edges",[])),"unresolved":len(g.get("unresolved",[])),"validation":"passed" if not errs else "failed","validation_error_count":len(errs),"refinement_status":refinement_state,"narrative_sha256":g.get("narrative_sha256")})
            write_json(out/"final_validation"/(rid+".json"),{"structural_valid":not bool(errs),"errors":errs,"semantic_reviewed_by_human":False})
        import numpy as np
        from pilot_b.learning import smoke
        learned,node_types,edge_types=smoke(final,embedder)
        np.save(out/"final_graph_embeddings.npy",learned)
        write_json(out/"graph_learning_smoke.json",{"status":"passed","method":"R-GCN forward/backward smoke only; no training or performance claim","embedding_shape":list(learned.shape),"node_type_vocabulary":node_types,"relation_vocabulary":edge_types,"report_order":REPORT_ORDER})
        with (out/"PER_REPORT_FINAL_GRAPHS.csv").open("w",newline="",encoding="utf-8") as f:
            w=csv.DictWriter(f,fieldnames=list(report_rows[0]));w.writeheader();w.writerows(report_rows)
        write_json(out/"FINAL_CANONICAL_SCHEMA.json",result["mapping"])
        write_json(out/"FINAL_SEMANTIC_DEFINITIONS.json",result["vocabulary"])
        write_json(out/"FINAL_REFINEMENT_CHANGE_LOGS.json",{"patch_logs":result["patch_logs"],"semantic_delta":result["semantic_delta"]})
        usage=summarize_usage(out,guard);write_json(out/"API_USAGE_SUMMARY.json",usage)
        write_json(state_path,{"status":"completed_with_report_failures" if any(r['validation']!='passed' or r['refinement_status']!='applied' for r in report_rows) else "completed","started_unix":start,"finished_unix":time.time(),"elapsed_seconds":round(time.time()-start,3),"configuration_sha256":config["configuration_sha256"],"completed_report_ids":REPORT_ORDER,"report_rows":report_rows,"usage":usage})
    except Exception as exc:
        usage=summarize_usage(out,guard)
        write_json(out/"API_USAGE_SUMMARY.json",usage)
        write_json(state_path,{"status":"stopped_with_error","started_unix":start,"finished_unix":time.time(),"elapsed_seconds":round(time.time()-start,3),"configuration_sha256":config["configuration_sha256"],"exception_type":type(exc).__name__,"error":str(exc),"usage":usage})
        raise

if __name__=="__main__": main()
