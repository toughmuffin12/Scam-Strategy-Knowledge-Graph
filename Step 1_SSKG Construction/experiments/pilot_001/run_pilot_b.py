"""Pilot B: later-stage evaluation on frozen Pilot A Stage 1 outputs only."""
from __future__ import annotations
import argparse,csv,hashlib,json,pathlib,sys
ROOT=pathlib.Path(__file__).resolve().parents[2];sys.path.insert(0,str(ROOT/'src'))
sys.path.insert(0,str(pathlib.Path(__file__).resolve().parent))
from run_pilot_a import load_inputs
from sskg_construction.pilot_control import freeze_run_manifest,verify_approval,estimate_cost,is_systemic_failure
from sskg_construction.llm_client import ChatCompletionsClient,BudgetGuard
from sskg_construction.pipeline import define_batch,canonicalize_definitions,refine_graph,_write_json
from sskg_construction.canonicalize import apply_mappings
from sskg_construction.validate import validate_graph

def validate_stage1_graph(graph, report_id, narrative, schema_dir):
    """Reject a frozen Stage 1 graph whose identity, source text, or structure differs."""
    digest=hashlib.sha256(narrative.encode('utf-8')).hexdigest()
    if str(graph.get('report_id'))!=str(report_id):raise ValueError('stage1_graph_report_id_mismatch:'+str(report_id))
    if graph.get('narrative_sha256')!=digest:raise ValueError('stage1_graph_narrative_hash_mismatch:'+str(report_id))
    if graph.get('status')=='complete':
        errors=validate_graph(graph,narrative,schema_dir)
        if errors:raise ValueError('stage1_graph_validation_failed:'+str(report_id)+':'+json.dumps(errors,sort_keys=True))
    return graph

def freeze_b(stage1_run, source, manifest, metadata, config, refs):
    stage1_run=pathlib.Path(stage1_run); base_path=ROOT/'experiments/pilot_001/.pilot_b_base.json'; base=freeze_run_manifest(ROOT,source,manifest,metadata,config,refs,base_path); base_path.unlink(missing_ok=True)
    a_run_manifest=stage1_run/'run_manifest.json'; a_run_status=stage1_run/'run_status.json'
    if not a_run_manifest.exists() or not a_run_status.exists():raise ValueError('pilot_b_requires_completed_pilot_a_run_manifest_and_status')
    a_manifest=json.loads(a_run_manifest.read_text(encoding='utf-8')); a_status=json.loads(a_run_status.read_text(encoding='utf-8'))
    expected_a=ROOT/'experiments/pilot_001/frozen_pilot_a_run_manifest.json'
    if not expected_a.exists() or json.loads(expected_a.read_text(encoding='utf-8')).get('frozen_run_manifest_sha256')!=a_manifest.get('frozen_run_manifest_sha256'):
        raise ValueError('pilot_a_frozen_manifest_mismatch')
    if a_status.get('status')!='completed':raise ValueError('pilot_a_run_not_completed')
    ids=base['report_ids']; _,_,narratives=load_inputs(source,manifest,metadata)
    if a_manifest.get('report_ids')!=ids or a_manifest.get('source_sha256')!=base['source_sha256'] or a_manifest.get('manifest_sha256')!=base['manifest_sha256'] or a_manifest.get('model')!=base['model']:
        raise ValueError('pilot_a_and_b_sample_or_model_mismatch')
    graph_hashes={}; report_statuses={}
    for arm in ('joint','two_pass'):
        report_statuses[arm]={}
        for rid in ids:
            report_dir=stage1_run/arm/rid; graph_path=report_dir/'raw_graph.json'; status_path=report_dir/'stage1_status.json'
            if not graph_path.exists() or not status_path.exists():raise ValueError('pilot_a_report_artifact_missing:'+arm+'/'+rid)
            graph=json.loads(graph_path.read_text(encoding='utf-8')); status=json.loads(status_path.read_text(encoding='utf-8'))
            validate_stage1_graph(graph,rid,narratives[rid],ROOT/'schemas')
            if status.get('status')!=graph.get('status'):raise ValueError('pilot_a_report_status_mismatch:'+arm+'/'+rid)
            report_statuses[arm][rid]={'status':graph['status'],'node_count':len(graph.get('nodes',[])),'edge_count':len(graph.get('edges',[]))}
            graph_hashes[f'{arm}/{rid}/raw_graph.json']=hashlib.sha256(graph_path.read_bytes()).hexdigest()
    payload={k:v for k,v in base.items() if k!='frozen_run_manifest_sha256'}
    payload.update({'pilot':'B','stage1_run_path':str(stage1_run.resolve()),'stage1_run_manifest_sha256':hashlib.sha256(a_run_manifest.read_bytes()).hexdigest(),'stage1_run_status_sha256':hashlib.sha256(a_run_status.read_bytes()).hexdigest(),'stage1_graph_hashes':graph_hashes,'stage1_report_statuses':report_statuses})
    payload['frozen_run_manifest_sha256']=hashlib.sha256(json.dumps(payload,sort_keys=True,separators=(',',':')).encode()).hexdigest()
    out=ROOT/'experiments/pilot_001/frozen_pilot_b_run_manifest.json';out.write_text(json.dumps(payload,indent=2)+'\n',encoding='utf-8');return payload,graph_hashes

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--source',type=pathlib.Path,required=True);ap.add_argument('--stage1-run-dir',type=pathlib.Path,required=True);ap.add_argument('--manifest',type=pathlib.Path,default=ROOT/'experiments/pilot_001/manifest.csv');ap.add_argument('--metadata',type=pathlib.Path,default=ROOT/'experiments/pilot_001/selection_metadata.json');ap.add_argument('--config',type=pathlib.Path,default=ROOT/'experiments/pilot_001/pilot_b_config.json');ap.add_argument('--approval',type=pathlib.Path);ap.add_argument('--execute',action='store_true');a=ap.parse_args()
    cfg=json.loads(a.config.read_text(encoding='utf-8'));refs=ROOT/cfg['reference_file'];meta,rows,narratives=load_inputs(a.source,a.manifest,a.metadata)
    frozen,hashes=freeze_b(a.stage1_run_dir,a.source,a.manifest,a.metadata,a.config,refs)
    if not a.execute:
        print(json.dumps({'mode':'dry_run_no_api_calls','pilot':'B','stage1_graphs_hashed':len(hashes),'run_manifest_sha256':frozen['frozen_run_manifest_sha256'],'model_candidate':cfg['model_candidate'],'estimate':estimate_cost(cfg,cfg['planning_estimates']),'api_calls':0},indent=2));return
    if not a.approval:raise SystemExit('--execute requires --approval')
    approval=verify_approval(a.approval,frozen,refs,[r['report_id'] for r in rows],narratives)
    for arm in ('joint','two_pass'):
        for rid in frozen['report_ids']:
            key=f'{arm}/{rid}/raw_graph.json';p=a.stage1_run_dir/arm/rid/'raw_graph.json'
            if key not in hashes:continue
            if hashlib.sha256(p.read_bytes()).hexdigest()!=hashes[key]:raise SystemExit('stage1_graph_changed_after_freeze')
    out=ROOT/'outputs'/('pilot_B_'+frozen['frozen_run_manifest_sha256'][:16]);out.mkdir(parents=True,exist_ok=True)
    _write_json(out/'run_manifest.json',frozen);_write_json(out/'approved_config.json',cfg)
    budget=BudgetGuard(float(approval['max_spend_usd']),approval['max_request_attempts'],cfg['prices_usd_per_million_tokens']['input'],cfg['prices_usd_per_million_tokens']['output'],out/'budget_state.json')
    if budget.unknown_attempts:
        _write_json(out/'run_status.json',{'status':'stopped_unknown_prior_request','budget':budget.snapshot()});raise SystemExit('unknown prior request; restart blocked')
    client=ChatCompletionsClient(model=cfg['model_candidate'],max_tokens=cfg['max_tokens'],timeout=cfg['timeouts_seconds'],max_attempts=cfg['max_attempts'],budget_guard=budget)
    statuses={};stop=None
    try:
        row_by_id={r['report_id']:r for r in rows}
        for arm in ('joint','two_pass'):
            graphs=[]
            for rid in frozen['report_ids']:
                path=a.stage1_run_dir/arm/rid/'raw_graph.json'
                if path.exists():
                    g=json.loads(path.read_text(encoding='utf-8'))
                    if g.get('status')=='complete':graphs.append(validate_stage1_graph(g,rid,narratives[rid],ROOT/'schemas'))
            armout=out/arm
            if not graphs:statuses[arm]={'stage2':'not_evaluated_no_complete_stage1_graphs'};continue
            try:
                defsfile=armout/'stage2'/'definitions.json'
                definitions=json.loads(defsfile.read_text(encoding='utf-8'))['definitions'] if defsfile.exists() else define_batch(graphs,client,ROOT,armout/'stage2')
                regfile=armout/'stage3'/'canonical_schema.json'
                registry=json.loads(regfile.read_text(encoding='utf-8')) if regfile.exists() else canonicalize_definitions(definitions,client,ROOT,armout/'stage3')
                statuses[arm]={'complete_stage1_graphs':len(graphs),'definitions':len(definitions),'canonical_mappings':len(registry['mappings'])}
                for g in graphs:
                    rid=g['report_id']; reportout=armout/rid; narrative=narratives[rid]
                    try:
                        mapped=apply_mappings(g,registry['mappings'],narrative);_write_json(reportout/'canonicalized_graph.json',mapped)
                        refinedfile=reportout/'stage4'/'refined_graph.json'
                        if not refinedfile.exists(): refine_graph(mapped,narrative,client,ROOT,reportout/'stage4',canonical_registry=registry)
                        statuses.setdefault('reports',{})[f'{arm}/{rid}']='completed'
                    except Exception as exc:
                        statuses.setdefault('reports',{})[f'{arm}/{rid}']={'status':'failed','error':type(exc).__name__,'detail':str(exc)}
                        if is_systemic_failure(exc):stop=str(exc);raise
            except Exception as exc:
                statuses[arm]={'status':'failed','error':type(exc).__name__,'detail':str(exc)}
                if is_systemic_failure(exc):stop=str(exc);raise
    finally:
        _write_json(out/'run_status.json',{'status':'stopped' if stop else 'completed','stages':statuses,'systemic_blocker':stop,'budget':budget.snapshot(),'human_review_status':'pending','semantic_validation_claim':False})
    print(out)
if __name__=='__main__':main()
