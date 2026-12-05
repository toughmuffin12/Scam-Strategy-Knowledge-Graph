"""Pilot A: Stage 1 only. Default mode is offline dry-run; execution is approval gated."""
from __future__ import annotations
import argparse,csv,hashlib,json,pathlib,sys,datetime,math
ROOT=pathlib.Path(__file__).resolve().parents[2];sys.path.insert(0,str(ROOT/'src'))
from sskg_construction.pilot_control import freeze_run_manifest,verify_approval,estimate_cost,is_systemic_failure
from sskg_construction.llm_client import ChatCompletionsClient,BudgetGuard,LLMCallError
from sskg_construction.pipeline import run_stage1,_write_json
from sskg_construction.schema_io import provider_strict_schema,validator_for

PREFLIGHT_CALLS=(
    ('joint','stage1_joint','joint_output.schema.json','sskg_joint_extraction_v1'),
    ('two_pass','stage1_pass1','pass1_output.schema.json','sskg_pass1_v1'),
    ('two_pass','stage1_pass2','pass2_output.schema.json','sskg_pass2_v1'),
)

def load_inputs(source,manifest_path,metadata_path):
    meta=json.loads(metadata_path.read_text(encoding='utf-8')); raw=source.read_bytes()
    if hashlib.sha256(raw).hexdigest()!=meta['source_sha256']:raise ValueError('sample_source_hash_mismatch')
    if hashlib.sha256(manifest_path.read_bytes()).hexdigest()!=meta['manifest_sha256']:raise ValueError('manifest_bytes_hash_mismatch')
    rows=list(csv.DictReader(manifest_path.open(encoding='utf-8-sig',newline=''))); ids=[r['report_id'] for r in rows]
    if len(ids)!=10 or len(set(ids))!=10:raise ValueError('manifest_ids_invalid')
    narratives={}; locations={rid:[] for rid in ids}
    for line_no,line in enumerate(raw.decode('utf-8').splitlines(),1):
        if not line.strip():continue
        x=json.loads(line); rid=str(x['scam_id'])
        if rid in ids:locations[rid].append((line_no,x['narrative']))
    if any(len(v)!=1 for v in locations.values()):raise ValueError('selected_report_id_not_unique_in_source')
    for row in rows:
        rid=row['report_id']; line_no,narrative=locations[rid][0]; expected=f"{source.name}:{line_no}"
        if row.get('source_row_key')!=expected:raise ValueError('source_row_key_mismatch:'+rid)
        if hashlib.sha256(narrative.encode('utf-8')).hexdigest()!=row['narrative_sha256']:raise ValueError('narrative_hash_mismatch:'+rid)
        narratives[rid]=narrative
    return meta,rows,narratives

def inspect_actual_schema_calls(output_root, report_id, config):
    """Verify the first sample's real extraction calls against all three schemas."""
    checks=[]
    for arm,call_name,schema_file,schema_name in PREFLIGHT_CALLS:
        call_dir=pathlib.Path(output_root)/arm/report_id/call_name
        request_path=call_dir/'request.json';raw_path=call_dir/'raw_model_response.txt';parsed_path=call_dir/'parsed.json';ledger_path=call_dir/'request_ledger.jsonl'
        check={'arm':arm,'call':call_name,'schema_file':schema_file,'schema_name':schema_name,'passed':False}
        if not all(p.exists() for p in (request_path,raw_path,parsed_path,ledger_path)):
            check['reason']='required_request_response_parse_or_ledger_missing';checks.append(check);continue
        request=json.loads(request_path.read_text(encoding='utf-8'))
        parsed=json.loads(parsed_path.read_text(encoding='utf-8'))
        ledger=[json.loads(x) for x in ledger_path.read_text(encoding='utf-8').splitlines() if x.strip()]
        good=[x for x in ledger if x.get('status')=='response_received' and x.get('response_sha256')]
        response_format=request.get('response_format',{});js=response_format.get('json_schema',{})
        response_schema=js.get('schema')
        authoritative=provider_strict_schema(ROOT/'schemas',schema_file)
        errors=list(validator_for(ROOT/'schemas',schema_file).iter_errors(parsed))
        returned_models={str(x.get('returned_model') or '') for x in good}
        conditions={
            'requested_model_matches':request.get('model')==config['model_candidate'],
            'schema_name_matches':js.get('name')==schema_name,
            'strict_schema_mode':response_format.get('type')=='json_schema' and js.get('strict') is True,
            'authoritative_compiled_schema_matches':response_schema==authoritative,
            'generation_parameters_match_frozen_config':request.get('max_completion_tokens')==config['max_completion_tokens'] and request.get('reasoning_effort')==config['reasoning_effort'] and 'max_tokens' not in request and 'temperature' not in request and 'top_p' not in request,
            'parsed_output_validates':not errors,
            'raw_response_is_json':True,
            'successful_response_ledger_present':bool(good),
            'returned_model_matches_requested_family':bool(returned_models) and all(m==config['model_candidate'] or m.startswith(config['model_candidate']+'-') for m in returned_models),
        }
        try:
            raw=json.loads(raw_path.read_text(encoding='utf-8'))
            conditions['raw_response_is_json']=isinstance(raw,dict)
        except Exception:
            conditions['raw_response_is_json']=False
        check.update({'conditions':conditions,'schema_sha256':hashlib.sha256(json.dumps(authoritative,sort_keys=True,separators=(',',':')).encode()).hexdigest(),
                      'request_sha256':hashlib.sha256(request_path.read_bytes()).hexdigest(),
                      'raw_response_sha256':hashlib.sha256(raw_path.read_bytes()).hexdigest(),
                      'returned_model_identifiers':sorted(returned_models),
                      'request_parameters':{k:request.get(k) for k in ('max_completion_tokens','max_tokens','reasoning_effort','temperature','top_p') if k in request},
                      'validation_errors':[e.message for e in errors[:5]]})
        check['passed']=all(conditions.values())
        checks.append(check)
    return {'version':'pilot_a_actual_schema_preflight_v1','report_id':report_id,'requested_model':config['model_candidate'],
            'schema_checks':checks,'passed':len(checks)==3 and all(x['passed'] for x in checks),
            'reused_as_experiment_outputs':True,'api_call_count_is_included_in_pilot_plan':True}

def save_checkpoint(path, status, rows, state, budget, systemic=None):
    _write_json(path,{'status':status,'reports':state,'systemic_blocker':systemic,'budget':budget.snapshot(),
        'report_denominator':len(rows),'human_review_status':'pending','semantic_validation_claim':False,
        'updated_utc':datetime.datetime.now(datetime.timezone.utc).isoformat()})

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--source',type=pathlib.Path,required=True);ap.add_argument('--manifest',type=pathlib.Path,default=ROOT/'experiments/pilot_001/manifest.csv');ap.add_argument('--metadata',type=pathlib.Path,default=ROOT/'experiments/pilot_001/selection_metadata.json');ap.add_argument('--config',type=pathlib.Path,default=ROOT/'experiments/pilot_001/pilot_a_config.json');ap.add_argument('--approval',type=pathlib.Path);ap.add_argument('--execute',action='store_true'); args=ap.parse_args()
    config=json.loads(args.config.read_text(encoding='utf-8')); ref=ROOT/config['reference_file']; meta,rows,narratives=load_inputs(args.source,args.manifest,args.metadata)
    frozen_path=ROOT/'experiments/pilot_001/frozen_pilot_a_run_manifest.json'
    frozen=freeze_run_manifest(ROOT,args.source,args.manifest,args.metadata,args.config,ref,frozen_path)
    estimate=estimate_cost(config,config['planning_estimates'])
    if not args.execute:
        print(json.dumps({'mode':'dry_run_no_api_calls','pilot':'A','ids':[r['report_id'] for r in rows],'source_sha256':frozen['source_sha256'],'manifest_sha256':frozen['manifest_sha256'],'reference_sha256':frozen['reference_sha256'],'run_manifest_sha256':frozen['frozen_run_manifest_sha256'],'model_candidate':config['model_candidate'],'estimate':estimate,'maximum_request_attempts':config['planned_max_request_attempts_including_retries'],'proposed_spending_cap_usd':config['proposed_spending_cap_usd'],'provider_availability':'account-specific availability is not verified','api_calls':0},indent=2));return
    if not args.approval:raise SystemExit('--execute requires --approval')
    approval=verify_approval(args.approval,frozen,ref,[r['report_id'] for r in rows],narratives)
    out=ROOT/'outputs'/('pilot_A_'+frozen['frozen_run_manifest_sha256'][:16]);out.mkdir(parents=True,exist_ok=True)
    budget=BudgetGuard(float(approval['max_spend_usd']),approval['max_request_attempts'],config['prices_usd_per_million_tokens']['input'],config['prices_usd_per_million_tokens']['output'],out/'budget_state.json')
    if budget.unknown_attempts:
        _write_json(out/'run_status.json',{'status':'stopped_unknown_prior_request','budget':budget.snapshot(),'human_review_status':'pending'})
        raise SystemExit('Unresolved prior request has unknown outcome; automatic restart is blocked.')
    _write_json(out/'run_manifest.json',frozen);_write_json(out/'approved_config.json',config)
    _write_json(out/'approval_record.json',{'approval_file_sha256':hashlib.sha256(args.approval.read_bytes()).hexdigest(),'approved_model':approval['model'],'max_spend_usd':approval['max_spend_usd'],'max_request_attempts':approval['max_request_attempts'],'approval_time_local_recorded_by_researcher':approval.get('approval_time'),'provider_preflight_plan':approval['provider_preflight_plan']})
    if not __import__('os').environ.get('OPENAI_API_KEY'):
        save_checkpoint(out/'run_status.json','stopped_credentials_missing',rows,{},budget,{'failure':'OPENAI_API_KEY is not set; no API request was sent'})
        raise SystemExit('OPENAI_API_KEY is missing; no API request was sent and no credential was printed.')
    timeout=config['timeouts_seconds'];client=ChatCompletionsClient(model=config['model_candidate'],max_completion_tokens=config['max_completion_tokens'],reasoning_effort=config['reasoning_effort'],timeout=timeout,max_attempts=config['max_attempts'],budget_guard=budget)
    state={r['report_id']:{'status':'pending','joint':'pending','two_pass':'pending'} for r in rows}; systemic=None
    status_file=out/'run_status.json'
    save_checkpoint(status_file,'prepared_pending',rows,state,budget)
    try:
        first_id=rows[0]['report_id']
        for i,row in enumerate(rows):
            rid=row['report_id']
            for arm in ('joint','two_pass'):
                try:
                    graph=run_stage1(rid,narratives[rid],client,ROOT,out,arm)
                    stage_status=json.loads((out/arm/rid/'stage1_status.json').read_text(encoding='utf-8'))
                    state[rid][arm]=graph.get('status','failed');state[rid]['status']='complete' if all(state[rid][a]=='complete' for a in ('joint','two_pass')) else 'in_progress'
                    reason=str(stage_status.get('reason',''))
                    if rid==first_id:
                        partial_preflight=inspect_actual_schema_calls(out,rid,config)
                        _write_json(out/'provider_preflight_progress.json',partial_preflight)
                        # The two-pass call group can only be complete after pass 1 and pass 2.
                        required=[x for x in partial_preflight['schema_checks'] if (x['arm'],x['call']) in ([(a,b) for a,b,_,_ in PREFLIGHT_CALLS[:1]] if arm=='joint' else [(a,b) for a,b,_,_ in PREFLIGHT_CALLS[1:]])]
                        if any(not x['passed'] for x in required):
                            systemic={'report_id':rid,'arm':arm,'failure':'actual_extraction_schema_preflight_failed','preflight':partial_preflight}
                            save_checkpoint(status_file,'stopped_provider_preflight_failed',rows,state,budget,systemic)
                            raise RuntimeError('provider_preflight_failed')
                        if arm=='two_pass':
                            if not partial_preflight['passed']:
                                systemic={'report_id':rid,'arm':arm,'failure':'actual_extraction_schema_preflight_incomplete','preflight':partial_preflight}
                                save_checkpoint(status_file,'stopped_provider_preflight_failed',rows,state,budget,systemic)
                                raise RuntimeError('provider_preflight_failed')
                            partial_preflight.update({'config_sha256':frozen['config_sha256'],'run_manifest_sha256':frozen['frozen_run_manifest_sha256'],
                                'completed_utc':datetime.datetime.now(datetime.timezone.utc).isoformat(),'raw_model_responses_preserved':True})
                            _write_json(out/'provider_preflight_record.json',partial_preflight)
                    if is_systemic_failure(reason):
                        systemic={'report_id':rid,'arm':arm,'failure':stage_status};save_checkpoint(status_file,'stopped_systemic_failure',rows,state,budget,systemic);raise RuntimeError('systemic_blocker')
                    save_checkpoint(status_file,'running',rows,state,budget)
                except Exception as exc:
                    if state[rid][arm]=='pending':state[rid][arm]={'status':'failed','error_type':type(exc).__name__,'detail':str(exc)}
                    state[rid]['status']='failed_or_partial'
                    if systemic or str(exc) in {'provider_preflight_failed','systemic_blocker'}:
                        raise
                    if isinstance(exc,LLMCallError) and exc.status.startswith('approved_'):
                        systemic={'report_id':rid,'arm':arm,'failure':exc.status};save_checkpoint(status_file,'stopped_budget_limit',rows,state,budget,systemic);raise
                    save_checkpoint(status_file,'running',rows,state,budget)
        save_checkpoint(status_file,'completed',rows,state,budget)
    except Exception as exc:
        systemic=systemic or {'failure_type':type(exc).__name__,'detail':str(exc)}
        raise
    finally:
        if not status_file.exists() or json.loads(status_file.read_text(encoding='utf-8')).get('status') in {'running'}:
            save_checkpoint(status_file,'stopped' if systemic else 'completed',rows,state,budget,systemic)
    print(out)
if __name__=='__main__':main()
