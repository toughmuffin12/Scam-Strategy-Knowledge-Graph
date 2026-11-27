from __future__ import annotations
import hashlib,json,os,pathlib,time
from datetime import datetime,timezone
from typing import Any,Callable
import httpx
import jsonschema
from request_contract_v4 import build_request,serialized_request_bytes,parse_model_content,RequestContractError,ResponseFormatError,load_schema
from registry_v2 import ReportRegistryV2,validate_stage_schema,initial_stage_passed,export_graph

class ArtifactWriteError(IOError): pass
class PipelineRunError(RuntimeError): pass

def _write_exclusive(path:pathlib.Path,data:bytes):
    path.parent.mkdir(parents=True,exist_ok=True)
    try:
        with open(path,'xb') as f: f.write(data);f.flush();os.fsync(f.fileno())
    except Exception as exc: raise ArtifactWriteError(f'artifact_write_failed:{path.name}:{type(exc).__name__}') from exc

def _write_json_exclusive(path:pathlib.Path,obj:Any):
    _write_exclusive(path,json.dumps(obj,ensure_ascii=False,indent=2).encode('utf-8'))

def _append_jsonl(path:pathlib.Path,obj:Any):
    path.parent.mkdir(parents=True,exist_ok=True)
    with open(path,'a',encoding='utf-8',newline='\n') as f: f.write(json.dumps(obj,ensure_ascii=False)+'\n');f.flush();os.fsync(f.fileno())

def write_preflight(path:pathlib.Path):
    path.parent.mkdir(parents=True,exist_ok=True); test=path/'w.tmp'
    _write_exclusive(test,b'eventrag-v4-preflight')
    if test.read_bytes()!=b'eventrag-v4-preflight': raise ArtifactWriteError('filesystem_preflight_readback_failed')
    test.unlink()
    if len(str((path/'request.json').resolve()))>=260: raise ArtifactWriteError('request_path_too_long')

def _durable_json(path:pathlib.Path,obj:Any):
    data=json.dumps(obj,ensure_ascii=False,indent=2).encode('utf-8')
    with open(path,'w',encoding='utf-8') as f:f.write(data.decode('utf-8'));f.flush();os.fsync(f.fileno())

def run_stage(*,report_id:str,narrative:str,stage:str,out_dir:pathlib.Path,schema_path:pathlib.Path,
              prompt_path:pathlib.Path,model:str,max_tokens:int,api_call:Callable,
              registry:ReportRegistryV2,request_ledger:pathlib.Path,retry_statuses=(429,500,502,503,504),
              max_attempts:int=2,timeout:dict[str,float]|None=None,write_fn:Callable=_write_exclusive,
              visible_registry_ids:set[str]|None=None)->dict[str,Any]:
    """Real runner from request construction through strict parse, registry and graph export."""
    # Conceptual expansion is intentionally not a narrative-grounded graph stage.
    # Reject unsupported stages before touching the filesystem or invoking the provider.
    if stage not in {'initial', 'gleaning'}:
        raise PipelineRunError(f'unsupported_graph_mutation_stage:{stage}')
    stage_dir=out_dir
    stage_dir.mkdir(parents=True,exist_ok=True)
    if any(stage_dir.iterdir()): raise PipelineRunError('stage_output_directory_not_empty')
    write_preflight(stage_dir)
    schema=load_schema(schema_path)
    base_prompt=prompt_path.read_text(encoding='utf-8-sig')
    context=registry.snapshot() if stage=='gleaning' else None
    req=build_request(narrative,base_prompt,schema,model=model,max_tokens=max_tokens,stage=stage,registry_context=context)
    req_bytes=serialized_request_bytes(req,schema)
    write_fn(stage_dir/'request.json',req_bytes)
    if (stage_dir/'request.json').read_bytes()!=req_bytes: raise ArtifactWriteError('request_readback_mismatch')
    _durable_json(stage_dir/'request_meta.json',{'stage':stage,'report_id':str(report_id),'request_sha256':hashlib.sha256(req_bytes).hexdigest(),'schema_sha256':hashlib.sha256(json.dumps(schema,sort_keys=True,separators=(',',':')).encode()).hexdigest(),'model':model,'max_tokens':max_tokens,'temperature':'omitted','top_p':'omitted','response_format':'omitted','timeout_seconds':timeout or {'connect':10,'read':180,'write':60,'pool':60},'max_attempts':max_attempts,'visible_registry_ids':sorted(visible_registry_ids or [])})
    timeout=timeout or {'connect':10,'read':180,'write':60,'pool':60}
    http_timeout=httpx.Timeout(connect=timeout['connect'],read=timeout['read'],write=timeout['write'],pool=timeout['pool'])
    last_result=None
    for attempt in range(1,max_attempts+1):
        started=time.monotonic(); ts=datetime.now(timezone.utc).isoformat()
        try:
            response=api_call(req_bytes,http_timeout)
            raw=response.content
            raw_path=stage_dir/f'attempt_{attempt:02d}_response.bin'
            try: write_fn(raw_path,raw)
            except Exception as exc:
                row={'timestamp_utc':ts,'report_id':str(report_id),'stage':stage,'attempt':attempt,'request_sha256':hashlib.sha256(req_bytes).hexdigest(),'status':'raw_response_write_failed_usage_unknown','exception_type':type(exc).__name__,'runtime_seconds':time.monotonic()-started}
                _append_jsonl(request_ledger,row)
                _durable_json(stage_dir/'failure.json',row)
                raise
            status=response.status_code
            if status in retry_statuses and attempt<max_attempts:
                row={'timestamp_utc':ts,'report_id':str(report_id),'stage':stage,'attempt':attempt,'http_status':status,'request_sha256':hashlib.sha256(req_bytes).hexdigest(),'response_sha256':hashlib.sha256(raw).hexdigest(),'status':'retryable_http_status','runtime_seconds':time.monotonic()-started,'usage':None}
                _append_jsonl(request_ledger,row);last_result=row;time.sleep(min(2**(attempt-1),4));continue
            if not 200<=status<300:
                row={'timestamp_utc':ts,'report_id':str(report_id),'stage':stage,'attempt':attempt,'http_status':status,'response_sha256':hashlib.sha256(raw).hexdigest(),'status':'http_failure','usage':None,'runtime_seconds':time.monotonic()-started}
                _append_jsonl(request_ledger,row);_durable_json(stage_dir/'failure.json',row);return {'status':'failed','failure':'http_status','stage_result':row}
            try: envelope=json.loads(raw)
            except json.JSONDecodeError as exc:
                row={'timestamp_utc':ts,'report_id':str(report_id),'stage':stage,'attempt':attempt,'http_status':status,'response_sha256':hashlib.sha256(raw).hexdigest(),'status':'api_envelope_invalid_json','exception_type':type(exc).__name__,'usage':'unknown','runtime_seconds':time.monotonic()-started}
                _append_jsonl(request_ledger,row);_durable_json(stage_dir/'failure.json',row);return {'status':'failed','failure':'api_envelope_invalid_json','stage_result':row}
            content=envelope.get('choices',[{}])[0].get('message',{}).get('content')
            if content is None:
                row={'timestamp_utc':ts,'report_id':str(report_id),'stage':stage,'attempt':attempt,'http_status':status,'response_sha256':hashlib.sha256(raw).hexdigest(),'status':'missing_message_content','usage':envelope.get('usage'),'runtime_seconds':time.monotonic()-started}
                _append_jsonl(request_ledger,row);_durable_json(stage_dir/'failure.json',row);return {'status':'failed','failure':'missing_message_content','stage_result':row}
            content_bytes=content.encode('utf-8')
            write_fn(stage_dir/'raw_model_response.txt',content_bytes)
            try: payload,normalization=parse_model_content(content)
            except ResponseFormatError as exc:
                row={'timestamp_utc':ts,'report_id':str(report_id),'stage':stage,'attempt':attempt,'http_status':status,'returned_model':envelope.get('model'),'response_sha256':hashlib.sha256(raw).hexdigest(),'status':'response_content_parse_failed','reason':str(exc),'usage':envelope.get('usage'),'runtime_seconds':time.monotonic()-started}
                _append_jsonl(request_ledger,row);_durable_json(stage_dir/'normalization.json',{'normalization':'none','failure':str(exc),'raw_content_sha256':hashlib.sha256(content_bytes).hexdigest()});_durable_json(stage_dir/'failure.json',row);return {'status':'failed','failure':'response_content_parse_failed','stage_result':row}
            schema_errors=validate_stage_schema(payload,stage,{'initial':schema,'gleaning':schema})
            _durable_json(stage_dir/'parsed_payload.json',payload)
            _durable_json(stage_dir/'normalization.json',normalization)
            if schema_errors:
                # Fail closed: schema-invalid semantics must not be registered as graph assertions.
                rejection={'stage':stage,'reason':'stage_schema_validation_failed','schema_errors':schema_errors,'raw_payload':payload}
                _durable_json(stage_dir/'schema_rejection_audit.json',rejection)
                mapping={'rejections_added':0,'accepted_graph_node_ids':[],'accepted_graph_edge_ids':[],
                         'local_to_stable_id':{},'relation_resolution':[]}
                graph,graph_rejects=registry.build_graph()
                stage_result={'timestamp_utc':ts,'report_id':str(report_id),'stage':stage,'attempt':attempt,'http_status':status,
                    'requested_model':model,'returned_model':envelope.get('model'),'finish_reason':envelope.get('choices',[{}])[0].get('finish_reason'),
                    'usage':envelope.get('usage'),'runtime_seconds':time.monotonic()-started,
                    'request_sha256':hashlib.sha256(req_bytes).hexdigest(),'response_sha256':hashlib.sha256(raw).hexdigest(),
                    'normalization':normalization['normalization'],'schema_errors':schema_errors,'schema_error_count':len(schema_errors),
                    'registry_rejections_added':0,'accepted_node_count':0,'accepted_edge_count':0,'local_to_stable_id':{},
                    'relation_resolution':[],'graph_node_count':graph.number_of_nodes(),'graph_edge_count':graph.number_of_edges(),
                    'graph_rejects':graph_rejects,'status':'schema_failed'}
                _durable_json(stage_dir/'stage_result.json',stage_result)
                _durable_json(stage_dir/'registry_snapshot.json',registry.snapshot())
                _durable_json(stage_dir/'rejection_audit.json',registry.rejection_audit)
                _durable_json(stage_dir/'stage_mappings.json',registry.stage_mappings)
                _durable_json(stage_dir/'graph.json',export_graph(graph))
                _append_jsonl(request_ledger,stage_result)
                return {'status':'failed','failure':'stage_schema_validation_failed','payload':payload,
                        'schema_errors':schema_errors,'mapping':mapping,'stage_result':stage_result,'graph':graph}
            mapping=registry.accept_stage(stage,payload,visible_registry_ids=visible_registry_ids)
            graph,graph_rejects=registry.build_graph()
            stage_result={'timestamp_utc':ts,'report_id':str(report_id),'stage':stage,'attempt':attempt,'http_status':status,'requested_model':model,'returned_model':envelope.get('model'),'finish_reason':envelope.get('choices',[{}])[0].get('finish_reason'),'usage':envelope.get('usage'),'runtime_seconds':time.monotonic()-started,'request_sha256':hashlib.sha256(req_bytes).hexdigest(),'response_sha256':hashlib.sha256(raw).hexdigest(),'normalization':normalization['normalization'],'schema_errors':schema_errors,'schema_error_count':len(schema_errors),'registry_rejections_added':mapping['rejections_added'],'accepted_node_count':len(mapping['accepted_graph_node_ids']),'accepted_edge_count':len(mapping['accepted_graph_edge_ids']),'local_to_stable_id':mapping['local_to_stable_id'],'relation_resolution':mapping['relation_resolution'],'graph_node_count':graph.number_of_nodes(),'graph_edge_count':graph.number_of_edges(),'graph_rejects':graph_rejects,'status':'completed'}
            _durable_json(stage_dir/'stage_result.json',stage_result)
            _durable_json(stage_dir/'registry_snapshot.json',registry.snapshot())
            _durable_json(stage_dir/'rejection_audit.json',registry.rejection_audit)
            _durable_json(stage_dir/'stage_mappings.json',registry.stage_mappings)
            _durable_json(stage_dir/'graph.json',export_graph(graph))
            _append_jsonl(request_ledger,stage_result)
            return {'status':'completed','payload':payload,'schema_errors':schema_errors,'mapping':mapping,'stage_result':stage_result,'graph':graph}
        except ArtifactWriteError:
            raise
        except (httpx.ConnectTimeout,httpx.ConnectError) as exc:
            row={'timestamp_utc':ts,'report_id':str(report_id),'stage':stage,'attempt':attempt,'request_sha256':hashlib.sha256(req_bytes).hexdigest(),'status':'connect_failure','exception_type':type(exc).__name__,'usage':'unknown','runtime_seconds':time.monotonic()-started}
            _append_jsonl(request_ledger,row)
            if attempt<max_attempts: time.sleep(min(2**(attempt-1),4));continue
            _durable_json(stage_dir/'failure.json',row);return {'status':'failed','failure':'connect_failure','stage_result':row}
    return {'status':'failed','failure':'attempts_exhausted','stage_result':last_result}

def run_gleaning_if_allowed(*,initial_result:dict[str,Any],registry:ReportRegistryV2,kwargs:dict[str,Any])->dict[str,Any]:
    s=initial_result.get('stage_result',{})
    gate={'schema_errors':s.get('schema_error_count',0),'quote_errors':sum('evidence_' in r.get('reason','') for r in registry.rejection_audit),'rejection_count':s.get('registry_rejections_added',0),'parsed':initial_result.get('status')=='completed'}
    if not initial_stage_passed(gate): return {'status':'skipped','reason':'initial_stage_gate_failed','gate':gate}
    return run_stage(stage='gleaning',registry=registry,**kwargs)
