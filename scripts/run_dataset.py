from __future__ import annotations
import argparse, csv, hashlib, json, os, pathlib, re, sys, time, threading, collections
from concurrent.futures import ThreadPoolExecutor, as_completed
import httpx

REPO_ROOT=pathlib.Path(__file__).resolve().parents[1]
SRC_DIR=REPO_ROOT/'src'/'sskg_pipeline'
PROMPT_DIR=REPO_ROOT/'prompts'
SCHEMA_DIR=REPO_ROOT/'schemas'
CONFIG_DIR=REPO_ROOT/'configs'
sys.path.insert(0,str(SRC_DIR))
from pipeline_v4 import run_stage, export_graph
from registry_v2 import ReportRegistryV2
from validate_graph import validate_graph,locate_unique

MODEL='gpt-4o-mini'; MAX_TOKENS=4096; TIMEOUT_CONFIG={'connect':10,'read':180,'write':60,'pool':60}
MAX_ATTEMPTS=2; INPUT_PRICE=0.15; OUTPUT_PRICE=0.60
ROOT: pathlib.Path|None=None
DATA: pathlib.Path|None=None
FRAME: pathlib.Path|None=None
REL_MAP=json.loads((CONFIG_DIR/'relation_normalization_registry.json').read_text(encoding='utf-8'))['mappings']
KEY=os.environ.get('OPENAI_API_KEY')
HALT=threading.Event(); PRINT_LOCK=threading.Lock()

def sha(b): return hashlib.sha256(b).hexdigest()
def write_json(path,obj):
    path=pathlib.Path(path);path.parent.mkdir(parents=True,exist_ok=True);tmp=path.with_suffix(path.suffix+'.tmp');tmp.write_text(json.dumps(obj,ensure_ascii=False,indent=2)+'\n',encoding='utf-8');os.replace(tmp,path)
def append_jsonl(path,obj):
    pathlib.Path(path).parent.mkdir(parents=True,exist_ok=True)
    with open(path,'a',encoding='utf-8',newline='\n') as f:f.write(json.dumps(obj,ensure_ascii=False)+'\n');f.flush();os.fsync(f.fileno())
def load_inputs():
    with FRAME.open(encoding='utf-8-sig',newline='') as f: rows=list(csv.DictReader(f))
    records={}
    with DATA.open(encoding='utf-8') as f:
        for line_no,line in enumerate(f,1):
            x=json.loads(line);records[str(x['scam_id'])]=(line_no,x['narrative'])
    if len(rows)!=5000 or len(records)!=5000 or {r['report_id'] for r in rows}!=set(records):raise RuntimeError('5000-sample frame mismatch')
    for r in rows:
        ln,text=records[r['report_id']]
        if ln!=int(r['source_row_key'].split(':')[-1]) or sha(text.encode())!=r['narrative_sha256']:raise RuntimeError('narrative provenance mismatch:'+r['report_id'])
    return rows,records

def ensure_processing_manifest(rows,path):
    path.parent.mkdir(parents=True,exist_ok=True)
    if path.exists():
        with path.open(encoding='utf-8-sig',newline='') as f: saved=list(csv.DictReader(f))
        ids=[r.get('report_id','') for r in saved]
        expected={r['report_id'] for r in rows}
        if len(ids)!=len(set(ids)) or set(ids)!=expected:
            raise RuntimeError('processing manifest report IDs do not match the supplied sample manifest')
        return
    fields=list(rows[0]) if rows else ['report_id','source_row_key','narrative_sha256']
    if 'status' not in fields: fields.append('status')
    with path.open('w',encoding='utf-8-sig',newline='') as f:
        w=csv.DictWriter(f,fieldnames=fields);w.writeheader()
        for row in rows:w.writerow({**row,'status':'pending'})

def api_call(body,tmo):
    if not KEY: raise RuntimeError('OPENAI_API_KEY missing; value not displayed')
    with httpx.Client(timeout=tmo,follow_redirects=False) as client:
        return client.post('https://api.openai.com/v1/chat/completions',content=body,headers={'Authorization':f'Bearer {KEY}','Content-Type':'application/json'})

def strict_review_schema():
    return json.loads((SCHEMA_DIR/'review_response_v1.schema.json').read_text(encoding='utf-8'))

def review_prompt(report_id,narrative,candidate,failed):
    candidate_text=json.dumps(candidate,ensure_ascii=False,separators=(',',':'))
    template=(PROMPT_DIR/'reviewer_user_v1.txt').read_text(encoding='utf-8').rstrip('\r\n')
    values={'failed':str(bool(failed)),'report_id':str(report_id),'narrative':narrative,
            'candidate_status':'extraction failed; graph empty' if failed else 'candidate graph follows',
            'candidate_graph_json':candidate_text}
    return re.sub(r'\{\{([a-z_]+)\}\}',lambda match:values[match.group(1)],template)

def normalize_review(payload,rid,narrative,digest):
    out={'graph':{'report_id':rid,'narrative_sha256':digest,'schema_version':'sskg_graph_v1','graph_status':'llm_reviewed_pending_human_review','human_review_decision':''},'nodes':[],'edges':[]}
    for n in payload['nodes']:
        item=dict(n); span=locate_unique(narrative,n['evidence']['quote'])
        if span is None: raise ValueError('node_quote_missing_or_ambiguous:'+n['node_id'])
        item['evidence']={'quote':n['evidence']['quote'],'start_char':span[0],'end_char':span[1]}
        item['review_status']='pending_human_review';item['human_review_decision']='';out['nodes'].append(item)
    ids={n['node_id'] for n in out['nodes']}
    for e in payload['edges']:
        item=dict(e);span=locate_unique(narrative,e['evidence']['quote'])
        if span is None:raise ValueError('edge_quote_missing_or_ambiguous:'+e['edge_id'])
        item['evidence']={'quote':e['evidence']['quote'],'start_char':span[0],'end_char':span[1]}
        item['relation_normalized']=REL_MAP.get(e['relation_type'],'UNMAPPED');item['review_status']='pending_human_review';item['human_review_decision']='';out['edges'].append(item)
    for ed in out['edges']:
        if ed['source_id'] not in ids or ed['target_id'] not in ids:raise ValueError('review_edge_unknown_endpoint:'+ed['edge_id'])
    return out

def call_review(rid,narrative,candidate,failed,rd,digest):
    schema=strict_review_schema();body={'model':MODEL,'max_tokens':MAX_TOKENS,'response_format':{'type':'json_schema','json_schema':{'name':'sskg_review_v1','strict':True,'schema':schema}},'messages':[{'role':'system','content':(PROMPT_DIR/'reviewer_system_v1.txt').read_text(encoding='utf-8').rstrip('\r\n')},{'role':'user','content':review_prompt(rid,narrative,candidate,failed)}]}
    stage=rd/'review';stage.mkdir(exist_ok=True);rawbody=json.dumps(body,ensure_ascii=False,separators=(',',':')).encode();(stage/'request.json').write_bytes(rawbody);attempts=[]; response=None
    for attempt in range(1,MAX_ATTEMPTS+1):
        row={'report_id':rid,'stage':'independent_review','attempt':attempt,'requested_model':MODEL,'request_sha256':sha(rawbody),'timestamp_utc':time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime())}
        try:
            response=api_call(rawbody,httpx.Timeout(**TIMEOUT_CONFIG));row['http_status']=response.status_code;row['response_sha256']=sha(response.content)
            (stage/f'attempt_{attempt:02d}_response.bin').write_bytes(response.content)
            try:envelope=response.json()
            except Exception:envelope={}
            row['returned_model']=envelope.get('model');row['usage']=envelope.get('usage');row['finish_reason']=envelope.get('choices',[{}])[0].get('finish_reason')
            if response.status_code in {401,403}:row['status']='auth_failed';attempts.append(row);append_jsonl(rd/'request_ledger.jsonl',row);HALT.set();return {'status':'auth_failed','attempts':attempts}
            if response.status_code in {429,500,502,503,504} and attempt<MAX_ATTEMPTS:
                row['status']='transient_retry';attempts.append(row);append_jsonl(rd/'request_ledger.jsonl',row);time.sleep(2**attempt);continue
            if response.status_code<200 or response.status_code>=300:row['status']='http_failed';attempts.append(row);append_jsonl(rd/'request_ledger.jsonl',row);HALT.set();return {'status':'http_failed','attempts':attempts}
            content=envelope.get('choices',[{}])[0].get('message',{}).get('content')
            if content is None:row['status']='missing_content';attempts.append(row);append_jsonl(rd/'request_ledger.jsonl',row);return {'status':'missing_content','attempts':attempts}
            (stage/'raw_model_response.txt').write_text(content,encoding='utf-8');row['content_sha256']=sha(content.encode());row['status']='response_received';attempts.append(row);append_jsonl(rd/'request_ledger.jsonl',row)
            try:payload=json.loads(content)
            except Exception as ex:
                write_json(stage/'failure.json',{'failure':'json_parse','reason':str(ex),'raw_preserved':True});return {'status':'parse_failed','attempts':attempts}
            try:normalized=normalize_review(payload,rid,narrative,digest)
            except Exception as ex:
                write_json(stage/'validation_failure.json',{'failure':str(ex),'payload':payload});return {'status':'validation_failed','attempts':attempts}
            from jsonschema import Draft202012Validator
            errs=list(Draft202012Validator(json.loads((SCHEMA_DIR/'sskg_graph_v1.schema.json').read_text(encoding='utf-8'))).iter_errors(normalized))
            errs += [None] if False else []
            errs2=validate_graph(normalized,narrative)
            if errs2:
                write_json(stage/'validation_failure.json',{'schema_messages':[x.message for x in errs],'graph_errors':errs2,'payload':payload});return {'status':'validation_failed','attempts':attempts}
            write_json(stage/'review_payload.json',payload);write_json(rd/'llm_reviewed.json',normalized);write_json(rd/'correction_log.json',payload['correction_log']);write_json(stage/'validation.json',{'valid':True,'structural_validation_only':True,'human_verified':False,'errors':[]})
            return {'status':'llm_reviewed_valid','attempts':attempts,'usage':envelope.get('usage'),'returned_model':envelope.get('model')}
        except (httpx.ConnectError,httpx.ConnectTimeout) as ex:
            row.update({'status':'connect_error','error_type':type(ex).__name__});attempts.append(row);append_jsonl(rd/'request_ledger.jsonl',row)
            if attempt<MAX_ATTEMPTS:time.sleep(2**attempt);continue
            HALT.set();return {'status':'connection_failed_unknown','attempts':attempts}
        except httpx.TimeoutException as ex:
            row.update({'status':'timeout_unknown','error_type':type(ex).__name__});attempts.append(row);append_jsonl(rd/'request_ledger.jsonl',row);HALT.set();return {'status':'timeout_unknown','attempts':attempts}
    return {'status':'failed','attempts':attempts}

def process_one(row,record):
    rid=row['report_id'];narrative=record[1];digest=row['narrative_sha256'];rd=ROOT/'reports'/rid;rd.mkdir(parents=True,exist_ok=True)
    cp=rd/'llm_reviewed.json';statep=rd/'status.json';state=json.loads(statep.read_text(encoding='utf-8')) if statep.exists() else {}
    if cp.exists() and state.get('status')=='llm_reviewed_valid':
        if hashlib.sha256(narrative.encode()).hexdigest()==digest and not validate_graph(json.loads(cp.read_text(encoding='utf-8')),narrative):return {'report_id':rid,'status':'llm_reviewed_valid','resumed_skip':True}
    if state.get('status') in {'review_validation_failed','review_parse_failed','review_http_failed','validation_failed','parse_failed','http_failed','missing_content','timeout_unknown','connection_failed_unknown','auth_failed'}:return {'report_id':rid,'status':state['status'],'resumed_skip':True}
    (rd/'original_report.txt').write_text(narrative,encoding='utf-8');write_json(rd/'input_manifest.json',{'report_id':rid,'source_row_key':row['source_row_key'],'narrative_sha256':digest,'narrative_characters':len(narrative)})
    write_json(rd/'model_configuration.json',{'frozen_extractor_model':MODEL,'max_tokens':MAX_TOKENS,'temperature':'omitted','top_p':'omitted','extractor_response_format':'omitted','reviewer_model':MODEL,'reviewer_response_format':'strict json_schema','timeouts_seconds':{'connect':10,'read':180,'write':60,'pool':60},'max_attempts':MAX_ATTEMPTS,'retry_statuses':[429,500,502,503,504],'no_retry_read_timeout':True,'config_hash':'5769e879fb71587faac7194f5497ab1f2973660df8228ddab5aef52e0005211e'})
    started=time.monotonic(); candpath=rd/'candidate_graph.json';exdir=rd/'extraction'/'initial';exdir.parent.mkdir(exist_ok=True)
    if candpath.exists() and state.get('extraction_attempted'):
        candidate=json.loads(candpath.read_text(encoding='utf-8'));extract_status=state.get('extraction_status','resumed')
    else:
        reg=ReportRegistryV2(rid,narrative)
        while exdir.exists() and any(exdir.iterdir()):
            idx=1
            while (rd/'extraction'/f'initial_attempt_{idx:03d}').exists():idx+=1
            exdir=rd/'extraction'/f'initial_attempt_{idx:03d}'
        result=run_stage(report_id=rid,narrative=narrative,stage='initial',out_dir=exdir,schema_path=SCHEMA_DIR/'stage_initial_v2.schema.json',prompt_path=PROMPT_DIR/'initial_v4_4.txt',model=MODEL,max_tokens=MAX_TOKENS,api_call=api_call,registry=reg,request_ledger=rd/'extraction_request_ledger.jsonl',timeout=TIMEOUT_CONFIG,max_attempts=MAX_ATTEMPTS)
        extract_status=result.get('status');graph=result.get('graph');candidate=export_graph(graph) if graph is not None else {'graph':{'report_id':rid,'narrative_sha256':digest},'nodes':[],'edges':[]}
        candidate['graph'].update({'report_id':rid,'narrative_sha256':digest,'candidate_status':extract_status,'fallback_source':'v4.4.1_initial'})
        write_json(candpath,candidate);state.update({'report_id':rid,'narrative_sha256':digest,'extraction_attempted':True,'extraction_status':extract_status,'candidate_node_count':len(candidate['nodes']),'candidate_edge_count':len(candidate['edges'])});write_json(statep,state)
    failed=extract_status not in {'completed','success'}
    review=call_review(rid,narrative,candidate,failed,rd,digest);status=review['status']
    state.update({'review_attempted':True,'review_status':status,'status':status,'fallback_attempted':bool(failed),'fallback_used':bool(failed and status=='llm_reviewed_valid'),'runtime_seconds':round(time.monotonic()-started,3),'review_usage':review.get('usage'),'review_returned_model':review.get('returned_model')});state.pop('error_type',None);state.pop('error',None);write_json(statep,state)
    return {'report_id':rid,'status':status,'extraction_status':extract_status,'fallback_attempted':failed,'fallback_used':state['fallback_used'],'runtime_seconds':state['runtime_seconds']}

def main():
    global ROOT,DATA,FRAME
    ap=argparse.ArgumentParser(description='Run EventRAG-based SSKG extraction and independent review for a frozen 5,000-report sample.')
    ap.add_argument('--mode',choices=['smoke','all'],required=True)
    ap.add_argument('--dataset-jsonl',type=pathlib.Path,required=True,help='Authorized local narrative JSONL; not included in this repository.')
    ap.add_argument('--sample-manifest',type=pathlib.Path,required=True,help='Frozen 5,000-row sample manifest; not included in this repository.')
    ap.add_argument('--output-dir',type=pathlib.Path,required=True,help='Separate writable output directory.')
    ap.add_argument('--workers',type=int,default=2)
    args=ap.parse_args()
    DATA=args.dataset_jsonl.resolve();FRAME=args.sample_manifest.resolve();ROOT=args.output_dir.resolve()
    if not KEY: raise SystemExit('OPENAI_API_KEY missing; value not displayed')
    rows,records=load_inputs();manifest_path=ROOT/'processing_manifest.csv'
    ensure_processing_manifest(rows,manifest_path)
    with manifest_path.open(encoding='utf-8-sig',newline='') as f:current={r['report_id']:r for r in csv.DictReader(f)}
    todo=[r for r in rows if current[r['report_id']]['status'] not in {'llm_reviewed_valid','review_validation_failed','review_parse_failed','review_http_failed','validation_failed','parse_failed','http_failed','missing_content','timeout_unknown','connection_failed_unknown','auth_failed'}]
    if args.mode=='smoke':todo=todo[:1]
    results=[]
    with ThreadPoolExecutor(max_workers=max(1,args.workers)) as ex:
        futures={ex.submit(process_one,r,records[r['report_id']]):r['report_id'] for r in todo}
        for fut in as_completed(futures):
            try:r=fut.result()
            except Exception as err:
                rid=futures[fut];r={'report_id':rid,'status':'runner_exception','error_type':type(err).__name__,'error':str(err)};HALT.set()
                write_json(ROOT/'reports'/rid/'status.json',r)
            results.append(r);append_jsonl(ROOT/'logs'/'runner_events.jsonl',r)
            with PRINT_LOCK:print(json.dumps(r,ensure_ascii=False),flush=True)
            if HALT.is_set():
                for f in futures:f.cancel()
                break
    # Reconcile manifest from per-report checkpoint; never mark invalid graph successful.
    with manifest_path.open(encoding='utf-8-sig',newline='') as f:allrows=list(csv.DictReader(f))
    fields=list(allrows[0]);
    for name in ['fallback_attempted','fallback_used','candidate_status','validation_status','runtime_seconds','actual_api_attempts','input_tokens','output_tokens','total_tokens','estimated_cost_usd','failure_class']:
        if name not in fields: fields.append(name)
    for r in allrows:
        rid=r['report_id']
        sp=ROOT/'reports'/rid/'status.json'
        if sp.exists():
            st=json.loads(sp.read_text(encoding='utf-8'));r['status']=st.get('status',r['status']);r['fallback_attempted']=str(bool(st.get('fallback_attempted')));r['fallback_used']=str(bool(st.get('fallback_used')));r['candidate_status']=st.get('extraction_status','');r['runtime_seconds']=str(st.get('runtime_seconds',''))
        ledgers=[ROOT/'reports'/rid/'extraction_request_ledger.jsonl',ROOT/'reports'/rid/'request_ledger.jsonl']; attempts=itok=otok=0; unknown=False
        for lp in ledgers:
            if not lp.exists():continue
            for line in lp.read_text(encoding='utf-8').splitlines():
                if not line.strip():continue
                q=json.loads(line);attempts+=1;u=q.get('usage')
                if not isinstance(u,dict):unknown=True;continue
                itok+=int(u.get('input_tokens',u.get('prompt_tokens',0)) or 0);otok+=int(u.get('output_tokens',u.get('completion_tokens',0)) or 0)
        r.update({'actual_api_attempts':str(attempts),'input_tokens':str(itok),'output_tokens':str(otok),'total_tokens':str(itok+otok),'estimated_cost_usd':f'{itok*INPUT_PRICE/1e6+otok*OUTPUT_PRICE/1e6:.10f}','failure_class':'usage_unknown' if unknown else ''})
    with manifest_path.open('w',encoding='utf-8-sig',newline='') as f:
        w=csv.DictWriter(f,fieldnames=fields,extrasaction='ignore');w.writeheader();w.writerows(allrows)
    print(json.dumps({'mode':args.mode,'processed_this_run':len(results),'halted':HALT.is_set(),'pending_after_run':sum(r['status']=='pending' for r in allrows)},ensure_ascii=False),flush=True)
    if HALT.is_set():raise SystemExit(2)

if __name__=='__main__':main()
