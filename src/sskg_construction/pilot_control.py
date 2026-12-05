"""Fail-closed pilot freezing, references, approval binding, and estimates."""
from __future__ import annotations
import csv, hashlib, json, math, pathlib

def sha_bytes(b:bytes)->str:return hashlib.sha256(b).hexdigest()
def sha_file(p:pathlib.Path)->str:return sha_bytes(p.read_bytes())

def freeze_run_manifest(root:pathlib.Path, source:pathlib.Path, manifest:pathlib.Path, metadata:pathlib.Path,
                        config:pathlib.Path, references:pathlib.Path, out:pathlib.Path)->dict:
    meta=json.loads(metadata.read_text(encoding='utf-8'))
    actual_manifest_hash=sha_file(manifest)
    if actual_manifest_hash!=meta['manifest_sha256']: raise ValueError('manifest_bytes_hash_mismatch')
    if sha_file(source)!=meta['source_sha256']: raise ValueError('source_sample_hash_mismatch')
    with manifest.open(encoding='utf-8-sig',newline='') as f: rows=list(csv.DictReader(f))
    ids=[r['report_id'] for r in rows]
    if len(ids)!=10 or len(set(ids))!=10: raise ValueError('manifest_must_have_10_unique_ids')
    owned=[*root.joinpath('src').rglob('*.py'),*root.joinpath('prompts').glob('*.txt'),*root.joinpath('schemas').glob('*.json'),*root.joinpath('experiments').rglob('*.py'),root/'requirements.txt']
    cfg=json.loads(config.read_text(encoding='utf-8'))
    payload={'version':'frozen_run_manifest_v1','report_ids':ids,'source_sha256':sha_file(source),'manifest_sha256':actual_manifest_hash,
      'metadata_sha256':sha_file(metadata),'config_sha256':sha_file(config),'reference_path':str(references.resolve()),
      'reference_sha256':sha_file(references) if references.exists() else None,'model':cfg['model_candidate'],
      'model_request_configuration':{k:cfg.get(k) for k in ('endpoint','max_completion_tokens','reasoning_effort','max_attempts','timeouts_seconds','response_format','prices_usd_per_million_tokens','proposed_spending_cap_usd')},
      'provider_preflight_plan':cfg.get('provider_preflight_plan'),
      'planned_max_request_attempts_including_retries':cfg.get('planned_max_request_attempts_including_retries'),
      'artifacts':{str(p.relative_to(root).as_posix()):sha_file(p) for p in sorted(owned)}}
    raw=json.dumps(payload,sort_keys=True,separators=(',',':')).encode(); payload['frozen_run_manifest_sha256']=sha_bytes(raw)
    out.parent.mkdir(parents=True,exist_ok=True); out.write_text(json.dumps(payload,indent=2)+'\n',encoding='utf-8')
    return payload

def validate_reference_csv(path:pathlib.Path, report_ids:list[str], narratives:dict[str,str])->str:
    path=pathlib.Path(path)
    if path.suffix.lower()=='.json':
        payload=json.loads(path.read_text(encoding='utf-8'))
        rows=payload.get('annotations') if isinstance(payload,dict) else payload
        if not isinstance(rows,list) or any(not isinstance(row,dict) for row in rows):
            raise ValueError('reference_json_must_contain_annotation_object_list')
    else:
        with path.open(encoding='utf-8-sig',newline='') as f:
            rows=list(csv.DictReader(f))
    found={r.get('report_id','') for r in rows if r.get('report_id')}
    if found!=set(report_ids): raise ValueError('reference_report_ids_must_exactly_match_frozen_manifest')
    required={'kind','ref_item_id','summary','evidence_quote','start_char','end_char','offset_unit','realization_status','modality','polarity','epistemic_status'}
    if not rows or not required.issubset(rows[0]): raise ValueError('reference_columns_missing')
    by_id={rid:0 for rid in report_ids}
    event_ids={rid:set() for rid in report_ids}
    item_ids={rid:set() for rid in report_ids}
    for row in rows:
        rid=row['report_id']; by_id[rid]+=1; q=row.get('evidence_quote','')
        if not row.get('ref_item_id') or row['ref_item_id'] in item_ids[rid]: raise ValueError('reference_item_id_missing_or_duplicate:'+rid)
        item_ids[rid].add(row['ref_item_id'])
        if not q or not row.get('summary','').strip(): raise ValueError('reference_has_blank_required_annotation')
        try: start,end=int(row['start_char']),int(row['end_char'])
        except Exception as e: raise ValueError('reference_offsets_not_integer') from e
        if row['offset_unit']!='unicode_codepoint' or not (0<=start<end<=len(narratives[rid])) or narratives[rid][start:end]!=q:
            raise ValueError('reference_evidence_offset_mismatch:'+rid)
        if row['kind']=='event':
            if row['realization_status'] not in {'performed','attempted','not_performed','unknown'} or row['modality'] not in {'actual','requested','promised','intended','conditional','hypothetical','possible','unknown'} or row['polarity'] not in {'positive','negative','uncertain'} or row['epistemic_status'] not in {'asserted','reported','alleged','believed','uncertain','unknown'}:
                raise ValueError('reference_event_dimensions_invalid:'+rid)
            event_ids[rid].add(row['ref_item_id'])
        elif row['kind']!='relation': raise ValueError('reference_kind_invalid:'+rid)
    for row in rows:
        if row['kind']=='relation':
            if not row.get('source_ref_item_id') or not row.get('target_ref_item_id') or row['source_ref_item_id'] not in event_ids[row['report_id']] or row['target_ref_item_id'] not in event_ids[row['report_id']]:
                raise ValueError('reference_relation_endpoints_invalid:'+row['report_id'])
    if any(not event_ids[rid] for rid in report_ids): raise ValueError('reference_event_missing_for_report')
    if any(n==0 for n in by_id.values()): raise ValueError('reference_missing_report_annotations')
    return sha_file(path)

def verify_approval(approval_path:pathlib.Path, frozen:dict, references:pathlib.Path, report_ids:list[str], narratives:dict[str,str])->dict:
    a=json.loads(approval_path.read_text(encoding='utf-8'))
    if a.get('approved') is not True: raise ValueError('approval_not_true')
    if a.get('model')!=frozen['model']: raise ValueError('approval_model_mismatch')
    if a.get('config_sha256')!=frozen.get('config_sha256'): raise ValueError('approval_config_hash_mismatch')
    if a.get('frozen_run_manifest_sha256')!=frozen['frozen_run_manifest_sha256']: raise ValueError('approval_run_manifest_mismatch')
    if pathlib.Path(a.get('reference_annotations_path','')).resolve()!=references.resolve(): raise ValueError('approval_reference_path_mismatch')
    refhash=validate_reference_csv(references,report_ids,narratives)
    if a.get('reference_annotations_sha256')!=refhash or frozen.get('reference_sha256')!=refhash: raise ValueError('approval_reference_hash_mismatch')
    plan=a.get('provider_preflight_plan')
    if not isinstance(plan,dict) or plan!=frozen.get('provider_preflight_plan'):
        raise ValueError('provider_preflight_plan_approval_required')
    spend=a.get('max_spend_usd'); attempts=a.get('max_request_attempts')
    if isinstance(spend,bool) or not isinstance(spend,(int,float)) or not math.isfinite(spend) or spend<=0: raise ValueError('invalid_approved_spend')
    if isinstance(attempts,bool) or not isinstance(attempts,int) or attempts<1: raise ValueError('invalid_approved_attempt_limit')
    proposed=frozen.get('model_request_configuration',{}).get('proposed_spending_cap_usd')
    if not isinstance(proposed,(int,float)) or spend>proposed: raise ValueError('approved_spend_exceeds_proposed_cap')
    planned=frozen.get('planned_max_request_attempts_including_retries')
    if not isinstance(planned,int) or attempts>planned: raise ValueError('approved_attempt_limit_exceeds_frozen_plan')
    return a

def estimate_cost(config:dict, scenario:dict)->dict:
    prices=config['prices_usd_per_million_tokens']; rates=(float(prices['input']),float(prices['output']))
    if any(not math.isfinite(x) or x<0 for x in rates): raise ValueError('invalid_price_values')
    calls=int(scenario['generation_calls']); inp=int(scenario['input_tokens']); out=int(scenario['output_tokens']); retry=float(scenario.get('retry_fraction',0.2))
    if min(calls,inp,out)<0 or not math.isfinite(retry) or retry<0: raise ValueError('invalid_estimate_scenario')
    base=(inp*rates[0]+out*rates[1])/1_000_000; allowance=base*retry
    return {'generation_calls_assumed':calls,'input_tokens_assumed':inp,'output_tokens_assumed':out,'prices_usd_per_million_tokens':{'input':rates[0],'output':rates[1]},'base_usd':round(base,8),'retry_allowance_usd':round(allowance,8),'planning_total_usd':round(base+allowance,8),'spending_cap_set':False}

def is_systemic_failure(value)->bool:
    text=str(value).lower()
    return any(x in text for x in ('approved_','credentials_missing','provider','internal_schema_invalid','invalid_json','truncated','http 401','http 403','http 404','http 429','http 500','http 502','http 503','http 504','transport_failure','timeout'))
