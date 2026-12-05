from __future__ import annotations
import csv,hashlib,json,pathlib,tempfile,unittest
from unittest.mock import patch
from sskg_construction.assemble import assemble_report
from sskg_construction.canonicalize import apply_mappings
from sskg_construction.definitions import collect_definition_contexts,validate_definition
from sskg_construction.llm_client import BudgetGuard,ChatCompletionsClient
from sskg_construction.pipeline import _call,canonicalize_definitions,run_stage1
from sskg_construction.pilot_control import freeze_run_manifest,verify_approval
from sskg_construction.refine import apply_refinement
from sskg_construction.schema_io import provider_strict_schema
from sskg_construction.validate import validate_graph
from test_assembly import ROOT,TEXT,DIGEST,fixture,ev

class CaptureClient:
    def __init__(self):self.user=None
    def complete_json(self,**kw):self.user=kw['user'];return {'payload':{}}

class FailPass2Client:
    def __init__(self):self.calls=[]
    def complete_json(self,**kw):
        self.calls.append(kw['schema_file']); p1,p2=fixture(); payload=p1 if kw['schema_file']=='pass1_output.schema.json' else p2
        if kw['schema_file']=='pass2_output.schema.json':raise TimeoutError('pass2 unavailable')
        return {'payload':payload,'response_sha256':'b'*64,'attempt':1}

class MockResponse:
    status_code=200;is_success=True
    def __init__(self):self.content=json.dumps({'model':'mock','usage':{'prompt_tokens':2,'completion_tokens':2},'choices':[{'finish_reason':'stop','message':{'content':json.dumps({'decision':'uncertain','chosen_canonical_id':None,'rationale':'no equivalent'})}}]}).encode()
    def json(self):return json.loads(self.content)
class MockHTTP:
    def __init__(self,*a,**k):pass
    def __enter__(self):return self
    def __exit__(self,*a):pass
    def post(self,*a,**k):return MockResponse()

class AuditRemediationTests(unittest.TestCase):
    def test_c01_exact_serialized_request_contains_compiled_authoritative_schema(self):
        import os
        with tempfile.TemporaryDirectory() as d,patch.dict(os.environ,{'OPENAI_API_KEY':'mock-secret'}),patch('sskg_construction.llm_client.httpx.Client',MockHTTP):
            c=ChatCompletionsClient('mock-model',max_attempts=1,max_completion_tokens=8192,reasoning_effort='medium');c.complete_json(system='s',user='u',schema_dir=ROOT/'schemas',schema_file='canonical_decision.schema.json',schema_name='decision_v1',output_dir=pathlib.Path(d))
            request=json.loads((pathlib.Path(d)/'request.json').read_text(encoding='utf-8'))
            self.assertEqual(request['response_format']['json_schema']['schema'],provider_strict_schema(ROOT/'schemas','canonical_decision.schema.json'))
            self.assertEqual(request['max_completion_tokens'],8192);self.assertEqual(request['reasoning_effort'],'medium')
            self.assertNotIn('max_tokens',request);self.assertNotIn('temperature',request);self.assertNotIn('top_p',request)
            self.assertEqual((pathlib.Path(d)/'attempt_01_response.bin').exists(),True)

    def test_c01_unconstrained_provider_schema_fails_closed(self):
        with tempfile.TemporaryDirectory() as d:
            p=pathlib.Path(d)/'open.json';p.write_text(json.dumps({'type':'object','properties':{'x':{}},'required':['x']}))
            with self.assertRaisesRegex(ValueError,'unconstrained_schema_node'):provider_strict_schema(pathlib.Path(d),'open.json')

    def test_c01_unsupported_provider_schema_keyword_fails_closed(self):
        from sskg_construction.schema_io import lint_provider_schema,ProviderSchemaError
        with self.assertRaisesRegex(ProviderSchemaError,'unsupported_schema_keywords'):
            lint_provider_schema({'type':'object','additionalProperties':False,'properties':{},'required':[],'oneOf':[]})

    def test_c01_all_response_contracts_compile_to_closed_strict_schema(self):
        for f in ['pass1_output.schema.json','pass2_output.schema.json','joint_output.schema.json','definition_batch.schema.json','canonical_decision.schema.json','refinement_response.schema.json']:
            s=provider_strict_schema(ROOT/'schemas',f)
            self.assertEqual(s['type'],'object')
            def check(x):
                if isinstance(x,dict):
                    if x.get('type')=='object':self.assertIs(x.get('additionalProperties'),False);self.assertEqual(set(x.get('required',[])),set(x.get('properties',{})))
                    for v in x.values():check(v)
                if isinstance(x,list):
                    for v in x:check(v)
            check(s)

    def test_c02_minimal_event_and_missing_evidence_are_rejected(self):
        errors=validate_graph({'nodes':[{'node_id':'x','node_class':'Event'}],'edges':[]},TEXT)
        codes={x['code'] for x in errors}
        self.assertIn('incident_schema',codes);self.assertIn('missing_node_evidence',codes)

    def test_m01_status_modality_and_negation_are_orthogonal(self):
        p1,p2=fixture();g=assemble_report('r1',TEXT,p1,p2,ROOT/'schemas'); by={n['local_id']:n for n in g['nodes'] if n['node_class']=='Event'}
        self.assertEqual((by['request1']['realization_status'],by['request1']['modality']),('performed','actual'))
        self.assertEqual((by['payment_prop1']['realization_status'],by['payment_prop1']['modality']),('unknown','requested'))
        self.assertEqual((by['payment_negated']['realization_status'],by['payment_negated']['polarity']),('not_performed','negative'))

    def test_m01_promise_threat_attempt_and_later_performance_remain_distinct(self):
        text='Sam promised to refund me. Sam threatened to sue. I attempted to send money. Later I sent money.';digest=hashlib.sha256(text.encode()).hexdigest()
        p1={'report_id':'r2','narrative_sha256':digest,'entities':[{'local_id':'sam','entity_type':'person','name':'Sam','description':'Sam','evidence':{'quote':'Sam promised to refund me'}},{'local_id':'narrator','entity_type':'person','name':'Narrator','description':'Narrator','evidence':{'quote':'I attempted to send money'}}], 'events':[
          ev('promise','Sam promised to refund me.','performed','communication','promise','sam',modality='actual'),
          ev('refund','refund me','unknown','proposition',modality='promised'),
          ev('threat','Sam threatened to sue.','performed','communication','threat','sam',modality='actual'),
          ev('attempt','I attempted to send money.','attempted','occurrence',modality='actual'),
          ev('paid','Later I sent money.','performed','occurrence',modality='actual')]}
        p1['events'][0]['event_type']='promise';p1['events'][0]['label']='promise';p1['events'][1]['event_type']='refund';p1['events'][1]['label']='refund';p1['events'][2]['event_type']='threat';p1['events'][2]['label']='threat';p1['events'][3]['event_type']='payment_attempt';p1['events'][3]['label']='payment attempt';p1['events'][4]['event_type']='payment';p1['events'][4]['label']='payment'
        p2={'report_id':'r2','narrative_sha256':digest,'relations':[{'local_id':'r1','source_ref':'promise','target_ref':'refund','predicate_raw':'PROMISES_CONTENT','relation_family':'interaction','temporal_kind':None,'description':'Promise content','certainty':'explicit','evidence':[{'quote':'Sam promised to refund me.'}]}],'event_inventory_issues':[]}
        g=assemble_report('r2',text,p1,p2,ROOT/'schemas');by={n['local_id']:n for n in g['nodes'] if n['node_class']=='Event'}
        self.assertEqual((by['refund']['modality'],by['refund']['realization_status']),('promised','unknown'))
        self.assertEqual(by['attempt']['realization_status'],'attempted');self.assertEqual(by['paid']['realization_status'],'performed')
        self.assertNotEqual(by['attempt']['node_id'],by['paid']['node_id']);self.assertEqual(g['status'],'complete')

    def test_m02_pass2_timeout_preserves_pass1_as_partial(self):
        with tempfile.TemporaryDirectory() as d:
            g=run_stage1('r1',TEXT,FailPass2Client(),ROOT,pathlib.Path(d),'two_pass')
            self.assertEqual(g['status'],'partial');self.assertTrue(g['nodes'])
            self.assertTrue((pathlib.Path(d)/'two_pass/r1/intermediate/pass1_output.json').exists())
            self.assertTrue(any(x['reason']=='pass2_missing_or_failed' for x in g['unresolved']))

    def test_m02_entity_only_graph_is_not_stage2_eligible(self):
        p1,p2=fixture();p1['events']=[];g=assemble_report('r1',TEXT,p1,p2,ROOT/'schemas')
        self.assertEqual(g['status'],'partial');self.assertTrue(any(x['reason']=='entity_only_graph_no_event_frames' for x in g['unresolved']))

    def test_m03_inverse_temporal_synonyms_detect_cycle(self):
        p1,p2=fixture();g=assemble_report('r1',TEXT,p1,p2,ROOT/'schemas');base=next(e for e in g['edges'] if e['predicate_raw']=='PRECEDES')
        cyc=dict(base);cyc.update({'edge_id':'test:inverse','predicate_raw':'AFTER','source_id':base['source_id'],'target_id':base['target_id']});g['edges'].append(cyc)
        self.assertIn('strict_precedence_cycle',{x['code'] for x in validate_graph(g,TEXT)})

    def test_m03_semantic_role_endpoint_family_is_checked(self):
        p1,p2=fixture();g=assemble_report('r1',TEXT,p1,p2,ROOT/'schemas');e=next(e for e in g['edges'] if e['relation_family']=='semantic_role');e['source_id'],e['target_id']=e['target_id'],e['source_id']
        self.assertIn('relation_family_endpoint_classes',{x['code'] for x in validate_graph(g,TEXT)})

    def test_m03_next_step_is_not_coerced_to_precedence(self):
        p1,p2=fixture();g=assemble_report('r1',TEXT,p1,p2,ROOT/'schemas');base=next(e for e in g['edges'] if e['relation_family']=='temporal');base['predicate_raw']='NEXT STEP';base['temporal_kind']='unknown'
        self.assertNotIn('strict_precedence_cycle',{x['code'] for x in validate_graph(g,TEXT)})

    def test_m04_semantic_role_mapping_is_applied_without_overwrite(self):
        p1,p2=fixture();g=assemble_report('r1',TEXT,p1,p2,ROOT/'schemas');e=next(e for e in g['edges'] if e['relation_family']=='semantic_role')
        key=f"semantic_role::{e['predicate_raw']}::Event>Entity"
        mapped=apply_mappings(g,[{'context_key':key,'semantic_class':'semantic_role','raw_label':e['predicate_raw'],'decision':'seed','canonical_id':'role:1'}],TEXT)
        out=next(x for x in mapped['edges'] if x['edge_id']==e['edge_id']);self.assertEqual(out['canonical_predicate_id'],'role:1');self.assertEqual(out['predicate_raw'],e['predicate_raw'])

    def test_m05_context_signatures_and_context_ids_are_validated(self):
        p1,p2=fixture();g=assemble_report('r1',TEXT,p1,p2,ROOT/'schemas');contexts=collect_definition_contexts([g]);
        keys=[k for k in contexts if k.startswith('semantic_role::')]
        self.assertTrue(keys and all(k.endswith('::Event>Entity') for k in keys))
        good={'semantic_class':'semantic_role','raw_label':keys[0].split('::')[1],'context_key':keys[0],'domain':['Event'],'range':['Entity'],'near_miss_distinctions':['x'],'evidence_context_ids':[contexts[keys[0]][0]['instance_id']]}
        self.assertEqual(validate_definition(good,contexts),[])
        good['evidence_context_ids']=['not-real'];self.assertIn('unknown_evidence_context_id',validate_definition(good,contexts))

    def test_m06_invalid_equivalent_candidate_is_unresolved_not_equivalent(self):
        defs=[{'semantic_class':'event_type','context_key':'event_type::ask::','raw_label':'ask','definition':'request speech act'}, {'semantic_class':'event_type','context_key':'event_type::request::','raw_label':'request','definition':'request speech act'}]
        with tempfile.TemporaryDirectory() as d,patch('sskg_construction.pipeline._call',return_value={'payload':{'decision':'equivalent','chosen_canonical_id':'bogus','rationale':'bad id'}}):
            out=canonicalize_definitions(defs,None,ROOT,pathlib.Path(d))
        self.assertEqual(out['mappings'][1]['decision'],'unresolved_invalid_candidate');self.assertIsNone(out['mappings'][1]['canonical_id'])

    def test_m08_refinement_unknown_evidence_rejects_atomically(self):
        p1,p2=fixture();g=assemble_report('r1',TEXT,p1,p2,ROOT/'schemas');before=json.dumps(g,sort_keys=True)
        rec={'node_id':'__PROGRAM_ASSIGNED__','node_class':'Entity','local_id':'new','label':'new','description':'new','entity_type_raw':'person','canonical_type_id':None,'claimed_identity':None,'evidence':[{'quote':'exact'}],'provenance':{'stage':'__PROGRAM_ASSIGNED__','source_local_id':'__PROGRAM_ASSIGNED__','response_sha256':'__PROGRAM_ASSIGNED__'}}
        response={'operations':[{'operation':'ADD','target_id':None,'record':rec,'reason':'test','evidence':[{'quote':'not-in-source'}]}],'unresolved':[]}
        with self.assertRaises(Exception):apply_refinement(g,response,TEXT,ROOT/'schemas')
        self.assertEqual(json.dumps(g,sort_keys=True),before)

    def test_m07_semantic_modify_clears_mapping_and_marks_pending(self):
        p1,p2=fixture();g=assemble_report('r1',TEXT,p1,p2,ROOT/'schemas');n=next(n for n in g['nodes'] if n.get('local_id')=='request1')
        rec=dict(n);rec['node_id']='__PROGRAM_ASSIGNED__';rec['event_type_raw']='new_raw_type';rec['evidence']=[{'quote':x['quote']} for x in n['evidence']];rec['provenance']={'stage':'__PROGRAM_ASSIGNED__','source_local_id':'__PROGRAM_ASSIGNED__','response_sha256':'__PROGRAM_ASSIGNED__'}
        response={'operations':[{'operation':'MODIFY','target_id':n['node_id'],'record':rec,'reason':'test semantic change','evidence':[{'quote':n['evidence'][0]['quote']}]}],'unresolved':[]}
        refined,_=apply_refinement(g,response,TEXT,ROOT/'schemas')
        changed=next(x for x in refined['nodes'] if x['node_id']==n['node_id'])
        self.assertIsNone(changed['canonical_type_id']);self.assertEqual(refined['status'],'partial')
        self.assertIn(n['node_id'],next(x for x in refined['unresolved'] if x['reason']=='canonicalization_pending_for_refined_records')['related_ids'])

    def test_m09_literal_placeholder_is_not_reprocessed(self):
        cap=CaptureClient(); narrative='literal {{inventory}} and {{report_id}}';_call(cap,ROOT/'prompts',ROOT/'schemas','pass2_relations.txt','pass2_output.schema.json','x',{'report_id':'r1','narrative_sha256':DIGEST,'narrative':narrative,'inventory':'[]'},pathlib.Path('/tmp/unused_call'))
        self.assertIn('literal {{inventory}} and {{report_id}}',cap.user);self.assertIn('<<<BEGIN_INVENTORY_DATA>>>\n[]',cap.user)

    def test_c03_budget_state_survives_restart_and_unknown_reservation(self):
        with tempfile.TemporaryDirectory() as d:
            path=pathlib.Path(d)/'budget.json';a=BudgetGuard(1.0,2,0.15,0.60,state_path=path);res=a.reserve_attempt(100,100);a.settle(res,None)
            b=BudgetGuard(1.0,2,0.15,0.60,state_path=path);self.assertEqual((b.attempts,b.unknown_attempts),(1,1));self.assertGreater(b.reserved_usd,0)
        with self.assertRaises(ValueError):BudgetGuard(float('nan'),1,0.15,0.60)

    def test_c03_manifest_bytes_are_bound_to_freeze(self):
        with tempfile.TemporaryDirectory() as d:
            r=pathlib.Path(d);(r/'src').mkdir();(r/'prompts').mkdir();(r/'schemas').mkdir();(r/'experiments').mkdir();(r/'requirements.txt').write_text('x')
            source=r/'data.jsonl'; source.write_text('\n'.join(json.dumps({'scam_id':str(i),'narrative':f'n{i}'}) for i in range(10)))
            ids=[str(i) for i in range(10)]; rows=[{'report_id':str(i),'narrative_sha256':hashlib.sha256(f'n{i}'.encode()).hexdigest()} for i in range(10)]
            mf=r/'manifest.csv';
            with mf.open('w',newline='') as f:
                w=csv.DictWriter(f,fieldnames=['report_id','narrative_sha256']);w.writeheader();w.writerows(rows)
            meta={'manifest_sha256':hashlib.sha256(mf.read_bytes()).hexdigest(),'source_sha256':hashlib.sha256(source.read_bytes()).hexdigest(),'python_version':'x','seed':1,'selected_ids':ids};mp=r/'metadata.json';mp.write_text(json.dumps(meta));cfg=r/'config.json';cfg.write_text(json.dumps({'model_candidate':'m'}));refs=r/'refs.csv';refs.write_text('report_id\n');
            freeze_run_manifest(r,source,mf,mp,cfg,refs,r/'freeze.json');mf.write_text(mf.read_text()+'\n')
            with self.assertRaisesRegex(ValueError,'manifest_bytes_hash_mismatch'):freeze_run_manifest(r,source,mf,mp,cfg,refs,r/'freeze2.json')

    def test_c03_reference_population_must_match_exactly(self):
        from sskg_construction.pilot_control import validate_reference_csv
        with tempfile.TemporaryDirectory() as d:
            p=pathlib.Path(d)/'refs.csv'; fields=['report_id','ref_item_id','kind','summary','realization_status','modality','polarity','epistemic_status','evidence_quote','start_char','end_char','offset_unit']
            with p.open('w',newline='') as f:
                w=csv.DictWriter(f,fieldnames=fields);w.writeheader();w.writerow({'report_id':'wrong','ref_item_id':'e1','kind':'event','summary':'event','realization_status':'performed','modality':'actual','polarity':'positive','epistemic_status':'reported','evidence_quote':'x','start_char':0,'end_char':1,'offset_unit':'unicode_codepoint'})
            with self.assertRaisesRegex(ValueError,'reference_report_ids_must_exactly_match_frozen_manifest'):validate_reference_csv(p,['r1'],{'r1':'x'})

    def test_c03_paid_approval_requires_frozen_actual_schema_preflight_plan(self):
        from sskg_construction.pilot_control import verify_approval
        with tempfile.TemporaryDirectory() as d:
            root=pathlib.Path(d); refs=root/'refs.csv'; quote='called the bank'; text=quote
            fields=['report_id','ref_item_id','kind','summary','source_or_speaker','participant_roles','realization_status','modality','polarity','epistemic_status','source_ref_item_id','target_ref_item_id','interaction_group','matching_group','evidence_quote','start_char','end_char','offset_unit','ambiguity','reviewer_note']
            row={'report_id':'r1','ref_item_id':'e1','kind':'event','summary':'narrator called bank','realization_status':'performed','modality':'actual','polarity':'positive','epistemic_status':'asserted','evidence_quote':quote,'start_char':'0','end_char':str(len(quote)),'offset_unit':'unicode_codepoint'}
            with refs.open('w',encoding='utf-8',newline='') as f:
                w=csv.DictWriter(f,fieldnames=fields);w.writeheader();w.writerow(row)
            refhash=hashlib.sha256(refs.read_bytes()).hexdigest(); frozen={'model':'m','config_sha256':'c'*64,'frozen_run_manifest_sha256':'f'*64,'reference_sha256':refhash}
            approval=root/'approval.json';approval.write_text(json.dumps({'approved':True,'model':'m','config_sha256':'c'*64,'frozen_run_manifest_sha256':'f'*64,'reference_annotations_path':str(refs.resolve()),'reference_annotations_sha256':refhash,'max_spend_usd':1.0,'max_request_attempts':1}),encoding='utf-8')
            with self.assertRaisesRegex(ValueError,'provider_preflight_plan_approval_required'):
                verify_approval(approval,frozen,refs,['r1'],{'r1':text})

if __name__=='__main__':unittest.main()
