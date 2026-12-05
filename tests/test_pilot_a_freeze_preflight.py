from __future__ import annotations
import hashlib,json,pathlib,tempfile,unittest
from sskg_construction.schema_io import provider_strict_schema
from test_assembly import ROOT,TEXT,fixture
from run_pilot_a import inspect_actual_schema_calls

class PilotAFreezePreflightTests(unittest.TestCase):
    def test_frozen_reference_package_has_expected_counts_and_not_gold_label(self):
        p=ROOT/'experiments/pilot_a/REFERENCE_FREEZE_MANIFEST.json'
        self.assertTrue(p.exists())
        m=json.loads(p.read_text(encoding='utf-8'))
        self.assertEqual(m['acceptance_status'],'researcher_accepted_per_current_task_instruction')
        self.assertIn('not an independently human-annotated gold standard',m['reference_characterization'])
        self.assertEqual(m['reference_counts'],{'events':170,'relations':133,'total':303})
        self.assertEqual(m['evidence']['valid_exact_offset_spans'],303)
        self.assertEqual(m['relation_endpoints']['invalid'],0)

    def test_all_actual_stage_one_schemas_compile_offline(self):
        for filename in ('joint_output.schema.json','pass1_output.schema.json','pass2_output.schema.json'):
            with self.subTest(schema=filename):
                result=provider_strict_schema(ROOT/'schemas',filename)
                self.assertEqual(result['type'],'object')
                self.assertIs(result['additionalProperties'],False)

    def test_actual_three_schema_preflight_accepts_only_saved_valid_requests(self):
        p1,p2=fixture();p1['report_id']='395918';p2['report_id']='395918'
        joint={**p1,**p2}
        config={'model_candidate':'gpt-6.2-astra','max_completion_tokens':8192,'reasoning_effort':'medium'}
        with tempfile.TemporaryDirectory() as td:
            out=pathlib.Path(td)
            cases=[('joint','stage1_joint','joint_output.schema.json','sskg_joint_extraction_v1',joint),
                   ('two_pass','stage1_pass1','pass1_output.schema.json','sskg_pass1_v1',p1),
                   ('two_pass','stage1_pass2','pass2_output.schema.json','sskg_pass2_v1',p2)]
            for arm,call,schema_file,schema_name,payload in cases:
                d=out/arm/'395918'/call;d.mkdir(parents=True)
                schema=provider_strict_schema(ROOT/'schemas',schema_file)
                request={'model':config['model_candidate'],'max_completion_tokens':8192,'reasoning_effort':'medium',
                         'response_format':{'type':'json_schema','json_schema':{'name':schema_name,'strict':True,'schema':schema}}}
                (d/'request.json').write_text(json.dumps(request),encoding='utf-8')
                (d/'parsed.json').write_text(json.dumps(payload),encoding='utf-8')
                (d/'raw_model_response.txt').write_text(json.dumps(payload),encoding='utf-8')
                (d/'request_ledger.jsonl').write_text(json.dumps({'status':'response_received','response_sha256':'a'*64,'returned_model':'gpt-6.2-astra-2026-11-30'})+'\n',encoding='utf-8')
            result=inspect_actual_schema_calls(out,'395918',config)
        self.assertTrue(result['passed'])
        self.assertEqual(len(result['schema_checks']),3)
        self.assertTrue(all(x['passed'] for x in result['schema_checks']))
        self.assertTrue(result['reused_as_experiment_outputs'])

    def test_actual_schema_preflight_rejects_missing_live_artifact(self):
        config={'model_candidate':'gpt-6.2-astra','max_completion_tokens':8192,'reasoning_effort':'medium'}
        with tempfile.TemporaryDirectory() as td:
            result=inspect_actual_schema_calls(pathlib.Path(td),'395918',config)
        self.assertFalse(result['passed'])
        self.assertTrue(any(not x['passed'] for x in result['schema_checks']))

if __name__=='__main__':unittest.main()
