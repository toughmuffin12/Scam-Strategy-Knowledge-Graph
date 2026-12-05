from __future__ import annotations
import csv,hashlib,json,pathlib,subprocess,sys,tempfile,unittest
from test_assembly import ROOT,TEXT,fixture
from sskg_construction.assemble import assemble_report
from sskg_construction.pilot_control import is_systemic_failure, validate_reference_csv
from run_pilot_b import validate_stage1_graph
from evaluate_pilot_a import read as read_pilot_a_references, score_pilot_a
from evaluate_pilot_a_bidirectional import score_bidirectional
from evaluate_pilot_b import score_pilot_b

class PilotSplitTests(unittest.TestCase):
    def test_pilot_a_json_annotation_template_is_compatible_and_unfilled(self):
        with tempfile.TemporaryDirectory() as d:
            path=pathlib.Path(d)/'reference.json'
            path.write_text(json.dumps({'annotations':[],'row_template':{'report_id':'','ref_item_id':'','kind':''}}),encoding='utf-8')
            rows=read_pilot_a_references(path)
        self.assertEqual(rows,[])
        result=score_pilot_a(rows,[],pathlib.Path(d))
        self.assertEqual(result['status'],'not_evaluated')
        self.assertEqual(result['reason'],'narrative_only_reference_annotations_missing')

    def test_pilot_a_filled_json_references_pass_same_evidence_gate_as_csv(self):
        quote='The consumer called the bank.'
        row={'report_id':'r1','ref_item_id':'E1','kind':'event','summary':'reported call',
             'source_or_speaker':'narrator','participant_roles':'caller=consumer; recipient=bank',
             'realization_status':'performed','modality':'actual','polarity':'positive',
             'epistemic_status':'asserted','source_ref_item_id':'','target_ref_item_id':'',
             'interaction_group':'','matching_group':'','evidence_quote':quote,'start_char':0,
             'end_char':len(quote),'offset_unit':'unicode_codepoint','ambiguity':'','reviewer_note':''}
        with tempfile.TemporaryDirectory() as d:
            path=pathlib.Path(d)/'refs.json'
            path.write_text(json.dumps({'annotations':[row]}),encoding='utf-8')
            expected=hashlib.sha256(path.read_bytes()).hexdigest()
            digest=validate_reference_csv(path,['r1'],{'r1':quote})
        self.assertEqual(digest,expected)

    def test_pilot_a_evaluator_does_not_turn_missing_prediction_into_zero(self):
        refs=[{'report_id':'r1','ref_item_id':'ev1','kind':'event'},
              {'report_id':'r1','ref_item_id':'rel1','kind':'relation'}]
        with tempfile.TemporaryDirectory() as d:
            status=pathlib.Path(d)/'joint/r1/stage1_status.json';status.parent.mkdir(parents=True)
            status.write_text(json.dumps({'status':'failed'}),encoding='utf-8')
            result=score_pilot_a(refs,[],pathlib.Path(d))['arms']['joint']
        self.assertEqual(result['report_denominator'],1)
        self.assertEqual(result['operational_completion_rate']['numerator'],0)
        self.assertEqual(result['event_coverage_aggregate']['status'],'not_evaluated')
        self.assertIsNone(result['event_coverage_aggregate']['numerator'])

    def test_pilot_a_evaluator_scores_only_complete_adjudicated_reference_items(self):
        refs=[{'report_id':'r1','ref_item_id':'ev1','kind':'event'},
              {'report_id':'r1','ref_item_id':'rel1','kind':'relation'}]
        rows=[{'report_id':'r1','arm':'joint','ref_item_id':'ev1','match_type':'equivalent','actor_correct':'yes'},
              {'report_id':'r1','arm':'joint','ref_item_id':'rel1','match_type':'partial','relation_meaning_correct':'no'}]
        with tempfile.TemporaryDirectory() as d:
            status=pathlib.Path(d)/'joint/r1/stage1_status.json';status.parent.mkdir(parents=True)
            status.write_text(json.dumps({'status':'complete'}),encoding='utf-8')
            result=score_pilot_a(refs,rows,pathlib.Path(d))['arms']['joint']
        self.assertEqual(result['event_coverage_aggregate']['numerator'],1)
        self.assertEqual(result['event_coverage_aggregate']['denominator'],1)
        self.assertEqual(result['per_report']['r1']['relation_coverage']['numerator'],0)
        self.assertEqual(result['per_report']['r1']['relation_coverage']['partial_matches'],1)

    def test_bidirectional_pilot_a_metrics_require_complete_narrative_audits(self):
        refs=[{'report_id':'r1','ref_item_id':'ev1','kind':'event'},
              {'report_id':'r1','ref_item_id':'rel1','kind':'relation'}]
        match_rows=[{'report_id':'r1','arm':'joint','ref_item_id':'ev1','match_type':'equivalent'},
                    {'report_id':'r1','arm':'joint','ref_item_id':'rel1','match_type':'exact'}]
        event={'node_id':'evt-1','node_class':'Event','local_id':'e1','label':'call','evidence':[]}
        edge={'edge_id':'edge-1','source_id':'evt-1','target_id':'evt-1'}
        prediction_rows=[{'report_id':'r1','arm':'joint','prediction_item_id':'evt-1','assertion_supported':'yes'},
                         {'report_id':'r1','arm':'joint','prediction_item_id':'edge-1','assertion_supported':'yes'}]
        with tempfile.TemporaryDirectory() as d:
            run=pathlib.Path(d);g=run/'joint/r1/raw_graph.json';g.parent.mkdir(parents=True)
            g.write_text(json.dumps({'nodes':[event],'edges':[edge]}),encoding='utf-8')
            s=run/'joint/r1/stage1_status.json';s.write_text(json.dumps({'status':'complete'}),encoding='utf-8')
            out=score_bidirectional(refs,match_rows,prediction_rows,run,['r1'])['arms']['joint']
            self.assertEqual(out['event_coverage_aggregate']['value'],1.0)
            self.assertEqual(out['relation_coverage_aggregate']['value'],1.0)
            self.assertEqual(out['prediction_to_narrative']['aggregate']['event_support_precision']['value'],1.0)
            self.assertEqual(out['prediction_to_narrative']['precision_recall_f1']['relation']['f1']['value'],1.0)
            incomplete=score_bidirectional(refs,match_rows,prediction_rows[:1],run,['r1'])['arms']['joint']
            self.assertEqual(incomplete['prediction_to_narrative']['aggregate']['relation_support_precision']['status'],'not_evaluated')

    def test_pilot_b_evaluator_marks_unreviewed_rows_not_evaluated(self):
        result=score_pilot_b([],['r1'])
        self.assertEqual(result['arms']['two_pass']['reports_with_adjudication'],0)
        self.assertEqual(result['arms']['two_pass']['not_evaluated_report_ids'],['r1'])
        row={'report_id':'r1','arm':'joint','context_key':'relation::A','definition_supported':'yes',
             'context_coverage':'yes','equivalence_decision':'distinct','mapping_correct':'yes',
             'raw_information_preserved':'yes','pre_refinement_assertion_id':'edge-1',
             'refinement_justified':'no','unsupported_change':'yes'}
        out=score_pilot_b([row],['r1'])['arms']['joint']['per_report']['r1']
        self.assertEqual(out['semantic_definition']['definition_supported']['numerator'],1)
        self.assertEqual(out['canonicalization']['equivalence_decision_counts']['distinct'],1)
        self.assertEqual(out['refinement']['unsupported_change']['value'],1)

    def test_pilot_b_blocks_graph_with_narrative_identity_mismatch(self):
        p1,p2=fixture();graph=assemble_report('r1',TEXT,p1,p2,ROOT/'schemas')
        validate_stage1_graph(graph,'r1',TEXT,ROOT/'schemas')
        with self.assertRaisesRegex(ValueError,'narrative_hash_mismatch'):
            validate_stage1_graph(graph,'r1',TEXT+' altered',ROOT/'schemas')
        with self.assertRaisesRegex(ValueError,'report_id_mismatch'):
            validate_stage1_graph(graph,'different-report',TEXT,ROOT/'schemas')

    def test_legacy_combined_runner_is_retired_and_cannot_execute_pipeline(self):
        runner=ROOT/'experiments/pilot_001/run_pilot_v0_combined.py'
        proc=subprocess.run([sys.executable,str(runner)],capture_output=True,text=True)
        self.assertNotEqual(proc.returncode,0)
        self.assertIn('retired',proc.stderr.lower())

    def test_systemic_provider_errors_are_classified_for_global_stop(self):
        self.assertTrue(is_systemic_failure('HTTP 401 unauthorized'))
        self.assertTrue(is_systemic_failure('unknown_after_transport_failure'))
        self.assertFalse(is_systemic_failure('single report evidence_quote_not_found'))

if __name__=='__main__':unittest.main()
