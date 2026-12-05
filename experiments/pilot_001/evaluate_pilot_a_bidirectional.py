"""Prepare and score paired Pilot A semantic review without auto-labeling predictions."""
from __future__ import annotations
import argparse,csv,json,pathlib,sys
ROOT=pathlib.Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT/'experiments/pilot_001'))
from evaluate_pilot_a import read,score_pilot_a

ARMS=('joint','two_pass')
REFERENCE_FIELDS=('report_id','arm','ref_item_id','kind','prediction_item_id','match_type','assertion_supported','actor_correct','realization_correct','modality_correct','polarity_correct','epistemic_source_correct','semantic_arguments_complete','relation_meaning_correct','direction_correct','endpoints_correct','evidence_localization_correct','reviewer_note')
PREDICTION_FIELDS=('report_id','arm','prediction_item_id','prediction_kind','assertion_supported','actor_correct','source_correct','realization_correct','modality_correct','polarity_correct','semantic_arguments_correct','relation_meaning_correct','direction_correct','endpoints_correct','evidence_localization_correct','duplicate_or_fragmentation','matched_ref_item_ids','reviewer_note')

def write_rows(path,fields,rows):
    path=pathlib.Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    with path.open('w',encoding='utf-8-sig',newline='') as f:
        w=csv.DictWriter(f,fieldnames=fields,extrasaction='ignore');w.writeheader();w.writerows(rows)

def prepare_templates(reference_path,run_dir,out_dir,report_ids):
    refs=read(reference_path)
    matches=[]
    for ref in refs:
        for arm in ARMS:
            matches.append({**{k:'' for k in REFERENCE_FIELDS},'report_id':ref['report_id'],'arm':arm,'ref_item_id':ref['ref_item_id'],'kind':ref['kind']})
    predictions=[]
    for arm in ARMS:
        for rid in report_ids:
            graph_path=pathlib.Path(run_dir)/arm/rid/'raw_graph.json'
            if not graph_path.exists(): continue
            graph=json.loads(graph_path.read_text(encoding='utf-8'))
            for node in graph.get('nodes',[]):
                if node.get('node_class')=='Event':
                    predictions.append({**{k:'' for k in PREDICTION_FIELDS},'report_id':rid,'arm':arm,'prediction_item_id':node.get('node_id',''),'prediction_kind':'event'})
            for edge in graph.get('edges',[]):
                predictions.append({**{k:'' for k in PREDICTION_FIELDS},'report_id':rid,'arm':arm,'prediction_item_id':edge.get('edge_id',''),'prediction_kind':'relation'})
    out_dir=pathlib.Path(out_dir);write_rows(out_dir/'reference_match_template.csv',REFERENCE_FIELDS,matches);write_rows(out_dir/'prediction_narrative_review_template.csv',PREDICTION_FIELDS,predictions)
    return {'reference_match_rows':len(matches),'prediction_review_rows':len(predictions),'prediction_rows_wait_for_extraction':not bool(predictions)}

def score_prediction_direction(rows,run_dir,report_ids,reference_result):
    result={'report_denominator':len(report_ids),'arms':{}}
    for arm in ARMS:
        per_report={}; aggregate={k:{'numerator':0,'denominator':0,'status':'not_evaluated'} for k in ('event_support_precision','relation_support_precision')}
        for rid in report_ids:
            path=pathlib.Path(run_dir)/arm/rid/'raw_graph.json'
            status_path=pathlib.Path(run_dir)/arm/rid/'stage1_status.json'
            stage=json.loads(status_path.read_text(encoding='utf-8')).get('status','missing_output') if status_path.exists() else 'missing_output'
            if not path.exists():
                per_report[rid]={'stage1_status':stage,'status':'not_evaluated','reason':'prediction_graph_missing','event_prediction_count':None,'relation_prediction_count':None}
                continue
            graph=json.loads(path.read_text(encoding='utf-8'))
            expected={}
            for n in graph.get('nodes',[]):
                if n.get('node_class')=='Event' and n.get('node_id'):expected[n['node_id']]='event'
            for e in graph.get('edges',[]):
                if e.get('edge_id'):expected[e['edge_id']]='relation'
            if not expected:
                per_report[rid]={'stage1_status':stage,'status':'not_evaluated','reason':'no_reviewable_event_or_relation_predictions',
                    'event_prediction_count':0,'relation_prediction_count':0,'duplicate_audit_ids':[],'unknown_audit_ids':[],'missing_audit_ids':[]}
                continue
            audit=[x for x in rows if x.get('arm')==arm and x.get('report_id')==rid and x.get('prediction_item_id')]
            keys=[x['prediction_item_id'] for x in audit];duplicates=sorted({x for x in keys if keys.count(x)>1});unknown=sorted(set(keys)-set(expected));missing=sorted(set(expected)-set(keys))
            vals={}
            reasons=[]
            if duplicates:reasons.append('duplicate_prediction_audit_ids')
            if unknown:reasons.append('unknown_prediction_audit_ids')
            if missing:reasons.append('missing_prediction_audits')
            for kind,metric_key in [('event','event_support_precision'),('relation','relation_support_precision')]:
                ids=[pid for pid,k in expected.items() if k==kind]
                subset=[x for x in audit if expected.get(x['prediction_item_id'])==kind]
                if not ids:
                    vals[metric_key]={'numerator':None,'denominator':0,'value':None,'status':'not_evaluated','reason':'no_predictions_of_this_kind'}
                    continue
                by_id={x['prediction_item_id']:x for x in subset}
                undecided=[pid for pid in ids if by_id.get(pid,{}).get('assertion_supported','').strip().lower() not in {'yes','no'}]
                if duplicates or unknown or missing or undecided:
                    reason='prediction_support_judgments_missing_or_ambiguous'
                    if duplicates or unknown or missing:reason='prediction_audit_inventory_mismatch'
                    vals[metric_key]={'numerator':None,'denominator':len(ids),'value':None,'status':'not_evaluated','reason':reason,'undecided_prediction_ids':undecided}
                else:
                    numerator=sum(by_id[pid]['assertion_supported'].strip().lower()=='yes' for pid in ids)
                    vals[metric_key]={'numerator':numerator,'denominator':len(ids),'value':numerator/len(ids),'status':'evaluated'}
                    aggregate[metric_key]['numerator']+=numerator;aggregate[metric_key]['denominator']+=len(ids)
            per_report[rid]={'stage1_status':stage,'status':'evaluated' if not reasons else 'not_evaluated','reason':';'.join(reasons) or None,
                'event_prediction_count':sum(k=='event' for k in expected.values()),'relation_prediction_count':sum(k=='relation' for k in expected.values()),
                'duplicate_audit_ids':duplicates,'unknown_audit_ids':unknown,'missing_audit_ids':missing,'metrics':vals}
        for metric in aggregate.values():
            metric['value']=metric['numerator']/metric['denominator'] if metric['denominator'] else None
            metric['status']='evaluated' if metric['denominator'] else 'not_evaluated'
        per_kind={}
        for kind,prec_key,rec_arm_key in [('event','event_support_precision','event_coverage_aggregate'),('relation','relation_support_precision','relation_coverage_aggregate')]:
            p=aggregate[prec_key];r=reference_result['arms'][arm][rec_arm_key]
            if p['status']=='evaluated' and r['status']=='evaluated' and p['value'] is not None and r['value'] is not None:
                f1=2*p['value']*r['value']/(p['value']+r['value']) if p['value']+r['value'] else 0.0
                per_kind[kind]={'precision':p,'recall':r,'f1':{'numerator':None,'denominator':None,'value':f1,'status':'exploratory_evaluated'}}
            else:
                per_kind[kind]={'precision':p,'recall':r,'f1':{'numerator':None,'denominator':None,'value':None,'status':'not_evaluated','reason':'precision_or_recall_not_evaluated'}}
        result['arms'][arm]={'prediction_to_narrative':{'per_report':per_report,'aggregate':aggregate,'precision_recall_f1':per_kind,
            'note':'Every Event and relation assertion must be manually reviewed against the narrative. Missing or ambiguous audits remain not_evaluated.'}}
    return result

def score_bidirectional(references,match_rows,prediction_rows,run_dir,report_ids):
    ref=score_pilot_a(references,match_rows,run_dir)
    pred=score_prediction_direction(prediction_rows,run_dir,report_ids,ref)
    for arm in ARMS:ref['arms'][arm]['prediction_to_narrative']=pred['arms'][arm]['prediction_to_narrative']
    ref['evaluation_design']='bidirectional_reference_coverage_and_prediction_support'
    ref['reference_characterization']='researcher-accepted, LLM-assisted references; not independent human gold'
    ref['semantic_claim']=False
    return ref

def main():
    p=argparse.ArgumentParser();p.add_argument('--references',type=pathlib.Path,default=ROOT/'references/pilot_a_annotations.csv');p.add_argument('--run-dir',type=pathlib.Path,required=True);p.add_argument('--report-ids',type=pathlib.Path,default=ROOT/'experiments/pilot_001/manifest.csv');p.add_argument('--output-dir',type=pathlib.Path,required=True);p.add_argument('--match-rows',type=pathlib.Path);p.add_argument('--prediction-rows',type=pathlib.Path);p.add_argument('--output',type=pathlib.Path)
    a=p.parse_args();ids=[r['report_id'] for r in csv.DictReader(a.report_ids.open(encoding='utf-8-sig',newline=''))]
    if not a.match_rows or not a.prediction_rows:
        print(json.dumps({'mode':'prepare_blank_review_materials','templates':prepare_templates(a.references,a.run_dir,a.output_dir,ids)},indent=2));return
    result=score_bidirectional(read(a.references),read(a.match_rows),read(a.prediction_rows),a.run_dir,ids)
    a.output.parent.mkdir(parents=True,exist_ok=True);a.output.write_text(json.dumps(result,indent=2)+'\n',encoding='utf-8');print(json.dumps({'mode':'offline_semantic_evaluation','status':result['status'],'semantic_claim':False,'output':str(a.output)},indent=2))
if __name__=='__main__':main()
