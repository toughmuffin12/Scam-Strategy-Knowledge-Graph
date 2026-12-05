"""Score blinded Pilot A adjudications; missing evidence/predictions stay not_evaluated."""
from __future__ import annotations
import argparse,csv,json,pathlib

ARMS=('joint','two_pass')
YES_NO=('assertion_supported','actor_correct','realization_correct','modality_correct',
        'polarity_correct','epistemic_source_correct','relation_meaning_correct',
        'direction_correct','endpoints_correct','evidence_localization_correct')

def read(path):
    path=pathlib.Path(path)
    if path.suffix.lower()=='.json':
        value=json.loads(path.read_text(encoding='utf-8'))
        rows=value.get('annotations') if isinstance(value,dict) else value
        if not isinstance(rows,list) or any(not isinstance(row,dict) for row in rows):
            raise ValueError('reference_json_must_contain_annotation_object_list')
        return rows
    with path.open(encoding='utf-8-sig',newline='') as f:return list(csv.DictReader(f))

def metric(numerator,denominator,status='evaluated',reason=None):
    out={'numerator':numerator,'denominator':denominator,
         'value':numerator/denominator if denominator and status=='evaluated' else None,
         'status':status}
    if reason:out['reason']=reason
    return out

def score_pilot_a(refs, adjudications, run_dir):
    run_dir=pathlib.Path(run_dir)
    if not refs or not any(r.get('report_id') and r.get('ref_item_id') for r in refs):
        return {'pilot':'A','status':'not_evaluated','reason':'narrative_only_reference_annotations_missing','semantic_claim':False}
    ids=sorted({r['report_id'] for r in refs if r.get('report_id')})
    ref_by_id={rid:[r for r in refs if r.get('report_id')==rid] for rid in ids}
    result={'pilot':'A','status':'evaluated_with_independent_adjudications' if any(x.get('report_id') for x in adjudications) else 'not_evaluated',
            'report_denominator_per_arm':len(ids),'arms':{},'semantic_claim':False}
    for arm in ARMS:
        per_report={}; complete_n=0; total_events=0; total_relations=0
        for rid in ids:
            sp=run_dir/arm/rid/'stage1_status.json'
            stage_status=json.loads(sp.read_text(encoding='utf-8')).get('status','invalid_status') if sp.exists() else 'missing_output'
            complete_n+=stage_status=='complete'
            rr=ref_by_id[rid]; events=[x for x in rr if x.get('kind')=='event']; relations=[x for x in rr if x.get('kind')=='relation']
            total_events+=len(events); total_relations+=len(relations)
            rows=[x for x in adjudications if x.get('arm')==arm and x.get('report_id')==rid and x.get('ref_item_id')]
            by_ref={}; duplicates=[]
            for row in rows:
                key=row['ref_item_id']
                if key in by_ref:duplicates.append(key)
                by_ref[key]=row
            expected={x['ref_item_id'] for x in rr if x.get('ref_item_id')}; unknown=sorted(set(by_ref)-expected)
            def coverage(items):
                den=len(items)
                if den==0:return metric(None,0,'not_evaluated','no_reference_items_of_this_kind')
                if stage_status in {'missing_output','failed','invalid_status','empty'}:
                    return metric(None,den,'not_evaluated','prediction_missing_or_unusable')
                missing=[x['ref_item_id'] for x in items if x['ref_item_id'] not in by_ref]
                if duplicates or unknown or missing:
                    reason='duplicate_or_unknown_adjudication_keys' if duplicates or unknown else 'incomplete_blinded_adjudication'
                    return metric(None,den,'not_evaluated',reason)
                full=sum(by_ref[x['ref_item_id']].get('match_type','').strip().lower() in {'exact','equivalent'} for x in items)
                partial=sum(by_ref[x['ref_item_id']].get('match_type','').strip().lower()=='partial' for x in items)
                out=metric(full,den);out['partial_matches']=partial;return out
            correctness={}
            for field in YES_NO:
                vals=[x[field].strip().lower() for x in rows if x.get(field,'').strip().lower() in {'yes','no'}]
                correctness[field]=metric(sum(x=='yes' for x in vals),len(vals)) if vals else metric(None,0,'not_evaluated','no_independent_adjudications')
            per_report[rid]={'stage1_status':stage_status,'reference_event_count':len(events),'reference_relation_count':len(relations),
                'event_coverage':coverage(events),'relation_coverage':coverage(relations),'adjudicated_reference_rows':len(rows),
                'duplicate_reference_ids':sorted(set(duplicates)),'unknown_reference_ids':unknown,'record_correctness':correctness}
        event_eval=total_events>0 and all(per_report[r]['event_coverage']['status']=='evaluated' for r in ids)
        relation_reports=[r for r in ids if per_report[r]['reference_relation_count']>0]
        relation_eval=total_relations>0 and bool(relation_reports) and all(per_report[r]['relation_coverage']['status']=='evaluated' for r in relation_reports)
        event_num=sum(per_report[r]['event_coverage']['numerator'] for r in ids if per_report[r]['event_coverage']['status']=='evaluated')
        relation_num=sum(per_report[r]['relation_coverage']['numerator'] for r in relation_reports if per_report[r]['relation_coverage']['status']=='evaluated')
        correctness_aggregate={}
        for field in YES_NO:
            vals=[x[field].strip().lower() for x in adjudications if x.get('arm')==arm and x.get(field,'').strip().lower() in {'yes','no'}]
            correctness_aggregate[field]=metric(sum(x=='yes' for x in vals),len(vals)) if vals else metric(None,0,'not_evaluated','no_independent_adjudications')
        not_eval=[rid for rid in ids if per_report[rid]['event_coverage']['status']!='evaluated' or (per_report[rid]['reference_relation_count'] and per_report[rid]['relation_coverage']['status']!='evaluated')]
        result['arms'][arm]={'report_denominator':len(ids),'complete_report_numerator':complete_n,
            'operational_completion_rate':metric(complete_n,len(ids)), 'event_reference_item_denominator':total_events,
            'relation_reference_item_denominator':total_relations,
            'event_coverage_aggregate':metric(event_num,total_events) if event_eval else metric(None,total_events,'not_evaluated','incomplete_reference_or_prediction_adjudication'),
            'relation_coverage_aggregate':metric(relation_num,total_relations) if relation_eval else metric(None,total_relations,'not_evaluated','no_relations_or_incomplete_adjudication'),
            'record_correctness_aggregate':correctness_aggregate,'not_evaluated_report_ids':not_eval,'per_report':per_report,
            'note':'All selected reports remain in the report denominator. Missing/unusable predictions and incomplete adjudications are not converted to zero semantic scores; partial matches are reported separately.'}
    return result

def main():
    p=argparse.ArgumentParser();p.add_argument('--references',type=pathlib.Path,default=pathlib.Path(__file__).resolve().parents[2]/'references/pilot_a_annotations.csv');p.add_argument('--adjudications',type=pathlib.Path,default=pathlib.Path(__file__).resolve().parent/'pilot_a_adjudication_template.csv');p.add_argument('--run-dir',type=pathlib.Path,required=True);p.add_argument('--output',type=pathlib.Path,required=True);a=p.parse_args()
    result=score_pilot_a(read(a.references),read(a.adjudications),a.run_dir)
    a.output.parent.mkdir(parents=True,exist_ok=True);a.output.write_text(json.dumps(result,indent=2)+'\n',encoding='utf-8');print(json.dumps(result,indent=2))
if __name__=='__main__':main()
