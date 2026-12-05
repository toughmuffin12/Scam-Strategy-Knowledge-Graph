"""Aggregate independent Pilot B adjudications; missing decisions are not zero."""
from __future__ import annotations
import argparse,csv,json,pathlib

ARMS=('joint','two_pass')
FIELDS=('definition_supported','context_coverage','mapping_correct','raw_information_preserved','refinement_justified','unsupported_change')

def read(path):
    with pathlib.Path(path).open(encoding='utf-8-sig',newline='') as f:return list(csv.DictReader(f))

def metric(values):
    checked=[v.strip().lower() for v in values if v and v.strip().lower() in {'yes','no'}]
    if not checked:return {'numerator':None,'denominator':0,'value':None,'status':'not_evaluated','reason':'no_independent_adjudications'}
    n=sum(v=='yes' for v in checked)
    return {'numerator':n,'denominator':len(checked),'value':n/len(checked),'status':'evaluated'}

def score_pilot_b(rows,report_ids):
    result={'pilot':'B','status':'evaluated_with_independent_adjudications' if rows else 'not_evaluated',
            'semantic_claim':False,'report_denominator_per_arm':len(report_ids),'arms':{}}
    for arm in ARMS:
        per_report={}; group_rows=[r for r in rows if r.get('arm')==arm]
        for rid in report_ids:
            rr=[r for r in group_rows if r.get('report_id')==rid]
            definition=[r for r in rr if r.get('context_key') or r.get('definition_id')]
            mapping=[r for r in rr if r.get('equivalence_decision','').strip() or r.get('canonical_candidate_ids','').strip() or r.get('mapping_correct','').strip()]
            refinement=[r for r in rr if r.get('pre_refinement_assertion_id','').strip() or r.get('post_refinement_operation','').strip() or r.get('refinement_justified','').strip() or r.get('unsupported_change','').strip()]
            per_report[rid]={'adjudication_rows':len(rr),'semantic_definition':{
                    'rows':len(definition),'definition_supported':metric([x.get('definition_supported','') for x in definition]),
                    'context_coverage':metric([x.get('context_coverage','') for x in definition])},
                'canonicalization':{'rows':len(mapping),'equivalence_decision_counts':{},
                    'mapping_correct':metric([x.get('mapping_correct','') for x in mapping]),
                    'raw_information_preserved':metric([x.get('raw_information_preserved','') for x in mapping])},
                'refinement':{'rows':len(refinement),'justified':metric([x.get('refinement_justified','') for x in refinement]),
                    'unsupported_change':metric([x.get('unsupported_change','') for x in refinement])}}
            for x in mapping:
                decision=x.get('equivalence_decision','').strip().lower()
                if decision:per_report[rid]['canonicalization']['equivalence_decision_counts'][decision]=per_report[rid]['canonicalization']['equivalence_decision_counts'].get(decision,0)+1
        stage_summary={}
        for field in FIELDS:stage_summary[field]=metric([r.get(field,'') for r in group_rows])
        for r in group_rows:
            decision=r.get('equivalence_decision','').strip().lower()
            if decision:stage_summary.setdefault('equivalence_decision_counts',{});stage_summary['equivalence_decision_counts'][decision]=stage_summary['equivalence_decision_counts'].get(decision,0)+1
        result['arms'][arm]={'report_denominator':len(report_ids),'reports_with_adjudication':sum(bool(per_report[x]['adjudication_rows']) for x in report_ids),
            'stage_metrics_over_independently_adjudicated_rows':stage_summary,'per_report':per_report,
            'not_evaluated_report_ids':[x for x in report_ids if not per_report[x]['adjudication_rows']]}
    result['interpretation']='Denominators are independently adjudicated rows; missing reports or decisions are not treated as negative outcomes. Candidate retrieval is not counted as semantic equivalence.'
    return result

def main():
    p=argparse.ArgumentParser();p.add_argument('--adjudications',type=pathlib.Path,default=pathlib.Path(__file__).resolve().parent/'pilot_b_adjudication_template.csv');p.add_argument('--run-dir',type=pathlib.Path,required=True,help='Pilot B output directory with run_manifest.json');p.add_argument('--output',type=pathlib.Path,required=True);a=p.parse_args()
    manifest=json.loads((a.run_dir/'run_manifest.json').read_text(encoding='utf-8')); ids=manifest.get('report_ids',[])
    if len(ids)!=len(set(ids)):raise SystemExit('run_manifest_has_duplicate_report_ids')
    result=score_pilot_b(read(a.adjudications),ids)
    a.output.parent.mkdir(parents=True,exist_ok=True);a.output.write_text(json.dumps(result,indent=2)+'\n',encoding='utf-8');print(json.dumps(result,indent=2))
if __name__=='__main__':main()
