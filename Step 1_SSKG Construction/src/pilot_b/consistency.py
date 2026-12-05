from __future__ import annotations

def validate_equivalence_consistency(decisions):
    """Reject contradictory equivalence clusters; report instead of silently repairing."""
    errors=[]; parent={}
    def find(x):
        parent.setdefault(x,x)
        if parent[x]!=x:parent[x]=find(parent[x])
        return parent[x]
    def union(a,b):
        ra,rb=find(a),find(b)
        if ra!=rb:parent[rb]=ra
    ids={d['raw_id'] for d in decisions}
    by_id={d['raw_id']:d for d in decisions}
    for d in decisions:
        if d['decision']=='equivalent':
            target=d.get('chosen_canonical_id')
            if target not in ids and not d.get('target_is_existing_canonical'):
                errors.append({'raw_id':d['raw_id'],'reason':'equivalent_target_missing'});continue
            if target in ids:union(d['raw_id'],target)
    for d in decisions:
        if d['decision'] in {'inverse','distinct','broader','narrower'}:
            target=d.get('chosen_canonical_id')
            if target in ids and find(target)==find(d['raw_id']):errors.append({'raw_id':d['raw_id'],'target':target,'reason':'non_equivalent_pair_in_same_equivalence_cluster'})
        if d['decision']!='equivalent' and d.get('chosen_canonical_id') is not None:
            errors.append({'raw_id':d['raw_id'],'reason':'non_equivalent_decision_must_not_choose_merge_target'})
    return errors
