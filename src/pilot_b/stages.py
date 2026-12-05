from __future__ import annotations
from collections import defaultdict
from sskg_construction.definitions import collect_definition_contexts
from sskg_construction.canonicalize import retrieve_candidates

def inventory(graphs):
    contexts=collect_definition_contexts(graphs)
    return [{'context_key':k,'semantic_class':k.split('::',1)[0],'raw_label':k.split('::')[1],'instance_count':len(v),'contexts':v} for k,v in sorted(contexts.items())]

def retrieve(definition, canonical_pool, embedder, top_k=5):
    query=definition['raw_label']+' '+definition['definition']
    return retrieve_candidates(query,canonical_pool,top_k=top_k,embed_fn=embedder)

def apply_incremental_definitions(existing, additions, define_one):
    """Define only previously unseen context keys; existing keys remain immutable."""
    known={x['context_key'] for x in existing}; created=[]
    for item in additions:
        if item['context_key'] in known: continue
        result=define_one(item); result['context_key']=item['context_key'];created.append(result);known.add(item['context_key'])
    return list(existing)+created

def canonicalize_incremental(existing_mappings, additions, judge):
    """Reuse explicit equivalent targets only; uncertain/related items stay separate."""
    result=list(existing_mappings); by_id={m.get('canonical_id'):m for m in result if m.get('canonical_id')}
    for item in additions:
        decision=judge(item,result)
        if decision.get('decision')=='equivalent' and decision.get('canonical_id') not in by_id:
            decision={'decision':'unmapped','canonical_id':None,'reason':'invalid_or_unknown_equivalence_target'}
        result.append({**item,**decision,'review_status':'proposed_incremental'})
        if decision.get('canonical_id'):by_id[decision['canonical_id']]=result[-1]
    return result
