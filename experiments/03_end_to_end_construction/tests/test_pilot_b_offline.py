from pathlib import Path
import numpy as np
from pilot_b.learning import smoke
from pilot_b.embedding_cache import CachedSentenceEmbedder

def test_embedding_cache_deduplicates(tmp_path):
    e=CachedSentenceEmbedder('sentence-transformers/all-MiniLM-L6-v2',tmp_path/'e.json')
    x=e(['request payment','request payment','victim refuses']);assert x.shape==(3,384);assert len(e.cache)==2

def test_pyg_batch_forward_backward():
    def emb(xs):return np.ones((len(xs),8),dtype='float32')
    graphs=[]
    for i in range(2):
      graphs.append({'report_id':str(i),'nodes':[{'node_id':'e','node_class':'Event','label':'ask','description':'ask'}, {'node_id':'v','node_class':'Entity','label':'victim','description':'victim'}], 'edges':[{'source_id':'e','target_id':'v','predicate_raw':'semantic_role'}]})
    out,nt,et=smoke(graphs,emb);assert out.shape==(2,32);assert set(nt)=={'Event','Entity'}
from pilot_b.batching import pack_token_batches,token_count
from pilot_b.consistency import validate_equivalence_consistency

def test_token_batches_respect_budget():
    vals=[{'i':i,'txt':'short text'} for i in range(9)]
    batches=pack_token_batches(vals,35,fixed_overhead=5)
    assert sum(map(len,batches))==len(vals)
    assert all(sum(token_count(__import__('json').dumps(x,separators=(',',':')))+1 for x in b)+5<=35 for b in batches)

def test_equivalence_consistency_detects_conflict():
    ds=[{'raw_id':'a','decision':'equivalent','chosen_canonical_id':'b'}, {'raw_id':'b','decision':'equivalent','chosen_canonical_id':'a'}, {'raw_id':'a','decision':'inverse','chosen_canonical_id':'b'}]
    assert any(x['reason']=='non_equivalent_pair_in_same_equivalence_cluster' for x in validate_equivalence_consistency(ds))
import json
from pathlib import Path
from sskg_construction.definitions import collect_definition_contexts
from pilot_b.workflow import PilotBWorkflow,bind_definition_context_ids,align_decision_batch

def test_definition_context_id_binding_is_unique_and_audited():
    d={'context_key':'event_type::x::','evidence_context_ids':['event:1234567890abcdef']}
    rows={'event_type::x::':[{'instance_id':'event:1234567890abcdef9999'}]}
    audit=bind_definition_context_ids(d,rows)
    assert d['evidence_context_ids']==['event:1234567890abcdef9999']
    assert audit[0]['rule']=='unique_exact_prefix_min_16_chars'
    d={'context_key':'event_type::x::','evidence_context_ids':['malformed:model:id']}
    audit=bind_definition_context_ids(d,{'event_type::x::':[{'instance_id':'only:available:context'}]})
    assert d['evidence_context_ids']==['only:available:context']
    assert audit[0]['rule']=='sole_supplied_context_single_citation'
    d={'context_key':'event_type::x::','evidence_context_ids':['event:1234567890abcdef']}
    rows={'event_type::x::':[{'instance_id':'event:1234567890abcdef-a'},{'instance_id':'event:1234567890abcdef-b'}]}
    try:bind_definition_context_ids(d,rows)
    except ValueError as e:assert 'unresolved' in str(e)
    else:raise AssertionError('ambiguous ID prefix was accepted')

def test_canonicalizer_abstains_on_unretrieved_target(tmp_path):
    root=Path(__file__).resolve().parents[3]
    def provider(stage,payload,key):
        assert stage=='canonicalize_batch'
        item=json.loads(payload['items'])[0]
        return {'decisions':[{'raw_id':item['raw_id'],'decision':'equivalent','chosen_canonical_id':'can:not_in_candidates','rationale':'Bad fixture target.'}]}
    class Embed:
        def __call__(self,texts):
            import numpy as np
            return np.ones((len(texts),4),dtype='float32')
    wf=PilotBWorkflow(provider,Embed(),root/'schemas',tmp_path)
    definition={'context_key':'entity_type::x::','semantic_class':'entity_type','raw_label':'x','definition':'x means this entity','domain':[],'range':[]}
    prior=[{'context_key':'entity_type::old::','raw_label':'old','semantic_class':'entity_type','decision':'distinct','canonical_id':'can:allowed','rationale':'seed'}]
    canonical=[{'canonical_id':'can:allowed','semantic_class':'entity_type','signature':'','raw_label':'old','definition':'old entity'}]
    result=wf.canonicalize([definition],prior,canonical)
    mapping=next(x for x in result['mappings'] if x['context_key']==definition['context_key'])
    assert mapping['decision']=='unresolved_invalid_candidate' and mapping['canonical_id'] is None
    assert 'not present' in mapping['rationale']

def test_missing_or_duplicate_canonical_judgments_abstain():
    expected=['a','b','c']
    rows=[{'raw_id':'a','decision':'distinct','chosen_canonical_id':None,'rationale':'a'},
          {'raw_id':'b','decision':'equivalent','chosen_canonical_id':'x','rationale':'b'},
          {'raw_id':'b','decision':'distinct','chosen_canonical_id':None,'rationale':'duplicate'},
          {'raw_id':'extra','decision':'distinct','chosen_canonical_id':None,'rationale':'extra'}]
    aligned,audit=align_decision_batch(expected,rows,'batch')
    assert [x['raw_id'] for x in aligned]==expected
    assert all(x['decision']=='uncertain' and x['chosen_canonical_id'] is None for x in aligned[1:])
    assert {x['normalization'] for x in audit}=={'duplicate_decisions_for_raw_id','decision_missing','unexpected_raw_id_ignored'}

def test_refinement_evidence_failure_is_recorded_without_losing_graph(tmp_path):
    root=Path(__file__).resolve().parents[3]
    graph=json.loads((root/'examples/synthetic_incident_graph.json').read_text(encoding='utf-8'))
    narrative=(root/'examples/synthetic_narrative.txt').read_text(encoding='utf-8')
    def provider(stage,payload,key):
        if stage=='define':
            defs=[]
            for k,rows in json.loads(payload['contexts']).items():
                cls,label,_=k.split('::');dom=list(dict.fromkeys(x['domain_class'] for x in rows if x.get('domain_class')));ran=list(dict.fromkeys(x['range_class'] for x in rows if x.get('range_class')))
                defs.append({'definition_id':'mock:'+k,'context_key':k,'semantic_class':cls,'raw_label':label,'definition':'Observed meaning.','domain':dom,'range':ran,'positive_examples':['example'],'near_miss_distinctions':['Distinct senses remain separate.'],'evidence_context_ids':[x['instance_id'] for x in rows[:1]],'uncertainty':'low'})
            return {'definitions':defs}
        if stage=='canonicalize_batch':return {'decisions':[{'raw_id':x['raw_id'],'decision':'distinct','chosen_canonical_id':None,'rationale':'Keep separate.'} for x in json.loads(payload['items'])]}
        if stage=='refinement':
            e=next(n for n in json.loads(payload['graph'])['nodes'] if n['node_class']=='Event');bad={'quote':'invented unsupported quote'}
            rec=dict(e);rec.update({'node_id':'__PROGRAM_ASSIGNED__','local_id':'invalid','provenance':{'stage':'__PROGRAM_ASSIGNED__','source_local_id':'__PROGRAM_ASSIGNED__','response_sha256':'__PROGRAM_ASSIGNED__'},'evidence':[bad]})
            return {'operations':[{'operation':'ADD','target_id':None,'record':rec,'reason':'Fixture invalid evidence.','evidence':[bad]}],'unresolved':[]}
        raise AssertionError(stage)
    class Embed:
        def __call__(self,texts):
            import numpy as np
            return np.ones((len(texts),8),dtype='float32')
    wf=PilotBWorkflow(provider,Embed(),root/'schemas',tmp_path)
    result=wf.run([graph],{graph['report_id']:narrative})
    final=result['final_graphs'][0]
    assert len(final['nodes'])==len(graph['nodes']) and final['edges']
    assert any(x.get('reason')=='refinement_transaction_rejected' for x in final['unresolved'])
    failure=json.loads((tmp_path/f"stage4/refinement_failures/{graph['report_id']}.json").read_text(encoding='utf-8'))
    assert failure['failure_type']=='EvidenceError'

def test_mocked_stage2_4_end_to_end(tmp_path):
    root=Path(__file__).resolve().parents[3]
    graph=json.loads((root/'examples/synthetic_incident_graph.json').read_text(encoding='utf-8'))
    narrative=(root/'examples/synthetic_narrative.txt').read_text(encoding='utf-8')
    contexts=collect_definition_contexts([graph])
    def provider(stage,payload,key):
        if stage=='define':
            raw=json.loads(payload['contexts']); defs=[]
            for k,rows in raw.items():
                cls,label,sig=k.split('::');domain=[];range_=[]
                for x in rows:
                    if x.get('domain_class') and x['domain_class'] not in domain:domain.append(x['domain_class'])
                    if x.get('range_class') and x['range_class'] not in range_:range_.append(x['range_class'])
                defs.append({'definition_id':'mock:'+str(len(defs)),'context_key':k,'semantic_class':cls,'raw_label':label,'definition':'Mock definition grounded in supplied contexts.','domain':domain,'range':range_,'positive_examples':[x.get('description','') for x in rows[:1]],'near_miss_distinctions':['Distinct from neighboring labels unless definitions are substitutable.'],'evidence_context_ids':[x['instance_id'] for x in rows[:8]],'uncertainty':'medium'})
            return {'definitions':defs}
        if stage=='canonicalize_batch':
            items=json.loads(payload['items']);return {'decisions':[{'raw_id':x['raw_id'],'decision':'distinct','chosen_canonical_id':None,'rationale':'Mock fixture keeps each type separate.'} for x in items]}
        if stage=='refinement':return {'operations':[],'unresolved':[]}
        raise AssertionError(stage)
    class IdentityEmbed:
        def __init__(self):self.calls=[]
        def __call__(self,texts):
            import numpy as np
            self.calls.append(list(texts))
            return np.ones((len(texts),8),dtype='float32')
    embedder=IdentityEmbed();wf=PilotBWorkflow(provider,embedder,root/'schemas',tmp_path,definition_token_budget=18000,judgment_token_budget=12000)
    result=wf.run([graph],{graph['report_id']:narrative})
    assert len(result['final_graphs'])==1
    final=result['final_graphs'][0]
    assert final['nodes'] and final['edges']
    assert not result['semantic_delta']
    assert len(embedder.calls)==1
    assert (tmp_path/'final_graphs'/f"{graph['report_id']}.json").exists()
    assert len(result['mapping']['mappings'])==len(contexts)

def test_mocked_refinement_delta_redefines_and_remaps_only_new_type(tmp_path):
    root=Path(__file__).resolve().parents[3]
    graph=json.loads((root/'examples/synthetic_incident_graph.json').read_text(encoding='utf-8'))
    narrative=(root/'examples/synthetic_narrative.txt').read_text(encoding='utf-8')
    calls=[]
    def provider(stage,payload,key):
        calls.append((stage,key))
        if stage=='define':
            defs=[]
            for k,rows in json.loads(payload['contexts']).items():
                cls,label,_=k.split('::');dom=list(dict.fromkeys(x['domain_class'] for x in rows if x.get('domain_class')));ran=list(dict.fromkeys(x['range_class'] for x in rows if x.get('range_class')))
                defs.append({'definition_id':'mock:'+k,'context_key':k,'semantic_class':cls,'raw_label':label,'definition':'Definition grounded in observed contexts.','domain':dom,'range':ran,'positive_examples':[x.get('description','') for x in rows[:1]],'near_miss_distinctions':['Preserve semantic distinctions.'],'evidence_context_ids':[x['instance_id'] for x in rows[:8]],'uncertainty':'low'})
            return {'definitions':defs}
        if stage=='canonicalize_batch':
            return {'decisions':[{'raw_id':x['raw_id'],'decision':'distinct','chosen_canonical_id':None,'rationale':'No exact equivalence asserted in fixture.'} for x in json.loads(payload['items'])]}
        if stage=='refinement':
            current=json.loads(payload['graph']); event=next(n for n in current['nodes'] if n['node_class']=='Event'); quote=event['evidence'][0]['quote']
            added=dict(event);added.update({'node_id':'__PROGRAM_ASSIGNED__','local_id':'refined_local_1','label':'Mock additional event','description':'A distinct event supported by this exact narrative span.','event_type_raw':'mock_refined_event','canonical_type_id':None,'evidence':[{'quote':quote}],'provenance':{'stage':'__PROGRAM_ASSIGNED__','source_local_id':'__PROGRAM_ASSIGNED__','response_sha256':'__PROGRAM_ASSIGNED__'}})
            return {'operations':[{'operation':'ADD','target_id':None,'record':added,'reason':'Fixture exercises a newly introduced semantic type.','evidence':[{'quote':quote}]}],'unresolved':[]}
        raise AssertionError(stage)
    class IdentityEmbed:
        def __call__(self,texts):
            import numpy as np
            return np.ones((len(texts),8),dtype='float32')
    wf=PilotBWorkflow(provider,IdentityEmbed(),root/'schemas',tmp_path,definition_token_budget=18000,judgment_token_budget=12000)
    result=wf.run([graph],{graph['report_id']:narrative})
    assert result['semantic_delta']
    final=result['final_graphs'][0]
    added=next(n for n in final['nodes'] if n.get('event_type_raw')=='mock_refined_event')
    assert added['canonical_type_id']
    assert any('incremental/stage2/definition_batch_' in key for _,key in calls)
    assert any(stage=='canonicalize_batch' and key.startswith('incremental/stage3/') for stage,key in calls)
    assert not any(x.get('reason')=='canonicalization_pending_for_refined_records' for x in final['unresolved'])
