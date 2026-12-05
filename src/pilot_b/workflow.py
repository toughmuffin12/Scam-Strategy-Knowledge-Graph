from __future__ import annotations
import json,hashlib,pathlib
import numpy as np
from sskg_construction.definitions import collect_definition_contexts,prompt_context_sample,validate_definition
from sskg_construction.canonicalize import retrieve_candidates,apply_mappings
from sskg_construction.pipeline import apply_refinement
from sskg_construction.llm_client import LLMCallError
from sskg_construction.validate import validate_graph
from pilot_b.batching import pack_token_batches

def apply_mappings_preserving_input(graph,mappings):
    """Apply only canonical-ID annotations while leaving source assertions intact."""
    by_key={(m['semantic_class'],m['raw_label'],m.get('context_key','')):m for m in mappings}
    canonical_ids={m.get('canonical_id') for m in mappings if m.get('canonical_id')}
    out={**graph,'nodes':[dict(n) for n in graph.get('nodes',[])],'edges':[dict(e) for e in graph.get('edges',[])]}
    node_by_id={n.get('node_id'):n for n in out['nodes']}
    for node in out['nodes']:
        cls='event_type' if node.get('node_class')=='Event' else 'entity_type';raw=node.get('event_type_raw' if cls=='event_type' else 'entity_type_raw')
        mapping=by_key.get((cls,raw,f'{cls}::{raw}::'));node['canonical_type_id']=None
        if mapping and mapping.get('decision') not in {'uncertain','unmapped','unresolved_invalid_candidate'} and mapping.get('canonical_id'):
            if mapping['canonical_id'] not in canonical_ids:raise ValueError('canonical_mapping_target_missing')
            node['canonical_type_id']=mapping['canonical_id']
    for edge in out['edges']:
        edge['canonical_predicate_id']=None;src=node_by_id.get(edge.get('source_id'));dst=node_by_id.get(edge.get('target_id'))
        if not src or not dst:continue
        sig=f"{src.get('node_class')}>{dst.get('node_class')}";cls='semantic_role' if edge.get('relation_family')=='semantic_role' else 'relation_predicate'
        mapping=by_key.get((cls,edge.get('predicate_raw'),f"{cls}::{edge.get('predicate_raw')}::{sig}"))
        if mapping and mapping.get('decision') not in {'uncertain','unmapped','unresolved_invalid_candidate'} and mapping.get('canonical_id'):
            if mapping['canonical_id'] not in canonical_ids:raise ValueError('canonical_mapping_target_missing')
            edge['canonical_predicate_id']=mapping['canonical_id']
    return out

def bind_definition_context_ids(definition,sampled_contexts):
    """Resolve only deterministic references and log every recovery."""
    key=definition.get('context_key');allowed={x['instance_id'] for x in sampled_contexts.get(key,[])};changes=[];bound=[]
    for value in definition.get('evidence_context_ids',[]):
        if value in allowed:bound.append(value);continue
        matches=sorted(x for x in allowed if isinstance(value,str) and len(value)>=16 and x.startswith(value))
        if len(matches)==1:
            bound.append(matches[0]);changes.append({'context_key':key,'original_id':value,'bound_id':matches[0],'rule':'unique_exact_prefix_min_16_chars'});continue
        # With a single supplied instance and a single citation, the context
        # key has exactly one possible target. Never use this rule for a set.
        if not matches and len(allowed)==1 and len(definition.get('evidence_context_ids',[]))==1:
            only=next(iter(allowed));bound.append(only);changes.append({'context_key':key,'original_id':value,'bound_id':only,'rule':'sole_supplied_context_single_citation'});continue
        raise ValueError('definition_evidence_context_id_unresolved:'+str(value))
    definition['evidence_context_ids']=bound
    return changes

def align_decision_batch(expected_ids,rows,batch_key):
    """Use a decision only when exactly one was returned; otherwise abstain."""
    by_id={}
    for row in rows:by_id.setdefault(row.get('raw_id'),[]).append(row)
    aligned=[];audit=[];expected=set(expected_ids)
    for raw_id in expected_ids:
        matches=by_id.get(raw_id,[])
        if len(matches)==1:aligned.append(matches[0]);continue
        reason='decision_missing' if not matches else 'duplicate_decisions_for_raw_id'
        aligned.append({'raw_id':raw_id,'decision':'uncertain','chosen_canonical_id':None,
                        'rationale':'No unique decision was returned; retained separately without an equivalence mapping.'})
        audit.append({'batch':batch_key,'raw_id':raw_id,'normalization':reason,'returned_count':len(matches)})
    for raw_id,values in by_id.items():
        if raw_id not in expected:audit.append({'batch':batch_key,'raw_id':raw_id,'normalization':'unexpected_raw_id_ignored','returned_count':len(values)})
    return aligned,audit

class PilotBWorkflow:
    """Resumable Stage 2-4 workflow. Provider owns serialized requests and raw-response persistence."""
    def __init__(self,provider,embedder,schema_dir,output_dir,definition_token_budget=18000,judgment_token_budget=12000):
        self.provider=provider;self.embedder=embedder;self.schema_dir=pathlib.Path(schema_dir);self.out=pathlib.Path(output_dir);self.definition_token_budget=definition_token_budget;self.judgment_token_budget=judgment_token_budget;self.out.mkdir(parents=True,exist_ok=True)
    def save(self,name,obj):
        p=self.out/name;p.parent.mkdir(parents=True,exist_ok=True);p.write_text(json.dumps(obj,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
    def cached_call(self,stage,payload,key):
        p=self.out/(key+'.json')
        if p.exists():return json.loads(p.read_text(encoding='utf-8'))
        result=self.provider(stage,payload,key);self.save(key+'.json',result);return result
    def define(self,graphs,keys=None,prefix='stage2'):
        contexts=collect_definition_contexts(graphs);self.save(prefix+'/definition_contexts_full.json',contexts)
        sampled=prompt_context_sample(contexts,max_per_key=8,max_excerpt_chars=500)
        self.save(prefix+'/definition_prompt_contexts.json',sampled)
        items=[{'context_key':k,'instances':sampled[k]} for k in sorted(sampled) if keys is None or k in keys]
        batches=pack_token_batches(items,self.definition_token_budget,render=lambda x:json.dumps(x,ensure_ascii=False),fixed_overhead=2500)
        found={};normalization_audit=[]
        for i,batch in enumerate(batches):
            payload={'contexts':json.dumps({x['context_key']:x['instances'] for x in batch},ensure_ascii=False,indent=2)}
            response=self.cached_call('define',payload,f'{prefix}/definition_batch_{i+1:03d}')
            expected={x['context_key'] for x in batch};got=[x.get('context_key') for x in response.get('definitions',[])]
            if len(got)!=len(set(got)) or set(got)!=expected:raise ValueError('definition_batch_coverage_mismatch')
            # Work on a response copy; the provider's raw/parsed response remains immutable.
            response=json.loads(json.dumps(response,ensure_ascii=False))
            for d in response['definitions']:
                normalization_audit.extend(bind_definition_context_ids(d,sampled))
                errors=validate_definition(d,contexts)
                if errors:raise ValueError('invalid_definition:'+','.join(errors))
                supplied={x['instance_id'] for x in sampled[d['context_key']]}
                if not set(d.get('evidence_context_ids',[]))<=supplied:raise ValueError('definition_evidence_context_not_supplied')
                found[d['context_key']]=d
        if set(found)!={x['context_key'] for x in items}:raise ValueError('definition_coverage_mismatch')
        result={'definitions':[found[k] for k in sorted(found)],'contexts':contexts};self.save(prefix+'/semantic_definition_registry.json',result);self.save(prefix+'/definition_reference_normalization_audit.json',normalization_audit);return result
    def canonicalize(self,definitions,existing_mappings=None,existing_canonical=None,prefix='stage3',replace_keys=None):
        prior=list(existing_mappings or []);canonical=list(existing_canonical or []);replace_keys=set(replace_keys or [])
        prior_keys={m['context_key'] for m in prior}-replace_keys
        newdefs=[d for d in definitions if d['context_key'] not in prior_keys]
        # Candidate pool includes all new type hypotheses so batching does not prevent same-batch comparisons.
        own={d['context_key']:'can:'+hashlib.sha256((d['semantic_class']+'|'+d['context_key']).encode()).hexdigest()[:24] for d in newdefs}
        pool=list(canonical)+[{'canonical_id':own[d['context_key']],'raw_id':d['context_key'],'semantic_class':d['semantic_class'],'signature':d['context_key'].rsplit('::',1)[-1],'raw_label':d['raw_label'],'definition':d['definition']} for d in newdefs]
        retrieval_jobs=[];embedding_texts=[]
        for d in newdefs:
            cls=d['semantic_class'];sig=d['context_key'].rsplit('::',1)[-1]
            candidates=[x for x in pool if x['canonical_id']!=own[d['context_key']] and x.get('semantic_class')==cls and x.get('signature','')==sig]
            query=d['raw_label']+' '+d['definition'];embedding_texts.append(query)
            for c in candidates:embedding_texts.append(c.get('raw_label','')+' '+c.get('definition',''))
            retrieval_jobs.append((d,candidates,query))
        # Batch and deduplicate all query/candidate vectors once. Calling the
        # disk-backed embedder inside each pairwise score would rewrite its
        # growing cache thousands of times while producing identical vectors.
        unique_texts=list(dict.fromkeys(embedding_texts));vectors=dict(zip(unique_texts,self.embedder(unique_texts))) if unique_texts else {}
        tasks=[]
        for d,candidates,query in retrieval_jobs:
            qvec=vectors[query]
            ranked=sorted(({'candidate':c,'score':float(np.dot(qvec,vectors[c.get('raw_label','')+' '+c.get('definition','')])),'retrieval_method':'embedding_candidate_only'} for c in candidates),key=lambda x:(-x['score'],x['candidate'].get('canonical_id','')))[:5]
            shortlist=ranked
            tasks.append({'raw_id':d['context_key'],'semantic_class':d['semantic_class'],'raw_label':d['raw_label'],'definition':d['definition'],'domain':d.get('domain',[]),'range':d.get('range',[]),'candidates':[{'canonical_id':x['candidate']['canonical_id'],'definition':x['candidate']['definition'],'raw_label':x['candidate'].get('raw_label',''),'score':float(x['score'])} for x in shortlist]})
        # With no retrieved alternative there is nothing to judge: retain the term
        # as a new canonical entry, matching the original Stage 3 seed behavior.
        decisions={x['raw_id']:{'raw_id':x['raw_id'],'decision':'distinct','chosen_canonical_id':None,
                                'rationale':'No candidate survived top-5 retrieval; retained as a separate canonical entry.'}
                   for x in tasks if not x['candidates']}
        judge_tasks=[x for x in tasks if x['candidates']]
        batches=pack_token_batches(judge_tasks,self.judgment_token_budget,render=lambda x:json.dumps(x,ensure_ascii=False),fixed_overhead=2200);decision_audit=[]
        for i,batch in enumerate(batches):
            response=self.cached_call('canonicalize_batch',{'items':json.dumps(batch,ensure_ascii=False)},f'{prefix}/judgment_batch_{i+1:03d}')
            rows,batch_audit=align_decision_batch([x['raw_id'] for x in batch],response.get('decisions',[]),f'{prefix}/judgment_batch_{i+1:03d}');decision_audit.extend(batch_audit)
            got=[x.get('raw_id') for x in rows]
            if set(got)!={x['raw_id'] for x in batch}:raise ValueError('judgment_batch_alignment_failure')
            taskmap={x['raw_id']:x for x in batch}
            for x in rows:
                if x['decision'] not in {'equivalent','related','broader','narrower','inverse','distinct','uncertain'}:raise ValueError('invalid_judgment')
                if x['decision']=='equivalent' and x.get('chosen_canonical_id') not in {c['canonical_id'] for c in taskmap[x['raw_id']]['candidates']}:
                    # Preserve the model response as an auditable unresolved
                    # mapping. Never merge to a candidate the model did not see.
                    bad=x.get('chosen_canonical_id');x['decision']='unresolved_invalid_candidate';x['chosen_canonical_id']=None
                    x['rationale']=str(x.get('rationale',''))+' [Rejected mapping target not present in this item’s supplied top-5 candidates: '+str(bad)+']'
                    decision_audit.append({'batch':f'{prefix}/judgment_batch_{i+1:03d}','raw_id':x['raw_id'],'normalization':'equivalent_target_not_retrieved','rejected_target':bad})
                if x['decision']!='equivalent' and x.get('chosen_canonical_id') is not None:raise ValueError('non_equivalent_choice_must_be_null')
                decisions[x['raw_id']]=x
        # Check explicit pairwise contradictions before resolving equivalence components.
        parent={k:k for k in own}
        def find(x):
            if x not in parent:return None
            if parent[x]!=x:parent[x]=find(parent[x])
            return parent[x]
        for raw,dec in decisions.items():
            target=dec.get('chosen_canonical_id')
            target_raw=next((k for k,v in own.items() if v==target),None)
            if dec['decision']=='equivalent' and target_raw:
                a,b=find(raw),find(target_raw)
                if a!=b:parent[b]=a
        contradiction=[]
        for raw,dec in decisions.items():
            target_raw=next((k for k,v in own.items() if v==dec.get('chosen_canonical_id')),None)
            if target_raw and dec['decision'] in {'distinct','inverse','broader','narrower'} and find(raw)==find(target_raw):contradiction.append({'source':raw,'target':target_raw,'decision':dec['decision']})
        if contradiction:raise ValueError('equivalence_cluster_contradiction:'+json.dumps(contradiction))
        newmap=[];canon_by_id={x['canonical_id']:x for x in canonical}
        for d in newdefs:
            raw=d['context_key'];dec=decisions[raw];cid=None if dec['decision']=='unresolved_invalid_candidate' else (dec.get('chosen_canonical_id') if dec['decision']=='equivalent' else own[raw])
            if dec['decision']=='equivalent' and cid in own.values():
                target_raw=next(k for k,v in own.items() if v==cid);root=find(target_raw);cid=own[root]
            if cid and cid not in canon_by_id:
                entry={'canonical_id':cid,'semantic_class':d['semantic_class'],'definition':d['definition'],'raw_label':d['raw_label'],'member_raw_labels':[d['raw_label']],'signature':raw.rsplit('::',1)[-1]}
                if d['semantic_class']=='relation_predicate':entry.update({'domain':d.get('domain',[]),'range':d.get('range',[]),'direction_note':'Directed from source to target; original direction remains on every instance.'})
                canon_by_id[cid]=entry
            elif cid:
                if d['raw_label'] not in canon_by_id[cid].setdefault('member_raw_labels',[]):canon_by_id[cid]['member_raw_labels'].append(d['raw_label'])
            newmap.append({'context_key':raw,'raw_label':d['raw_label'],'semantic_class':d['semantic_class'],'decision':dec['decision'],'canonical_id':cid,'rationale':dec['rationale'],'review_status':'proposed'})
        mappings=[m for m in prior if m['context_key'] not in {x['context_key'] for x in newmap}]+newmap
        canonical=list(canon_by_id.values());registry={'schema_version':'sskg_canonical_schema_v0.1','types':[x for x in canonical if x['semantic_class']!='relation_predicate'],'predicates':[x for x in canonical if x['semantic_class']=='relation_predicate'],'mappings':mappings}
        self.save(prefix+'/canonicalization_decision_normalization_audit.json',decision_audit)
        self.save(prefix+'/canonical_vocabulary.json',registry);self.save(prefix+'/semantic_mapping_registry.json',mappings)
        return {'canonical':canonical,'mappings':mappings}
    def refine_and_finalize(self,graphs,narratives,definitions,mapping_result):
        pre=[];post=[];patchlogs=[];delta=[];refinement_failures=[]
        for g in graphs:
            rid=str(g['report_id']);key='stage4/refinement_'+rid
            input_errors=validate_graph(g,narratives[rid],self.schema_dir)
            current=apply_mappings_preserving_input(g,mapping_result['mappings'])
            if input_errors:
                failure={'report_id':rid,'failure_type':'invalid_stage1_graph','detail':input_errors,'request_key':None,'fallback':'preserved source graph with canonical IDs; refinement not requested'}
                self.save('stage4/refinement_failures/'+rid+'.json',failure);refinement_failures.append(failure)
                refined=current;log=[{'operation':'SKIP_REFINEMENT','reason':'invalid_stage1_graph','errors':input_errors}]
                self.save('stage4/pre_refinement/'+rid+'.json',current);self.save('stage4/post_refinement/'+rid+'.json',refined);self.save('stage4/patch_log/'+rid+'.json',log)
                pre.append(current);post.append(refined);patchlogs.append(log)
                continue
            try:
                response=self.cached_call('refinement',{'narrative':narratives[rid],'graph':json.dumps(current,ensure_ascii=False)},key)
                refined,log=apply_refinement(current,response,narratives[rid],self.schema_dir)
            except LLMCallError:
                raise
            except Exception as exc:
                failure={'report_id':rid,'failure_type':type(exc).__name__,'detail':str(exc),'request_key':key,'fallback':'preserved canonicalized pre-refinement graph; refinement not applied'}
                self.save('stage4/refinement_failures/'+rid+'.json',failure);refinement_failures.append(failure)
                refined=json.loads(json.dumps(current,ensure_ascii=False));refined['status']='partial'
                refined.setdefault('unresolved',[]).append({'stage':'refinement','record_type':'stage','reason':'refinement_transaction_rejected','raw_record':{'failure_type':type(exc).__name__,'detail':str(exc)},'related_ids':[]})
                log=[{'operation':'REJECT_TRANSACTION','reason':'refinement_transaction_rejected','detail':str(exc)}]
            self.save('stage4/pre_refinement/'+rid+'.json',current);self.save('stage4/post_refinement/'+rid+'.json',refined);self.save('stage4/patch_log/'+rid+'.json',log)
            before=collect_definition_contexts([current]);after=collect_definition_contexts([refined])
            # New instances of an already-known type do not cause redundant
            # definition work. A changed type key or changed semantic portrayal
            # of an existing instance does.
            changed=set(after)-set(before)
            for k in set(after)&set(before):
                old={x['instance_id']:x for x in before[k]};new={x['instance_id']:x for x in after[k]}
                if any(i in old and (old[i].get('description')!=new[i].get('description') or old[i].get('domain_class')!=new[i].get('domain_class') or old[i].get('range_class')!=new[i].get('range_class')) for i in new):changed.add(k)
            delta.extend({'report_id':rid,'context_key':k} for k in sorted(changed));pre.append(current);post.append(refined);patchlogs.append(log)
            errors=validate_graph(refined,narratives[rid],self.schema_dir)
            if errors:raise ValueError('refined_graph_invalid:'+rid+':'+json.dumps(errors))
        self.save('stage4/semantic_delta.json',delta)
        changed_keys={x['context_key'] for x in delta}
        if changed_keys:
            incremental=self.define(post,keys=changed_keys,prefix='incremental/stage2')
            mapping_result=self.canonicalize(incremental['definitions'],mapping_result['mappings'],mapping_result['canonical'],prefix='incremental/stage3',replace_keys=changed_keys)
        final=[]
        for g in post:
            out=apply_mappings_preserving_input(g,mapping_result['mappings'])
            # Remove only the temporary closure marker after incremental mapping
            # has produced a decision (including a deliberate uncertain decision).
            out['unresolved']=[x for x in out.get('unresolved',[]) if not (x.get('stage')=='canonicalization' and x.get('reason')=='canonicalization_pending_for_refined_records')]
            errors=validate_graph(out,narratives[g['report_id']],self.schema_dir)
            self.save('final_graphs/'+str(g['report_id'])+'.json',out);self.save('final_validation/'+str(g['report_id'])+'.json',{'structural_valid':not bool(errors),'errors':errors,'semantic_reviewed_by_human':False});final.append(out)
        self.save('incremental/canonicalization_log.json',mapping_result)
        self.save('stage4/refinement_failure_manifest.json',refinement_failures)
        return final,patchlogs,delta,mapping_result
    def run(self,graphs,narratives):
        vocab=self.define(graphs);mapping=self.canonicalize(vocab['definitions']);final,patches,delta,mapping=self.refine_and_finalize(graphs,narratives,vocab['definitions'],mapping)
        return {'vocabulary':vocab,'mapping':mapping,'final_graphs':final,'patch_logs':patches,'semantic_delta':delta}
