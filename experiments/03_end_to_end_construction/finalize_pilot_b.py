from __future__ import annotations
import csv,hashlib,json,pathlib,zipfile
from collections import Counter
import networkx as nx

ROOT=pathlib.Path(__file__).resolve().parents[2]
OUT=ROOT/'outputs'/'pilot_b_end_to_end_attempt10'
STAGE1=ROOT/'outputs'/'pilot_A_process_aware_joint_v1_attempt02'/'gpt_6_luna'/'joint'
EXP=pathlib.Path(__file__).resolve().parent
REPORTS=['395918','1063136','329894','211509','817746','962349','563227','950555','557279','863563']

def readj(p):return json.loads(pathlib.Path(p).read_text(encoding='utf-8'))
def writej(p,x):
 p=pathlib.Path(p);p.parent.mkdir(parents=True,exist_ok=True);p.write_text(json.dumps(x,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
def sha(b):return hashlib.sha256(b).hexdigest()
def node_counts(g):return Counter(n.get('node_class','UNKNOWN') for n in g.get('nodes',[]))
def edge_counts(g):
 by={n['node_id']:n for n in g.get('nodes',[])};c=Counter()
 for e in g.get('edges',[]):
  s=by.get(e.get('source_id'),{}).get('node_class','INVALID');t=by.get(e.get('target_id'),{}).get('node_class','INVALID')
  c[f'{s}_to_{t}']+=1
 return c
def by_node_class(g,node_id):
 for node in g.get('nodes',[]):
  if node.get('node_id')==node_id:return node.get('node_class')
 return 'INVALID'
def graph_shape(g):
 nodes=g.get('nodes',[]);edges=g.get('edges',[]);by={n['node_id']:n for n in nodes}
 full=nx.Graph();full.add_nodes_from(n['node_id'] for n in nodes)
 ev=nx.Graph();ev.add_nodes_from(n['node_id'] for n in nodes if n.get('node_class')=='Event')
 for e in edges:
  s,t=e.get('source_id'),e.get('target_id')
  if s in by and t in by:
   full.add_edge(s,t)
   if by[s].get('node_class')=='Event' and by[t].get('node_class')=='Event':ev.add_edge(s,t)
 fcomps=list(nx.connected_components(full));ecomps=list(nx.connected_components(ev));ec=len(ev)
 return {'full_wcc':len(fcomps),'event_wcc':len(ecomps),'isolated_event_ratio':sum(1 for n in ev if ev.degree(n)==0)/ec if ec else 0.0,'largest_event_component_ratio':max(map(len,ecomps),default=0)/ec if ec else 0.0,'event_subgraph_connected':bool(ec and len(ecomps)==1)}
def rel_sig(e):return {k:e.get(k) for k in ('source_id','target_id','predicate_raw','relation_family','temporal_kind','description','certainty','evidence')}

def main():
 rows=[];family=[];changes=[];all_files=[]
 execution=readj(OUT/'execution_state.json');usage=readj(OUT/'API_USAGE_SUMMARY.json');config=readj(OUT/'EXPERIMENT_CONFIGURATION.json')
 refinement_fail={x['report_id']:x for x in readj(OUT/'stage4/refinement_failure_manifest.json')}
 for rid in REPORTS:
  base=readj(STAGE1/rid/'raw_graph.json');final=readj(OUT/'final_graphs'/f'{rid}.json');pre=readj(OUT/'stage4/pre_refinement'/f'{rid}.json') if (OUT/'stage4/pre_refinement'/f'{rid}.json').exists() else base
  narrative=(STAGE1/rid/'input'/'narrative.txt').open('r',encoding='utf-8',newline='').read()
  pass1=readj(STAGE1/rid/'intermediate'/'pass1_output.json');pass2=readj(STAGE1/rid/'intermediate'/'pass2_output.json')
  bc=node_counts(base);fc=node_counts(final);bec=edge_counts(base);fec=edge_counts(final)
  bm=Counter(e.get('relation_family','other') for e in base.get('edges',[]));fm=Counter(e.get('relation_family','other') for e in final.get('edges',[]))
  bshape=graph_shape(base);fshape=graph_shape(final)
  nmap=sum(bool(n.get('canonical_type_id')) for n in final.get('nodes',[]));emap=sum(bool(e.get('canonical_predicate_id')) for e in final.get('edges',[]))
  status='failed' if refinement_fail.get(rid,{}).get('failure_type')=='invalid_stage1_graph' else 'rejected' if rid in refinement_fail else 'applied'
  p1events=pass1.get('events',[]);p1ids={x.get('local_id') for x in p1events};assembled_ids={n.get('local_id') for n in base.get('nodes',[]) if n.get('node_class')=='Event'}
  retained=len(p1ids&assembled_ids)
  # Measure relation retention against Pass 2 event-to-event records only.
  # Counting every assembled edge here would include Pass 1 role edges and can
  # produce a misleading value greater than 1.0. The builder preserves each
  # accepted Pass 2 relation's local_id as provenance.source_local_id.
  event_relation_families={'temporal','interaction','dependency','causal'}
  pass2_event_relations=[r for r in pass2.get('relations',[]) if r.get('relation_family') in event_relation_families]
  assembled_relation_ids={e.get('provenance',{}).get('source_local_id') for e in base.get('edges',[])
                           if e.get('provenance',{}).get('stage')=='pass2'
                           and e.get('relation_family') in event_relation_families
                           and by_node_class(base,e.get('source_id'))=='Event'
                           and by_node_class(base,e.get('target_id'))=='Event'}
  retained_relation_records=sum(1 for r in pass2_event_relations if r.get('local_id') in assembled_relation_ids)
  rel_before=len(pass2_event_relations);rel_after=retained_relation_records
  rows.append({'report_id':rid,'stage1_status':base.get('status'),'refinement_status':status,'validation_status':'passed' if not readj(OUT/'final_validation'/f'{rid}.json').get('errors') else 'failed','stage1_events':bc['Event'],'stage1_entities':bc['Entity'],'final_events':fc['Event'],'final_entities':fc['Entity'],'stage1_edges':len(base.get('edges',[])),'final_edges':len(final.get('edges',[])),'final_unresolved':len(final.get('unresolved',[])),'canonical_type_assignments':nmap,'canonical_predicate_assignments':emap,'pass1_event_records':len(p1events),'assembled_pass1_event_matches':retained,'event_assembly_retention_rate':retained/len(p1events) if p1events else None,'pass2_event_relation_records':rel_before,'assembled_pass2_event_relations':rel_after,'relation_assembly_retention_rate':rel_after/rel_before if rel_before else None,'event_event_edges_before':bec['Event_to_Event'],'event_event_edges_after':fec['Event_to_Event'],'event_entity_edges_before':bec['Event_to_Entity'],'event_entity_edges_after':fec['Event_to_Entity'],'entity_entity_edges_before':bec['Entity_to_Entity'],'entity_entity_edges_after':fec['Entity_to_Entity'],'full_wcc_before':bshape['full_wcc'],'full_wcc_after':fshape['full_wcc'],'event_wcc_before':bshape['event_wcc'],'event_wcc_after':fshape['event_wcc'],'isolated_event_ratio_before':bshape['isolated_event_ratio'],'isolated_event_ratio_after':fshape['isolated_event_ratio'],'largest_event_component_ratio_before':bshape['largest_event_component_ratio'],'largest_event_component_ratio_after':fshape['largest_event_component_ratio'],'event_subgraph_connected_before':bshape['event_subgraph_connected'],'event_subgraph_connected_after':fshape['event_subgraph_connected'],'narrative_sha256':final.get('narrative_sha256')})
  for stage,counts in [('stage1',bm),('final',fm)]:
   for relation_family,count in sorted(counts.items()):family.append({'report_id':rid,'graph_stage':stage,'relation_family':relation_family,'count':count})
  be={e['edge_id']:e for e in base.get('edges',[])};fe={e['edge_id']:e for e in final.get('edges',[])}
  for eid in sorted(set(be)|set(fe)):
   a=be.get(eid);b=fe.get(eid)
   if a is None:kind='added';before={};after=rel_sig(b)
   elif b is None:kind='removed';before=rel_sig(a);after={}
   elif rel_sig(a)!=rel_sig(b):kind='modified';before=rel_sig(a);after=rel_sig(b)
   elif a.get('canonical_predicate_id')!=b.get('canonical_predicate_id'):kind='canonical_mapping_assigned';before={'canonical_predicate_id':a.get('canonical_predicate_id')};after={'canonical_predicate_id':b.get('canonical_predicate_id')}
   else:continue
   changes.append({'report_id':rid,'edge_id':eid,'change_kind':kind,'before':json.dumps(before,ensure_ascii=False),'after':json.dumps(after,ensure_ascii=False),'refinement_status':status})
 with (OUT/'PER_REPORT_COMPARISON.csv').open('w',newline='',encoding='utf-8') as f:
  w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
 with (OUT/'STRUCTURAL_COMPARISON.csv').open('w',newline='',encoding='utf-8') as f:
  cols=['report_id','stage1_events','final_events','stage1_entities','final_entities','stage1_edges','final_edges','event_event_edges_before','event_event_edges_after','event_entity_edges_before','event_entity_edges_after','entity_entity_edges_before','entity_entity_edges_after','event_assembly_retention_rate','pass2_event_relation_records','assembled_pass2_event_relations','relation_assembly_retention_rate','full_wcc_before','full_wcc_after','event_wcc_before','event_wcc_after','isolated_event_ratio_before','isolated_event_ratio_after','largest_event_component_ratio_before','largest_event_component_ratio_after','event_subgraph_connected_before','event_subgraph_connected_after','refinement_status','validation_status']
  w=csv.DictWriter(f,fieldnames=cols);w.writeheader();w.writerows([{k:r.get(k) for k in cols} for r in rows])
 with (OUT/'RELATION_FAMILY_COMPARISON.csv').open('w',newline='',encoding='utf-8') as f:
  w=csv.DictWriter(f,fieldnames=['report_id','graph_stage','relation_family','count']);w.writeheader();w.writerows(family)
 with (OUT/'RELATION_CHANGE_INVENTORY.csv').open('w',newline='',encoding='utf-8') as f:
  w=csv.DictWriter(f,fieldnames=['report_id','edge_id','change_kind','before','after','refinement_status']);w.writeheader();w.writerows(changes)
 decisions=readj(OUT/'FINAL_CANONICAL_SCHEMA.json').get('mappings',[]);dc=Counter(x.get('decision') for x in decisions)
 def_audit=readj(OUT/'stage2/definition_reference_normalization_audit.json')
 can_audit=readj(OUT/'stage3/canonicalization_decision_normalization_audit.json')
 # Request usage by stage uses already-reserved per-attempt accounting and observed token usage.
 with (OUT/'COST_COMPARISON.csv').open('w',newline='',encoding='utf-8') as f:
  w=csv.DictWriter(f,fieldnames=['stage','http_attempts','prompt_tokens_known','completion_tokens_known','known_usage_attempts','unknown_usage_attempts','actual_cost_usd','reserved_unknown_cost_usd']);w.writeheader()
  for stage,data in usage['stages'].items():w.writerow({'stage':stage,'http_attempts':data['http_attempts'],'prompt_tokens_known':data['prompt_tokens'],'completion_tokens_known':data['completion_tokens'],'known_usage_attempts':data['known_usage_attempts'],'unknown_usage_attempts':data['unknown_usage_attempts'],'actual_cost_usd':data['estimated_cost_usd'],'reserved_unknown_cost_usd':usage['budget_guard']['reserved_unknown_cost_usd'] if data['unknown_usage_attempts'] else 0})
 total_nodes=sum(r['final_events']+r['final_entities'] for r in rows);total_edges=sum(r['final_edges'] for r in rows)
 applied=sum(r['refinement_status']=='applied' for r in rows);rejected=sum(r['refinement_status']=='rejected' for r in rows);skipped=sum(r['refinement_status']=='failed' for r in rows)
 report=f'''# Pilot B End-to-End Results\n\n## Scope and outcome\n\nCompleted the Stage 2–4 workflow for all 10 frozen Process-Aware Stage 1 graphs. Final output graphs were exported for all reports. Stage 2 produced {len(readj(OUT/'FINAL_SEMANTIC_DEFINITIONS.json').get('definitions',[]))} semantic definitions. Stage 3 processed {len(decisions)} semantic contexts. Stage 4 refinements were applied for {applied} reports, rejected for {rejected} reports after a successful response failed local transaction/evidence checks, and skipped for {skipped} report whose frozen Stage 1 graph failed pre-refinement validation. These are execution outcomes, not semantic quality scores.\n\nThe final export contains {total_nodes} nodes and {total_edges} edges across 10 graphs. {sum(r['validation_status']=='passed' for r in rows)} graphs passed final structural validation; {sum(r['validation_status']=='failed' for r in rows)} did not. The latter retains its source graph and has validation errors recorded; it was not repaired.\n\n## Stage workflow and safeguards\n\n- Model: `{config['generation']['model']}`, reasoning `{config['generation']['reasoning_effort']}`, strict JSON Schema, no temperature/top-p or output-token limit sent.\n- Embeddings: local `{config['embedding']['model_id']}` on CPU; zero embedding API calls. Similarity candidates were generated in a deduplicated batch and top-5 filtered within the established semantic-class and endpoint signature.\n- Stage 2: {usage['stages'].get('stage2',{}).get('http_attempts',0)} HTTP attempts across token-aware definition batches.\n- Stage 3: {usage['stages'].get('stage3',{}).get('http_attempts',0)} HTTP attempts across batched judgments. {dc.get('unresolved_invalid_candidate',0)} proposed equivalence targets were absent from the supplied top-5 list and were rejected without merging; {dc.get('uncertain',0)} judgments remained uncertain; {sum(x['normalization']=='decision_missing' for x in can_audit)} judgment was absent and remained unmerged.\n- Incremental Stage 2–3 after refinement: {usage['stages'].get('incremental',{}).get('http_attempts',0)} attempts.\n- Stage 4: {usage['stages'].get('stage4',{}).get('http_attempts',0)} attempts including one earlier HTTP 400 schema-compatibility failure; the successful response for Report 395918 was also rejected locally because its evidence quote was not present verbatim.\n\nA const-only JSON Schema request incompatibility was fixed by inferring the equivalent explicit JSON type in the provider-specific strict schema. The authoritative graph validator and refinement schema remain unchanged. Batched embedding retrieval was vectorized to avoid repeated cache writes. Missing/duplicate canonical judgments abstain to `uncertain`; non-retrieved equivalence targets remain unmapped. Stage 2 context-ID corrections were limited to logged deterministic single-context or unique-prefix recovery; original raw responses remain unchanged.\n\n## Per-report refinement and validation\n\nSee `PER_REPORT_COMPARISON.csv` and `final_validation/<report_id>.json`. Refinement failures are recorded under `stage4/refinement_failures/`. Reports 395918 and 1063136 included evidence quotes not found in their original narrative; 329894 and 211509 returned records with invalid endpoints or assertion-source references; 817746 had an operation without a required target ID. Report 962349 had four pre-existing Stage 1 validation errors (one malformed unresolved record and three requested/promised-like events marked performed) and was not sent to Stage 4. The five rejected/one skipped graphs preserve their canonicalized pre-refinement content; no quote or endpoint repair was made.\n\n## Usage and runtime\n\n- HTTP attempts: {usage['total_http_attempts']} / {MAX_ATTEMPTS if (MAX_ATTEMPTS:=config['generation']['max_http_attempts_including_retries']) else 100}.\n- Prompt/completion tokens with usage: {usage['total_prompt_tokens']:,} / {usage['total_completion_tokens']:,}; one failed schema request had unknown usage.\n- Known estimated spend: ${usage['budget_guard']['actual_cost_usd']:.6f}; unknown-request reserve: ${usage['budget_guard']['reserved_unknown_cost_usd']:.6f}; combined exposure: ${usage['budget_guard']['actual_cost_usd']+usage['budget_guard']['reserved_unknown_cost_usd']:.6f} of the authorized $1.00.\n- Runtime: {execution['elapsed_seconds']:.1f} seconds for the final resumed attempt; earlier stopped attempts and their evidence are preserved in sibling attempt directories.\n\nThe estimate uses standard input/output rates of $0.10/$0.50 per million tokens and assumes no cached-input or batch discount. The reserve is accounting-only; it was not sent as a generation limit.\n\n## Graph learning smoke test\n\n`graph_learning_smoke.json` passed an R-GCN forward/backward smoke test on all 10 final exported graph objects, producing embeddings of shape {readj(OUT/'graph_learning_smoke.json')['embedding_shape']}. This was not model training, clustering, prediction, or a quality evaluation.\n\n## Interpretation and limitations\n\nThe run establishes that definition, batched canonicalization, refinement, incremental processing, final export, and a relation-aware encoder smoke test can be orchestrated under the approved limits. It does not establish semantic accuracy or improvement. Five report refinements were rejected, one was skipped for invalid frozen input, and only four were applied; the resulting graphs remain pending human semantic review. Canonicalization changes were conservative and several invalid model target IDs were deliberately left unmapped. No independent reference-based performance score is reported.\n'''
 (OUT/'PILOT_B_FINAL_REPORT.md').write_text(report,encoding='utf-8')
 manifest={'status':execution['status'],'report_ids':REPORTS,'configuration_sha256':config['configuration_sha256'],'reports':rows,'definition_count':len(readj(OUT/'FINAL_SEMANTIC_DEFINITIONS.json').get('definitions',[])),'canonical_mapping_count':len(decisions),'canonical_decisions':dict(dc),'definition_reference_normalizations':def_audit,'canonicalization_response_normalizations':can_audit,'api_usage':usage,'execution_state':execution}
 writej(OUT/'EXECUTION_MANIFEST.json',manifest)
 # Hash all stable output files (excluding the hash manifest itself).
 for p in OUT.rglob('*'):
  if p.is_file() and p.name!='OUTPUT_HASH_MANIFEST.json':all_files.append({'path':p.relative_to(OUT).as_posix(),'sha256':sha(p.read_bytes()),'bytes':p.stat().st_size})
 writej(OUT/'OUTPUT_HASH_MANIFEST.json',{'algorithm':'SHA-256','file_count':len(all_files),'files':all_files})

 # Package reproducible sources, frozen Stage 1 baseline graph/text, and full run evidence.
 zip_path=ROOT/'SSKG_Pilot_B_End_to_End_Results.zip'
 if zip_path.exists():zip_path.unlink()
 with zipfile.ZipFile(zip_path,'w',compression=zipfile.ZIP_DEFLATED,compresslevel=6) as z:
  z.write(OUT/'PILOT_B_FINAL_REPORT.md','PILOT_B_FINAL_REPORT.md')
  z.write(OUT/'OUTPUT_HASH_MANIFEST.json','OUTPUT_HASH_MANIFEST.json')
  for p in OUT.rglob('*'):
   if p.is_file():z.write(p,('run/'+p.relative_to(OUT).as_posix()))
  for rid in REPORTS:
   base=STAGE1/rid
   for name in ('raw_graph.json','input/narrative.txt','stage1_status.json','intermediate/pass1_output.json','intermediate/pass2_output.json'):
    p=base/name
    if p.exists():z.write(p,f'baseline_stage1/{rid}/{name.replace(chr(92),"/")}')
  for p in [EXP/'run_pilot_b.py',EXP/'finalize_pilot_b.py',EXP/'src/pilot_b/workflow.py',EXP/'src/pilot_b/batching.py',EXP/'src/pilot_b/embedding_cache.py',EXP/'src/pilot_b/learning.py',EXP/'tests/test_pilot_b_offline.py',ROOT/'src/sskg_construction/schema_io.py']:
   z.write(p,'implementation/'+p.name if p.parent==EXP else 'implementation/'+p.relative_to(ROOT).as_posix())
  for p in [ROOT/'prompts/define_semantics.txt',ROOT/'prompts/refinement.txt',EXP/'prompts_canonical_judgments_batch.txt',ROOT/'schemas/definition_batch.schema.json',ROOT/'schemas/definition.schema.json',ROOT/'schemas/refinement_response.schema.json',EXP/'schemas_canonical_decisions_batch.schema.json']:
   z.write(p,'frozen_prompts_schemas/'+p.name)
 # Verify archive and write external checksum.
 with zipfile.ZipFile(zip_path) as z:
  bad=z.testzip()
  if bad:raise RuntimeError('zip_integrity_failure:'+bad)
  names=z.namelist()
  for rid in REPORTS:
   if f'run/final_graphs/{rid}.json' not in names:raise RuntimeError('packaged_final_graph_missing:'+rid)
 zip_hash=sha(zip_path.read_bytes());(ROOT/'SSKG_Pilot_B_End_to_End_Results.zip.sha256.txt').write_text(f'{zip_hash}  {zip_path.name}\n',encoding='ascii')
 print(json.dumps({'zip':str(zip_path),'zip_sha256':zip_hash,'reports':rows,'definitions':manifest['definition_count'],'canonical_decisions':dict(dc),'usage':usage},ensure_ascii=False,indent=2))

if __name__=='__main__':main()
