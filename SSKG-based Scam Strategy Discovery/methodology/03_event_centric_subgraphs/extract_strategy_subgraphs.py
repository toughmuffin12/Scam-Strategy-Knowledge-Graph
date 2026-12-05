import json,hashlib,pathlib,collections,csv
import torch,networkx as nx
import matplotlib.pyplot as plt

ROOT=pathlib.Path(__file__).resolve().parents[2]
SRC=ROOT/"data/stage1_graph_learning/graphs"
OUT=ROOT/"results/03_subgraphs/reproduced"
def jhash(x):return hashlib.sha256(json.dumps(x,ensure_ascii=False,sort_keys=True,separators=(',',':')).encode()).hexdigest()
def dump(p,x):p.write_text(json.dumps(x,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
def load(p):return torch.load(p,map_location='cpu',weights_only=False)
def make_sub(g,method,center,eventset):
 nodes=g.node_attributes;edges=g.edge_attributes;node_ids=[n['node_id'] for n in nodes]
 ids=set(eventset)
 for i,n in enumerate(nodes):
  if n.get('node_class')=='Entity' and any((e['source_id']==n['node_id'] and e['target_id'] in {node_ids[x] for x in ids}) or (e['target_id']==n['node_id'] and e['source_id'] in {node_ids[x] for x in ids}) for e in edges):ids.add(i)
 # Keep original edge rows induced by selected event instances and their entity context.
 selected={node_ids[i] for i in ids};eidx=[i for i,e in enumerate(edges) if e['source_id'] in selected and e['target_id'] in selected]
 sig={'nodes':sorted((nodes[i].get('node_class'),nodes[i].get('label'),nodes[i].get('event_type_raw'),nodes[i].get('entity_type_raw'),nodes[i].get('realization_status'),nodes[i].get('polarity')) for i in ids),'edges':sorted((nodes.index(next(n for n in nodes if n['node_id']==edges[i]['source_id'])).__class__.__name__,edges[i].get('relation_family'),edges[i].get('predicate_raw'),nodes[next(k for k,n in enumerate(nodes) if n['node_id']==edges[i]['source_id'])].get('label'),nodes[next(k for k,n in enumerate(nodes) if n['node_id']==edges[i]['target_id'])].get('label')) for i in eidx)}
 return {'subgraph_id':'sg:'+jhash([method,str(g.report_id),node_ids[center],sorted(ids),eidx])[:24],'method':method,'report_id':str(g.report_id),'narrative_sha256':g.narrative_sha256,'center_event_id':node_ids[center],'center_node_index':center,'node_indices':sorted(ids),'edge_indices':eidx,'event_count':sum(nodes[i].get('node_class')=='Event' for i in ids),'entity_count':sum(nodes[i].get('node_class')=='Entity' for i in ids),'node_count':len(ids),'edge_count':len(eidx),'signature_hash':jhash(sig)}
def draw(g,ref,path):
 nodes=g.node_attributes;edges=g.edge_attributes;ids=ref['node_indices'];chosen={nodes[i]['node_id'] for i in ids};G=nx.MultiDiGraph()
 for i in ids:
  n=nodes[i];G.add_node(n['node_id'],label=n.get('label',''),cls=n.get('node_class',''))
 for i in ref['edge_indices']:
  e=edges[i];G.add_edge(e['source_id'],e['target_id'],key=e['edge_id'],label=f"{e.get('predicate_raw')}\n[{e.get('relation_family')}]")
 pos=nx.spring_layout(G,seed=31);plt.figure(figsize=(12,8));nx.draw_networkx_nodes(G,pos,node_color=['#e88438' if G.nodes[n]['cls']=='Event' else '#4b8bbe' for n in G],node_size=1450);nx.draw_networkx_labels(G,pos,{n:G.nodes[n]['label'][:32] for n in G},font_size=7);nx.draw_networkx_edges(G,pos,arrows=True,arrowsize=18,connectionstyle='arc3,rad=.08');nx.draw_networkx_edge_labels(G,pos,{(u,v,k):d['label'] for u,v,k,d in G.edges(keys=True,data=True)},font_size=6,rotate=False);plt.title(f"{ref['method']} | report {ref['report_id']} | event {ref['center_event_id']}");plt.axis('off');plt.tight_layout();plt.savefig(path,dpi=170);plt.close()
 quotes=[]
 for i in ids:
  for e in nodes[i].get('evidence',[]):
   if e.get('quote'):quotes.append({'quote':e['quote'],'start_char':e.get('start_char'),'end_char':e.get('end_char'),'source_node_id':nodes[i]['node_id']})
 for i in ref['edge_indices']:
  for e in edges[i].get('evidence',[]):
   if e.get('quote'):quotes.append({'quote':e['quote'],'start_char':e.get('start_char'),'end_char':e.get('end_char'),'source_edge_id':edges[i]['edge_id']})
 return {'report_id':ref['report_id'],'narrative_sha256':ref['narrative_sha256'],'evidence_quotes':quotes,'nodes':[{'node_id':nodes[i]['node_id'],'node_class':nodes[i].get('node_class'),'label':nodes[i].get('label'),'description':nodes[i].get('description'),'realization_status':nodes[i].get('realization_status'),'polarity':nodes[i].get('polarity')} for i in ids],'edges':[{'source_id':edges[i]['source_id'],'target_id':edges[i]['target_id'],'predicate_raw':edges[i].get('predicate_raw'),'relation_family':edges[i].get('relation_family'),'description':edges[i].get('description')} for i in ref['edge_indices']]}
def main():
 OUT.mkdir(parents=True,exist_ok=False);files=sorted(SRC.glob('*.pt'),key=lambda p:int(p.stem));assert len(files)==625
 seen_reports=set();counts=collections.Counter();reports=collections.defaultdict(set);unique=collections.defaultdict(set);sizes=collections.defaultdict(lambda:collections.Counter());conn=collections.Counter(); sig_count=collections.Counter(); rep_by_sig={}; refsfile=OUT/'subgraphs.jsonl'
 with refsfile.open('w',encoding='utf-8') as wf:
  for p in files:
   g=load(p);rid=str(g.report_id);seen_reports.add(rid);nodes=g.node_attributes;edges=g.edge_attributes;ev=[i for i,n in enumerate(nodes) if n.get('node_class')=='Event'];nid={n['node_id']:i for i,n in enumerate(nodes)}
   adj=collections.defaultdict(set)
   for e in edges:
    a=nid.get(e['source_id']);b=nid.get(e['target_id'])
    if a is not None and b is not None and nodes[a].get('node_class')=='Event' and nodes[b].get('node_class')=='Event':adj[a].add(b);adj[b].add(a)
   for center in ev:
    frontier={center};reached={center}
    for hop in (1,2):
     frontier={v for u in frontier for v in adj[u]}-reached;reached|=frontier
     ref=make_sub(g,f'event_centered_{hop}hop',center,reached)
     wf.write(json.dumps(ref,ensure_ascii=False)+'\n');wf.flush()
     m=ref['method'];counts[m]+=1;reports[m].add(rid);unique[m].add(ref['signature_hash']);sizes[m][str(ref['node_count'])]+=1;sig_count[(m,ref['signature_hash'])]+=1
     if (m,ref['signature_hash']) not in rep_by_sig:rep_by_sig[(m,ref['signature_hash'])]=ref
     H=nx.MultiDiGraph();H.add_nodes_from(ref['node_indices']);H.add_edges_from((nid[e['source_id']],nid[e['target_id']]) for e in [edges[i] for i in ref['edge_indices']]);conn[(m,nx.number_weakly_connected_components(H) if H else 0)]+=1
   del g
 summary={'source':'625 Stage 1 PyG graphs only','reports':len(seen_reports),'methods':{}}
 for m in counts:
  vals=[int(k) for k,n in sizes[m].items() for _ in range(n)];summary['methods'][m]={'subgraph_instances':counts[m],'unique_exact_signatures':len(unique[m]),'redundant_instances':counts[m]-len(unique[m]),'report_coverage':len(reports[m]),'coverage_rate':len(reports[m])/625,'node_size_min_median_max':[min(vals),float(__import__('numpy').median(vals)),max(vals)],'size_frequency':dict(sizes[m]),'weak_component_distribution':{str(k[1]):v for k,v in conn.items() if k[0]==m}}
 dump(OUT/'summary.json',summary)
 # Compute representative references by most frequent exact signatures, then reload only those source graphs.
 reps=[];repdir=OUT/'representatives';repdir.mkdir()
 for m in counts:
  top=sorted(((n,sh,ref) for (mm,sh),n in sig_count.items() if mm==m for ref in [rep_by_sig[(mm,sh)]]),key=lambda z:(-z[0],z[2]['report_id']))[0]
  n,sh,ref=top;g=load(SRC/f"{ref['report_id']}.pt"); detail=draw(g,ref,repdir/f'{m}.png'); detail['method']=m;detail['subgraph_id']=ref['subgraph_id'];detail['signature_frequency']=n;detail['figure']=f"representatives/{m}.png";reps.append(detail)
 dump(OUT/'representatives.json',reps)
 with (OUT/'index.csv').open('w',newline='',encoding='utf-8') as f:
  w=csv.DictWriter(f,fieldnames=['subgraph_id','method','report_id','center_event_id','center_node_index','node_indices','edge_indices','node_count','edge_count','event_count','entity_count','signature_hash']);w.writeheader()
  for line in refsfile.open(encoding='utf-8'):
   r=json.loads(line);w.writerow({**r,'node_indices':json.dumps(r['node_indices']),'edge_indices':json.dumps(r['edge_indices'])})
 md=['# Stage 1 event-centered subgraph exploration','',f"Source: `{SRC}` (625 reports). All emitted subgraphs are lightweight references into these source graphs.",'','Expansion walks the undirected reachability of existing Event–Event edges solely to form neighborhoods. Emitted edges retain their exact direction, predicate, category and attributes. Directly linked entities are included as context. No directed paths are enumerated.','']
 for m,s in summary['methods'].items():md += [f"## {m}",f"Instances: {s['subgraph_instances']}; unique exact signatures: {s['unique_exact_signatures']}; redundant instances: {s['redundant_instances']}; report coverage: {s['report_coverage']}/625 ({s['coverage_rate']:.1%}); node size min/median/max: {s['node_size_min_median_max']}; weak components: {s['weak_component_distribution']}",'']
 md+=['## Representative visuals and source evidence','']
 for r in reps:md += [f"### {r['method']} — report {r['report_id']} (signature frequency {r['signature_frequency']})",f"![subgraph]({r['figure']})",'Evidence quotes: '+'; '.join('“'+e['quote']+'”' for e in r['evidence_quotes'][:12]),'Relations: '+'; '.join(f"{e['source_id']} -[{e['predicate_raw']} / {e['relation_family']}]-> {e['target_id']}" for e in r['edges']),'']
 (OUT/'EXPLORATION_REPORT.md').write_text('\n'.join(md),encoding='utf-8');print(json.dumps(summary,indent=2))
if __name__=='__main__':main()
