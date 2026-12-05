import json, hashlib, pathlib, os, collections
import numpy as np
import torch
from torch_geometric.data import Data, Batch
from torch_geometric.nn import GINEConv
from torch import nn

ROOT=pathlib.Path(__file__).resolve().parents[2]
BASE=ROOT/"data/stage1_raw"
OUT=ROOT/"data/stage1_graph_learning/reproduced"
MODEL="sentence-transformers/all-MiniLM-L6-v2"
def sha(b): return hashlib.sha256(b).hexdigest()
def dump(p,x):
 p.parent.mkdir(parents=True,exist_ok=True); p.write_text(json.dumps(x,ensure_ascii=False,indent=2)+"\n",encoding="utf-8")
def main():
 src=BASE/"stage1"/"joint"
 files=sorted(src.glob("*/raw_graph.json"),key=lambda p:int(p.parent.name))
 assert len(files)==625 and len({p.parent.name for p in files})==625
 if OUT.exists() and any(OUT.iterdir()): raise RuntimeError(f"Refusing to overwrite {OUT}")
 OUT.mkdir(parents=True,exist_ok=True)
 graphs=[json.loads(p.read_text(encoding="utf-8")) for p in files]
 assert len({str(g['report_id']) for g in graphs})==625
 hashes={str(p):sha(p.read_bytes()) for p in files}
 texts=set()
 for g in graphs:
  texts.update((n.get('description') or n.get('label') or '') for n in g['nodes'])
  texts.update(e.get('predicate_raw') or '' for e in g['edges'])
 texts.discard(''); texts=sorted(texts)
 cache_path=BASE/"cache"/"embedding_cache.json"
 cache=json.loads(cache_path.read_text(encoding='utf-8')) if cache_path.exists() else {}
 key=lambda s:sha((MODEL+'\0'+s).encode())
 vectors={t:np.asarray(cache[key(t)],np.float32) for t in texts if key(t) in cache}
 missing=[t for t in texts if t not in vectors]
 if missing:
  from sentence_transformers import SentenceTransformer
  model=SentenceTransformer(MODEL,device='cpu',local_files_only=True)
  for i in range(0,len(missing),64):
   batch=missing[i:i+64]
   arr=model.encode(batch,normalize_embeddings=True,convert_to_numpy=True,show_progress_bar=True)
   for t,v in zip(batch,arr): vectors[t]=np.asarray(v,dtype=np.float32)
   for t in batch: cache[key(t)]=vectors[t].tolist()
  # Separate output cache; never edit the source cache.
  dump(OUT/'embedding_cache_stage1.json',cache)
 dim=len(next(iter(vectors.values()))); assert dim==384
 classes=sorted({n.get('node_class','unknown') for g in graphs for n in g['nodes']})
 statuses=sorted({str(n.get('realization_status') or 'unset') for g in graphs for n in g['nodes'] if n.get('node_class')=='Event'})
 relcats=sorted({str(e.get('relation_family') or 'unset') for g in graphs for e in g['edges']})
 classid={x:i for i,x in enumerate(classes)}; statusid={x:i for i,x in enumerate(statuses)}; relid={x:i for i,x in enumerate(relcats)}
 (OUT/'graphs').mkdir()
 manifest=[]; total_nodes=total_edges=0
 for path,g in zip(files,graphs):
  rid=str(g['report_id']); nodes=g['nodes']; edges=g['edges']; ix={n['node_id']:i for i,n in enumerate(nodes)}
  if len(ix)!=len(nodes): raise ValueError(f'duplicate node id: {rid}')
  for e in edges:
   if e['source_id'] not in ix or e['target_id'] not in ix: raise ValueError(f'invalid endpoint {rid} {e.get("edge_id")}')
  x=torch.tensor(np.stack([vectors[n.get('description') or n.get('label') or ''] for n in nodes]),dtype=torch.float32)
  ei=torch.tensor([[ix[e['source_id']] for e in edges],[ix[e['target_id']] for e in edges]],dtype=torch.long)
  ea=torch.tensor(np.stack([vectors[e.get('predicate_raw') or ''] for e in edges]),dtype=torch.float32) if edges else torch.empty((0,dim))
  node_class=torch.tensor([classid[n.get('node_class','unknown')] for n in nodes],dtype=torch.long)
  node_status=torch.tensor([statusid[str(n.get('realization_status') or 'unset')] if n.get('node_class')=='Event' else -1 for n in nodes],dtype=torch.long)
  edge_category=torch.tensor([relid[str(e.get('relation_family') or 'unset')] for e in edges],dtype=torch.long)
  d=Data(x=x,edge_index=ei,edge_attr=ea,node_class=node_class,node_event_status=node_status,edge_category=edge_category,num_nodes=len(nodes))
  d.report_id=rid
  d.node_ids=[n['node_id'] for n in nodes];d.edge_ids=[e['edge_id'] for e in edges]
  d.node_attributes=nodes;d.edge_attributes=edges
  d.narrative_sha256=g.get('narrative_sha256');d.source_status=g.get('status')
  torch.save(d,OUT/'graphs'/f'{rid}.pt')
  total_nodes+=len(nodes);total_edges+=len(edges)
  manifest.append({'report_id':rid,'source_path':str(path),'source_sha256':hashes[str(path)],'narrative_sha256':g.get('narrative_sha256'),'source_status':g.get('status'),'nodes':len(nodes),'edges':len(edges),'output_path':str(OUT/'graphs'/f'{rid}.pt'),'outcome_labels_in_features':False})
 # Load all outputs and batch several heterogeneous-size graphs.
 loaded=[torch.load(p,map_location='cpu',weights_only=False) for p in sorted((OUT/'graphs').glob('*.pt'))]
 assert len(loaded)==625
 batch=Batch.from_data_list(loaded[:8]); assert batch.x.shape==(sum(x.num_nodes for x in loaded[:8]),384)
 assert batch.edge_index.shape[0]==2 and batch.edge_attr.shape==(batch.num_edges,384)
 # Basic edge-aware forward/backward smoke test.
 torch.manual_seed(42)
 mlp=nn.Sequential(nn.Linear(384,64),nn.ReLU(),nn.Linear(64,64))
 conv=GINEConv(nn.Sequential(nn.Linear(64,64),nn.ReLU(),nn.Linear(64,32)),edge_dim=384)
 optimizer=torch.optim.Adam(list(mlp.parameters())+list(conv.parameters()),lr=1e-3)
 optimizer.zero_grad(); pred=conv(mlp(batch.x),batch.edge_index,batch.edge_attr); loss=pred.square().mean(); loss.backward(); optimizer.step()
 assert torch.isfinite(loss) and all(p.grad is None or torch.isfinite(p.grad).all() for p in list(mlp.parameters())+list(conv.parameters()))
 # Recheck inputs remained unchanged.
 assert all(sha(p.read_bytes())==h for p,h in hashes.items())
 dump(OUT/'manifest.json',manifest)
 dump(OUT/'feature_spec.json',{'embedding_model':MODEL,'embedding_dimension':dim,'node_x':'MiniLM embedding of original Stage 1 node description (label fallback only if description empty)','edge_attr':'MiniLM embedding of original Stage 1 predicate_raw','edge_index':'directed source_id -> target_id; parallel edges retained','categorical_features':{'node_class':classes,'event_realization_status':statuses,'edge_relation_family':relcats},'outcome_labels':'not included in x, edge_attr, edge_index, or categorical model inputs; source report metadata is separate'})
 summary={'source_graphs':625,'usable_graphs':len(loaded),'node_count':total_nodes,'edge_count':total_edges,'unique_texts_embedded':len(texts),'exact_cache_hits':len(texts)-len(missing),'local_model_encodes':len(missing),'llm_calls':0,'embedding_api_calls':0,'feature_dimensions':{'x':[None,dim],'edge_index':[2,None],'edge_attr':[None,dim]},'pyg_version':__import__('torch_geometric').__version__,'torch_version':torch.__version__,'batch_smoke':{'graphs':8,'nodes':int(batch.num_nodes),'edges':int(batch.num_edges),'passed':True},'forward_backward':{'loss':float(loss.detach()),'finite_gradients':True,'passed':True},'source_hashes_unchanged':True,'invalid_endpoints':0,'parallel_edges_preserved':True}
 dump(OUT/'validation_summary.json',summary)
 dump(OUT/'source_hashes.json',{'sha256':hashes})
 print(json.dumps(summary,indent=2))
if __name__=='__main__': main()
