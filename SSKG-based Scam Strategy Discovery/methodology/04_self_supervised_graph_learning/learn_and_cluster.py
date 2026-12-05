import json, pathlib, collections, hashlib, csv
import numpy as np, torch
from torch import nn
from torch_geometric.data import Data, Batch
from torch_geometric.nn import GINEConv, global_mean_pool
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score
import umap, matplotlib.pyplot as plt

P=pathlib.Path(r"C:\Users\xiami\OneDrive\Desktop\Coursework\05_26 Fall\CSE 60745 Graph Learning\Project\outputs\EDC_SSKG\eventrag_evaluation")
GDIR=P/"data/stage1_graph_learning"/"graphs"; SUB=P/"strategy_subgraph_exploration_v2"/"subgraphs.jsonl"; OUT=P/"strategy_representation_learning_v1"
def dump(p,x):p.write_text(json.dumps(x,ensure_ascii=False,indent=2)+"\n",encoding="utf-8")
def aug(d):
 x=d.x.clone();e=d.edge_attr.clone()
 x=x*(torch.rand_like(x)>.08)+torch.randn_like(x)*.01
 e=e*(torch.rand_like(e)>.08)+torch.randn_like(e)*.01
 return x,e
class Encoder(nn.Module):
 def __init__(self,nc,ns,nr):
  super().__init__(); self.ce=nn.Embedding(nc,384);self.se=nn.Embedding(ns+1,384);self.re=nn.Embedding(nr,384);self.inp=nn.Linear(384,64)
  self.conv1=GINEConv(nn.Sequential(nn.Linear(64,64),nn.ReLU(),nn.Linear(64,64)),edge_dim=384)
  self.conv2=GINEConv(nn.Sequential(nn.Linear(64,64),nn.ReLU(),nn.Linear(64,64)),edge_dim=384)
  self.out=nn.Linear(64,64)
 def forward(self,d,x=None,e=None):
  x=d.x if x is None else x;e=d.edge_attr if e is None else e
  h=self.inp(x+self.ce(d.node_class)+self.se(d.node_event_status+1));e=e+self.re(d.edge_category)
  h=torch.relu(self.conv1(h,d.edge_index,e));h=torch.relu(self.conv2(h,d.edge_index,e))
  return self.out(global_mean_pool(h,d.batch))
def main():
 OUT.mkdir(parents=True,exist_ok=False); refs=[json.loads(x) for x in SUB.open(encoding='utf-8')]
 bymethod={m:[r for r in refs if r['method']==m] for m in ('event_centered_1hop','event_centered_2hop')}
 files={p.stem:p for p in GDIR.glob('*.pt')}; rids=sorted(files,key=int); assert len(rids)==625
 # Report-group split is frozen before training. No subgraph from a report crosses the split.
 rng=np.random.default_rng(20261205); shuffled=np.array(rids);rng.shuffle(shuffled);train=set(shuffled[:500]);test=set(shuffled[500:])
 (OUT/'split.json').write_text(json.dumps({'seed':20261205,'train_reports':sorted(train,key=int),'heldout_reports':sorted(test,key=int),'unit':'report; all overlapping subgraphs remain in one split'},indent=2),encoding='utf-8')
 cached_rid=None; cached_graph=None
 def source(rid):
  nonlocal cached_rid,cached_graph
  if rid!=cached_rid:
   cached_graph=torch.load(files[rid],map_location='cpu',weights_only=False);cached_rid=rid
  return cached_graph
 def data_for(ref,g):
  ni=ref['node_indices'];ei=ref['edge_indices']; nm={old:i for i,old in enumerate(ni)};node_attrs=g.node_attributes;edge_attrs=g.edge_attributes
  x=g.x[ni].clone(); ec=torch.tensor(g.edge_category[ei].tolist(),dtype=torch.long);ei2=torch.tensor([[nm[g.node_ids.index(edge_attrs[j]['source_id'])] for j in ei],[nm[g.node_ids.index(edge_attrs[j]['target_id'])] for j in ei]],dtype=torch.long)
  d=Data(x=x,edge_index=ei2,edge_attr=g.edge_attr[ei].clone(),node_class=g.node_class[ni].clone(),node_event_status=g.node_event_status[ni].clone(),edge_category=ec,num_nodes=len(ni)); return d
 # baseline, incremental report-group read; pool means intentionally ignore topology.
 reps={m:np.zeros((len(rr), 768),np.float32) for m,rr in bymethod.items()}
 idx={m:{r['subgraph_id']:i for i,r in enumerate(rr)} for m,rr in bymethod.items()}
 for m,rr in bymethod.items():
  for rid in rids:
   g=source(rid)
   for r in (x for x in rr if x['report_id']==rid):
    ni=r['node_indices'];ei=r['edge_indices'];x=g.x[ni].numpy();e=g.edge_attr[ei].numpy() if ei else np.zeros((1,384),np.float32)
    reps[m][idx[m][r['subgraph_id']]]=np.r_[x.mean(0),e.mean(0)]
 # train SSL only on two-hop training reports, report-by-report batches; feature perturbation leaves topology/direction intact.
 statuses=max(int(max(source(r).node_event_status.max().item()+1,0)) for r in rids); nclass=max(int(source(rids[0]).node_class.max().item()+1),2); nrel=max(int(source(rids[0]).edge_category.max().item()+1),1)
 model=Encoder(nclass,statuses,nrel); opt=torch.optim.AdamW(model.parameters(),lr=5e-4,weight_decay=1e-4); temp=.2; trainrefs=[r for r in bymethod['event_centered_2hop'] if r['report_id'] in train]
 for epoch in range(4):
  rng.shuffle(trainrefs); model.train();losses=[]
  for start in range(0,len(trainrefs),32):
   batchrefs=trainrefs[start:start+32]; ds=[data_for(r,source(r['report_id'])) for r in batchrefs]
   b=Batch.from_data_list(ds);x1,e1=aug(b);x2,e2=aug(b);z1=nn.functional.normalize(model(b,x1,e1),dim=-1);z2=nn.functional.normalize(model(b,x2,e2),dim=-1)
   logits=z1@z2.T/temp; labels=torch.arange(len(ds)); loss=(nn.functional.cross_entropy(logits,labels)+nn.functional.cross_entropy(logits.T,labels))/2
   opt.zero_grad();loss.backward();opt.step();losses.append(float(loss.detach()))
  print('epoch',epoch+1,'loss',float(np.mean(losses)))
 model.eval(); learned={}
 for m,rr in bymethod.items():
  arr=[]
  with torch.no_grad():
   for rid in rids:
    group=[r for r in rr if r['report_id']==rid]
    for st in range(0,len(group),32):
     ds=[data_for(r,source(rid)) for r in group[st:st+32]]
     if ds: arr.extend(model(Batch.from_data_list(ds)).numpy())
  learned[m]=np.asarray(arr,dtype=np.float32)
  np.save(OUT/f'{m}_semantic_pool.npy',reps[m]);np.save(OUT/f'{m}_gine.npy',learned[m])
 # UMAP + k selection on silhouette sample, no predefined labels/categories.
 cluster_results={}
 for m,rr in bymethod.items():
  for method,mat in [('pool',reps[m]),('gine',learned[m])]:
   z=nn.functional.normalize(torch.tensor(mat),dim=1).numpy(); n=len(z); sample=z[np.linspace(0,n-1,min(n,1800),dtype=int)]
   scores={};
   for k in range(4,13):
    lab=KMeans(n_clusters=k,random_state=41,n_init=10).fit_predict(sample)
    scores[k]=float(silhouette_score(sample,lab,metric='cosine'))
   k=max(scores,key=scores.get); labels=KMeans(n_clusters=k,random_state=41,n_init=10).fit_predict(z)
   reducer=umap.UMAP(n_components=2,metric='cosine',random_state=41,n_neighbors=25,min_dist=.1); coords=reducer.fit_transform(z)
   slug=f'{m}_{method}';np.save(OUT/f'{slug}_umap.npy',coords)
   plt.figure(figsize=(10,7));plt.scatter(coords[:,0],coords[:,1],c=labels,s=5,cmap='tab20');plt.title(f'{slug} exploratory clusters (k={k})');plt.tight_layout();plt.savefig(OUT/f'{slug}_umap.png',dpi=180);plt.close()
   # per-cluster report coverage; representative = nearest centroid; preserve source refs.
   stats=[]; repsout=[]
   for c in range(k):
    inds=np.where(labels==c)[0]; cr=[rr[i] for i in inds]; reports=sorted({r['report_id'] for r in cr},key=int); centroid=z[inds].mean(0); nearest=inds[np.argmax(z[inds]@nn.functional.normalize(torch.tensor(centroid),dim=0).numpy())]
    stats.append({'cluster':c,'subgraphs':len(inds),'distinct_reports':len(reports),'report_ids':reports,'mean_nodes':float(np.mean([r['node_count'] for r in cr])),'mean_edges':float(np.mean([r['edge_count'] for r in cr])),'event_status_counts':dict(collections.Counter(str(source(r['report_id']).node_attributes[source(r['report_id']).node_ids.index(r['center_event_id'])].get('realization_status')) for r in cr))})
    repsout.append({'cluster':c,'representative_subgraph':rr[int(nearest)]['subgraph_id'],'report_id':rr[int(nearest)]['report_id'],'center_event_id':rr[int(nearest)]['center_event_id'],'evidence_quotes':[]})
   cluster_results[slug]={'k_scores_cosine_silhouette':scores,'selected_k':k,'clusters':stats,'representatives':repsout}
   # preserve representatives as source-index references; evidence is copied from associated source attributes.
   for rp in repsout:
    ref=next(x for x in rr if x['subgraph_id']==rp['representative_subgraph']);g=source(rp['report_id']);rp['node_indices']=ref['node_indices'];rp['edge_indices']=ref['edge_indices'];rp['nodes']=[g.node_attributes[i] for i in ref['node_indices']];rp['edges']=[g.edge_attributes[i] for i in ref['edge_indices']];rp['evidence_quotes']=[e for n in rp['nodes'] for e in n.get('evidence',[]) if e.get('quote')]+[e for ed in rp['edges'] for e in ed.get('evidence',[]) if e.get('quote')]
 dump(OUT/'cluster_results.json',cluster_results)
 dump(OUT/'run_summary.json',{'reports':625,'subgraphs':{m:len(r) for m,r in bymethod.items()},'report_split':{'train':500,'heldout':125,'overlap':0},'ssl_epochs':4,'ssl_loss':losses[-1] if losses else None,'clustering':'KMeans; k selected by cosine silhouette over k=4..12; exploratory only','inputs':'Stage1 graph tensors and saved subgraph index refs only','external_calls':0,'limitations':'No ground-truth strategy labels; silhouette and topic distributions do not validate strategy discovery.'})
 print('DONE',OUT)
if __name__=='__main__':main()
