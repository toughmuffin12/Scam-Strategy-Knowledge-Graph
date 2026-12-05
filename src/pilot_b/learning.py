from __future__ import annotations
import torch
from torch import nn
from torch_geometric.data import Data, Batch
from torch_geometric.nn import RGCNConv, global_mean_pool

def graph_to_data(graph, node_types, edge_types, embed_text):
    nodes=graph['nodes']; idx={n['node_id']:i for i,n in enumerate(nodes)}
    texts=[n.get('description','')+' '+n.get('label','') for n in nodes]
    x=torch.tensor(embed_text(texts),dtype=torch.float32)
    edge_index=[]; edge_type=[]
    for e in graph.get('edges',[]):
        if e['source_id'] not in idx or e['target_id'] not in idx: continue
        edge_index.append([idx[e['source_id']],idx[e['target_id']]])
        edge_type.append(edge_types[e.get('canonical_predicate_id') or e.get('predicate_raw','UNMAPPED')])
    ei=torch.tensor(edge_index,dtype=torch.long).t().contiguous() if edge_index else torch.empty((2,0),dtype=torch.long)
    return Data(x=x,edge_index=ei,edge_type=torch.tensor(edge_type,dtype=torch.long),node_type=torch.tensor([node_types[n['node_class']] for n in nodes]),num_nodes=len(nodes),report_id=str(graph['report_id']))

class RelationAwareEncoder(nn.Module):
    def __init__(self,in_dim,num_relations,hidden=64,out_dim=32):
        super().__init__();self.conv1=RGCNConv(in_dim,hidden,num_relations);self.conv2=RGCNConv(hidden,out_dim,num_relations);self.act=nn.ReLU()
    def forward(self,batch):
        h=self.act(self.conv1(batch.x,batch.edge_index,batch.edge_type));h=self.conv2(h,batch.edge_index,batch.edge_type)
        return global_mean_pool(h,batch.batch)

def smoke(graphs,embeddings):
    node_types={x:i for i,x in enumerate(sorted({n['node_class'] for g in graphs for n in g['nodes']}))}
    edge_names=sorted({e.get('canonical_predicate_id') or e.get('predicate_raw','UNMAPPED') for g in graphs for e in g.get('edges',[])}) or ['UNMAPPED']
    edge_types={x:i for i,x in enumerate(edge_names)}
    data=[graph_to_data(g,node_types,edge_types,embeddings) for g in graphs]
    batch=Batch.from_data_list(data);model=RelationAwareEncoder(batch.x.shape[1],len(edge_types));out=model(batch)
    loss=out.square().mean();loss.backward()
    assert out.shape==(len(graphs),32) and torch.isfinite(out).all() and all(p.grad is not None for p in model.parameters())
    return out.detach().cpu().numpy(),node_types,edge_types
