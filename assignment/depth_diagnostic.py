"""Descriptive depth probe on a declared real-Train ego sample, not new model metrics."""
import gpu_bootstrap
from pathlib import Path
import json,csv
import numpy as np
import torch
from torch_geometric.nn import GCNConv
from .revision import ROOT,OUT,write,sha

def run():
    torch.set_num_threads(4);rng=np.random.default_rng(20261121)
    h=ROOT/'outputs/stage03_models_training/indices/latest_history_k5'
    neighbors=np.load(h/'neighbors.npy',mmap_mode='r');mask=np.load(h/'mask.npy',mmap_mode='r')
    seeds=rng.choice(987717,200,replace=False);nodes=set(map(int,seeds));front=seeds;edges=[]
    for _ in range(2):
        next_nodes=[]
        for u in front:
            for v in neighbors[u][mask[u]]:
                v=int(v);edges.extend([(int(u),v),(v,int(u))]);nodes.add(v);next_nodes.append(v)
        front=np.unique(next_nodes)
    nodes=np.array(sorted(nodes));edges=np.unique(np.array(edges),axis=0)
    edge=torch.from_numpy(np.searchsorted(nodes,edges).T.copy()).long()
    folder=ROOT/'outputs/stage04_experiments/runs/light-eps12-e10/lightgcn/20261118'
    users=np.load(folder/'user_embeddings.npy',mmap_mode='r');items=np.load(folder/'item_embeddings.npy',mmap_mode='r')
    features=np.zeros((len(nodes),16),np.float32);us=nodes<987991
    assert np.all(nodes[us]<987717) and np.all(nodes[~us]-987991<3490684)
    features[us]=users[nodes[us]];features[~us]=items[nodes[~us]-987991];x0=torch.from_numpy(features)
    conv=GCNConv(16,16,bias=False,add_self_loops=True,normalize=True)
    with torch.no_grad():conv.lin.weight.copy_(torch.eye(16))
    conv.eval();norm=torch.nn.LayerNorm(16,elementwise_affine=False);rows=[]
    with torch.no_grad():
        for name in ['plain_gcn','layernorm_gcn']:
            x=x0.clone()
            for depth in range(9):
                if depth:
                    x=conv(x,edge)
                    if name=='layernorm_gcn':x=norm(x)
                    x=torch.relu(x)
                z=torch.nn.functional.normalize(x,dim=-1,eps=1e-12)
                cosine=(z[edge[0]]*z[edge[1]]).sum(-1)
                values=torch.linalg.svdvals(x-x.mean(0));p=values/values.sum().clamp_min(1e-12);entropy=-(p*p.clamp_min(1e-12).log()).sum()
                rows.append({'variant':name,'layers':depth,'mean_neighbor_cosine':float(cosine.mean()),'effective_rank':float(entropy.exp()),'mean_feature_variance':float(x.var(0).mean())})
    out=OUT/'04/depth_diagnostic';out.mkdir(exist_ok=True,parents=True)
    with (out/'depth_metrics.csv').open('w',encoding='utf8',newline='') as f:
        w=csv.DictWriter(f,fieldnames=rows[0].keys());w.writeheader();w.writerows(rows)
    import matplotlib;matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig,axes=plt.subplots(1,2,figsize=(10,4))
    for name in ['plain_gcn','layernorm_gcn']:
        data=[r for r in rows if r['variant']==name]
        for ax,metric in zip(axes,['mean_neighbor_cosine','effective_rank']):ax.plot([r['layers'] for r in data],[r[metric] for r in data],'-o',label=name)
    axes[0].set_ylabel('Mean cosine across sampled Train edges');axes[1].set_ylabel('Effective feature rank')
    for ax in axes:ax.set_xlabel('Propagation layers (fixed identity weights)');ax.legend();ax.grid(alpha=.2)
    fig.suptitle('Depth diagnostic only: real Train ego sample, no ranking claim');fig.tight_layout()
    for ext in ['png','pdf']:fig.savefig(out/('depth_probe.'+ext),dpi=180)
    plt.close(fig)
    report={'status':'PASS','source_split':'Train only','seed_users':200,'sample_nodes':len(nodes),'sample_directed_edges':len(edges),'fanout':5,'ego_hops':2,'seed':20261121,
        'features':'Frozen selected LightGCN embeddings; no retraining or parameter fitting in this diagnostic. GCN identity weights probe propagation; this is not a replacement deep trained LightGCN or deep TGN evaluation.',
        'metrics':rows,'interpretation':'Higher neighboring-node cosine and lower effective rank can indicate loss of distinction. LayerNorm results must be read from measured values; no blanket claim that normalization solves over-smoothing. This diagnostic uses a declared sample; all primary model training remains full Train.',
        'source_history_sha256':sha(h/'manifest.json')}
    write(out/'report.json',report);return report
if __name__=='__main__':print(json.dumps(run(),indent=2))
