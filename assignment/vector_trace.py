"""Numerical causal illustration with real Train events and trained neural weights.

Replay a small initial prefix with zero memory and fixed final learned parameters.
This is explicitly an illustration, not saved historical training states or metrics.
"""
from pathlib import Path
import gc,json
import numpy as np
import torch
from experiments.tgn import TGN
from .revision import ROOT,OUT,sha,write

def trace():
    a={k:np.load(ROOT/f'outputs/04_graph_temporal/temporal/train/{k}.npy',mmap_mode='r') for k in ['user_index','item_index','timestamp','behavior_id']}
    end=int(np.searchsorted(a['timestamp'],int(a['timestamp'][0])+120,side='left'))
    users=np.asarray(a['user_index'][:end]);items=np.asarray(a['item_index'][:end]);times=np.asarray(a['timestamp'][:end]);beh=np.asarray(a['behavior_id'][:end])
    uu,ui=np.unique(users,return_inverse=True);ii,iv=np.unique(items,return_inverse=True)
    node_times={}
    for u,t in zip(users,times):node_times.setdefault(int(u),set()).add(int(t))
    target=next(u for u,ts in node_times.items() if len(ts)>=3)
    target_local=int(np.searchsorted(uu,target))
    checkpoint=ROOT/'outputs/stage04_experiments/runs/baseline/tgn/20261118/last.pt'
    cp=torch.load(checkpoint,map_location='cpu',weights_only=True);weights=cp['model'];del cp;gc.collect()
    model=TGN(len(uu),len(ii),16,5);model.load_state_dict(weights);model.eval();torch.set_num_threads(4)
    history={}
    class History:
        def fetch(self,nodes,t,k):
            mask=np.zeros((len(nodes),k),bool);n=np.zeros((len(nodes),k),np.int64);ts=n.copy();b=np.zeros_like(n,dtype=np.uint8)
            for row,node in enumerate(nodes):
                values=history.get(int(node),[])[-k:]
                for col,(other,time,behavior) in enumerate(values,k-len(values)):
                    assert time<t;mask[row,col]=True;n[row,col]=other;ts[row,col]=time;b[row,col]=behavior
            return {'neighbor':n,'timestamp':ts,'behavior_id':b,'mask':mask}
    h=History();result=[];starts=np.r_[0,np.flatnonzero(times[1:]!=times[:-1])+1];ends=np.r_[starts[1:],end]
    with torch.no_grad():
        for lo,hi in zip(starts,ends):
            t=int(times[lo]);positions=np.flatnonzero(users[lo:hi]==target)+lo
            before=model.memory([target_local]).numpy()[0].copy()
            if len(positions):
                j=int(positions[0]);z=model.encode([target_local],t,h).numpy()[0];score=float(model.pair_scores([target_local],[int(iv[j])],t,h)[0])
            model.commit_group(ui[lo:hi],iv[lo:hi],beh[lo:hi],t)
            after=model.memory([target_local]).numpy()[0].copy()
            if len(positions):result.append({'timestamp':t,'global_user_index':target,'global_item_index':int(items[j]),'behavior_id':int(beh[j]),'memory_before':before.tolist(),'embedding_before':z.tolist(),'score_before':score,'memory_after':after.tolist(),'memory_l2_change':float(np.linalg.norm(after-before))})
            for j in range(lo,hi):
                u=int(ui[j]);i=len(uu)+int(iv[j]);b=int(beh[j])
                history.setdefault(u,[]).append((i,t,b));history.setdefault(i,[]).append((u,t,b))
            if len(result)>=3:break
    assert len(result)==3 and all(x['memory_l2_change']>0 for x in result)
    p=OUT/'03/vector_update_trace.json';write(p,{'status':'PASS','semantics':'Illustration using trained final neural weights, zero initial memory and real initial Train prefix. Not the actual historical training-state trajectory; no optimizer updates; not a new evaluation metric.','checkpoint_sha256':sha(checkpoint),'node_remapping':'Compact remapping of this prefix is exact because this TGN has no learned ID embedding.','rows':result})
    return p
