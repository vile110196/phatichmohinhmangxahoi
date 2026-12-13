"""Captured neural updates; one replay per timestamp, with exact causal ordering.

Only the execution backend changes. CPU sampling/history and complete timestamp
groups remain unchanged. Padding carries zero loss/message weight and uses an
unused cold node. A single pinned input pack avoids many tiny CUDA transfers.
"""
import math
import numpy as np
import torch
from torch.nn import functional as F


def bucket(n):return max(8,1<<(int(n)-1).bit_length())


def graph_optimizer(model,old_optimizer):
    result=torch.optim.Adam(model.parameters(),lr=old_optimizer.param_groups[0]['lr'],
        fused=True,capturable=True)
    result.load_state_dict(old_optimizer.state_dict())
    for group in result.param_groups:
        group['fused']=True;group['capturable']=True;group['foreach']=False
        for p in group['params']:
            state=result.state[p]
            if not state:
                state['step']=torch.zeros((),device=p.device)
                state['exp_avg']=torch.zeros_like(p);state['exp_avg_sq']=torch.zeros_like(p)
            else:state['step']=state['step'].to(p.device)
    return result


class CapturedGroup:
    def __init__(self,model,optimizer,shape,dummy):
        self.model=model;self.optimizer=optimizer;self.shape=shape;self.dummy=int(dummy)
        N,Q,M,P=shape;K=model.history_k
        specs={'nodes':((N,),np.int64),'neighbors':((N,K),np.int64),
            'mask':((N,K),np.bool_),'dt':((N,K,1),np.float32),'behavior':((N,K),np.int64),
            'u':((Q,),np.int64),'i':((Q,),np.int64),'positive':((Q,),np.float32),
            'negative':((Q,),np.float32),'denom':((1,),np.float32),
            'commit_nodes':((M,),np.int64),'inverse':((P,),np.int64),'other':((P,),np.int64),
            'onehot':((P,4),np.float32),'elapsed':((P,1),np.float32),
            'event_weight':((P,1),np.float32),'multiplicity':((M,1),np.float32),
            'new_time':((M,),np.int64),'new_active':((M,),np.bool_)}
        offsets={};size=0
        for key,(shape,dtype) in specs.items():
            size=(size+7)//8*8;count=math.prod(shape);offsets[key]=(size,count)
            size+=count*np.dtype(dtype).itemsize
        self.host=torch.empty(size,dtype=torch.uint8,pin_memory=True)
        self.device=torch.empty(size,dtype=torch.uint8,device=model.device)
        raw=self.host.numpy();self.cpu={};self.gpu={}
        for key,(shape,dtype) in specs.items():
            offset,count=offsets[key];length=count*np.dtype(dtype).itemsize
            self.cpu[key]=np.ndarray(shape,dtype=dtype,buffer=raw,offset=offset)
            td=torch.from_numpy(np.empty(0,dtype=dtype)).dtype
            self.gpu[key]=self.device[offset:offset+length].view(td).view(shape)
        self.reset()
        params=list(model.parameters());saved_params=[p.detach().clone() for p in params]
        saved_state={p:{k:v.clone() if torch.is_tensor(v) else v for k,v in optimizer.state[p].items()} for p in params}
        # Warm-up/capture use ONLY padding, and parameter/Adam state is restored.
        # No real memory row may be touched while preparing a new shape.
        assert not model.active_cpu[dummy]
        stream=torch.cuda.Stream();stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(stream):
            for _ in range(3):self._step()
        torch.cuda.current_stream().wait_stream(stream);torch.cuda.synchronize()
        self.graph=torch.cuda.CUDAGraph()
        with torch.cuda.graph(self.graph):self._step()
        torch.cuda.synchronize()
        with torch.no_grad():
            for p,old in zip(params,saved_params):p.copy_(old)
            for p,values in saved_state.items():
                for k,v in values.items():
                    if torch.is_tensor(v):optimizer.state[p][k].copy_(v)
                    else:optimizer.state[p][k]=v
        torch.cuda.synchronize()

    def reset(self):
        for arr in self.cpu.values():arr.fill(0)
        for name in ['nodes','neighbors','commit_nodes']:self.cpu[name].fill(self.dummy)
        self.cpu['denom'].fill(1);self.cpu['multiplicity'].fill(1);self.cpu['new_time'].fill(-1)

    def _step(self):
        m=self.model;x=self.gpu;N,Q,M,P=self.shape
        self.device.copy_(self.host,non_blocking=True)
        self.optimizer.zero_grad(set_to_none=False)
        own=m.memory(x['nodes'])
        neighbor=m.memory(x['neighbors'].reshape(-1)).reshape(N,m.history_k,m.dim)
        te=torch.cos(m.time_encoding(x['dt']));be=m.behavior_embedding(x['behavior'])
        features=torch.cat([neighbor,te,be],-1)
        logits=(m.query(own)[:,None,:]*m.key(features)).sum(-1)/(m.dim**.5)
        weights=torch.softmax(logits.masked_fill(~x['mask'],-1e9),-1)*x['mask']
        weights=weights/weights.sum(-1,keepdim=True).clamp_min(1e-12)
        context=(weights[...,None]*m.value(features)).sum(1)
        z=m.output(torch.cat([own,context],-1));u=z[x['u']];i=z[x['i']]
        scores=m.link(torch.cat([u,i,u*i],-1)).squeeze(-1)
        loss=(F.softplus(-scores)*x['positive']).sum()/x['denom'][0]
        loss=loss+(F.softplus(scores)*x['negative']).sum()/x['denom'][0]
        loss.backward()
        norm=torch.nn.utils.clip_grad_norm_(m.parameters(),5.,error_if_nonfinite=False,foreach=False)
        self.optimizer.step()
        with torch.no_grad():
            before=m.memory(x['commit_nodes']).detach()
            raw=torch.cat([before[x['inverse']],before[x['other']],x['onehot'],x['elapsed']],-1)
            aggregate=torch.zeros(M,2*m.dim+5,device=m.device)
            aggregate.index_add_(0,x['inverse'],raw*x['event_weight'])
            aggregate/=x['multiplicity']
            m.previous_memory[x['commit_nodes']]=before
            m.raw_messages[x['commit_nodes']]=aggregate
            m.last_update[x['commit_nodes']]=x['new_time']
            m.active[x['commit_nodes']]=x['new_active']
            self.telemetry=torch.stack([loss.detach(),norm])


class CudaGraphTGNEngine:
    def __init__(self,model,optimizer,dummy_node,event_capacities=None):
        if model.device.type!='cuda':raise ValueError('CUDA graph engine requires CUDA')
        self.model=model;self.optimizer=graph_optimizer(model,optimizer)
        self.dummy=int(dummy_node);self.graphs={}
        self.event_capacities=tuple(event_capacities) if event_capacities else None

    def step(self,users,items,behaviors,t,negatives,valid,history):
        m=self.model;users=np.asarray(users,dtype=np.int64);items=np.asarray(items,dtype=np.int64)
        B=len(users);all_u=np.r_[users,users[valid]];all_i=np.r_[items,negatives[valid]]
        nodes,inv=np.unique(np.r_[all_u,m.n_users+all_i],return_inverse=True)
        Q=len(all_u);m._causal(nodes,t);h=history.fetch(nodes,t,m.history_k)
        m._causal(h['neighbor'][h['mask']],t)
        endpoints=np.r_[users,m.n_users+items];unique,cinv=np.unique(endpoints,return_inverse=True)
        m._causal(unique,t)
        if np.any(nodes==self.dummy) or np.any(unique==self.dummy):raise ValueError('Padding node must remain unused')
        shape=(bucket(len(nodes)),bucket(Q),bucket(len(unique)),bucket(2*B))
        if self.event_capacities:
            capacity=next((v for v in self.event_capacities if v>=B),None)
            if capacity is None:raise ValueError('Timestamp group exceeds graph capacity')
            shape=(bucket(3*capacity),bucket(2*capacity),bucket(2*capacity),bucket(2*capacity))
        if shape not in self.graphs:self.graphs[shape]=CapturedGroup(m,self.optimizer,shape,self.dummy)
        g=self.graphs[shape];g.reset();x=g.cpu;N=len(nodes);M=len(unique)
        x['nodes'][:N]=nodes;x['neighbors'][:N]=h['neighbor'];x['mask'][:N]=h['mask']
        x['behavior'][:N]=h['behavior_id']
        x['dt'][:N,:,0]=np.log1p(np.maximum(t-h['timestamp'],0)).astype(np.float32)
        x['u'][:Q]=inv[:Q];x['i'][:Q]=inv[Q:]
        x['positive'][:B]=1.;x['negative'][B:Q]=1.;x['denom'][0]=B
        x['commit_nodes'][:M]=unique;x['inverse'][:2*B]=cinv
        x['other'][:2*B]=np.r_[cinv[B:],cinv[:B]]
        onehot=np.eye(4,dtype=np.float32)[np.tile(behaviors,2)]
        x['onehot'][:2*B]=onehot
        elapsed=np.where(m.active_cpu[endpoints],t-m.last_update_cpu[endpoints],0)
        x['elapsed'][:2*B,0]=np.log1p(elapsed).astype(np.float32)
        x['event_weight'][:2*B]=1.;x['multiplicity'][:M,0]=np.bincount(cinv)
        x['new_time'][:M]=t;x['new_active'][:M]=True
        g.graph.replay();metrics=g.telemetry.cpu().numpy()
        if not np.isfinite(metrics).all():raise ValueError('Non-finite captured TGN loss/gradient')
        m.active_cpu[unique]=True;m.last_update_cpu[unique]=t
        return float(metrics[0])
