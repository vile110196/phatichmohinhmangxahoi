"""Device-aware production adapter for the audited memory-attention TGN variant."""
from pathlib import Path
import importlib.util
import numpy as np
import torch
from torch.nn import functional as F

_path=Path(__file__).with_name("tgn_base.py")
_spec=importlib.util.spec_from_file_location("audited_tgn_integration",_path)
_module=importlib.util.module_from_spec(_spec);_spec.loader.exec_module(_module)
BatchHistory=_module.BatchHistory


class TGN(_module.MemoryAttentionTGN):
    def __init__(self,n_users,n_items,dim=16,history_k=5):
        super().__init__(n_users,n_items,dim,history_k)
        self.last_update_cpu=np.full(n_users+n_items,-1,dtype=np.int64)
        self.active_cpu=np.zeros(n_users+n_items,dtype=bool)

    @property
    def device(self):return next(self.parameters()).device

    def memory(self,nodes):
        ids=torch.as_tensor(nodes,dtype=torch.int64,device=self.device)
        return self.gru(self.message_mlp(self.raw_messages[ids]),self.previous_memory[ids])*self.active[ids,None]

    def _causal(self,nodes,t):
        if torch.is_tensor(nodes):nodes=nodes.detach().cpu().numpy()
        nodes=np.asarray(nodes,dtype=np.int64)
        if np.any(nodes<0) or np.any(nodes>=len(self.active_cpu)):raise ValueError("Node bounds")
        if np.any(self.active_cpu[nodes] & (self.last_update_cpu[nodes]>=t)):
            raise ValueError("Memory contains same-time/future update")

    def encode(self,nodes,t,history):
        nodes=np.asarray(nodes,dtype=np.int64);self._causal(nodes,t)
        own=self.memory(nodes);h=history.fetch(nodes,t,self.history_k)
        self._causal(h['neighbor'][h['mask']],t)
        mask=torch.as_tensor(h['mask'],device=self.device)
        neighbor=self.memory(h['neighbor'].reshape(-1)).reshape(len(nodes),self.history_k,self.dim)
        dt=torch.as_tensor(np.log1p(np.maximum(t-h['timestamp'],0)).astype(np.float32),device=self.device)[...,None]
        te=torch.cos(self.time_encoding(dt))
        be=self.behavior_embedding(torch.as_tensor(h['behavior_id'],dtype=torch.int64,device=self.device))
        features=torch.cat([neighbor,te,be],-1)
        logits=(self.query(own)[:,None,:]*self.key(features)).sum(-1)/(self.dim**0.5)
        weights=torch.softmax(logits.masked_fill(~mask,-1e9),-1)*mask
        weights=weights/weights.sum(-1,keepdim=True).clamp_min(1e-12)
        context=(weights[...,None]*self.value(features)).sum(1)
        return self.output(torch.cat([own,context],-1))

    def pair_scores(self,users,items,t,history):
        users=np.asarray(users,dtype=np.int64);items=np.asarray(items,dtype=np.int64)
        if np.any(users<0) or np.any(users>=self.n_users) or np.any(items<0) or np.any(items>=self.n_items):raise ValueError("Invalid pair")
        unique,inverse=np.unique(np.concatenate([users,self.n_users+items]),return_inverse=True)
        z=self.encode(unique,t,history)[torch.as_tensor(inverse,device=self.device)]
        u,i=z[:len(users)],z[len(users):]
        return self.link(torch.cat([u,i,u*i],-1)).squeeze(-1)

    @torch.no_grad()
    def commit_group(self,users,items,behaviors,t):
        users=np.asarray(users,dtype=np.int64);items=np.asarray(items,dtype=np.int64)+self.n_users
        nodes=np.concatenate([users,items]);unique,inverse=np.unique(nodes,return_inverse=True)
        self._causal(unique,t)
        ids=torch.as_tensor(unique,device=self.device);inv=torch.as_tensor(inverse,device=self.device)
        before=self.memory(unique).detach();B=len(users)
        other=torch.as_tensor(np.concatenate([inverse[B:],inverse[:B]]),device=self.device)
        onehot=F.one_hot(torch.as_tensor(np.tile(behaviors,2),dtype=torch.int64,device=self.device),4).float()
        elapsed=np.where(self.active_cpu[nodes],t-self.last_update_cpu[nodes],0)
        logtime=torch.as_tensor(np.log1p(elapsed).astype(np.float32),device=self.device)[:,None]
        raw=torch.cat([before[inv],before[other],onehot,logtime],-1)
        aggregate=torch.zeros(len(unique),raw.shape[-1],device=self.device)
        aggregate.index_add_(0,inv,raw)
        multiplicity=torch.as_tensor(np.bincount(inverse),dtype=torch.float32,device=self.device)
        aggregate/=multiplicity[:,None]
        self.previous_memory[ids]=before;self.raw_messages[ids]=aggregate
        self.last_update[ids]=t;self.active[ids]=True
        self.last_update_cpu[unique]=t;self.active_cpu[unique]=True

    @torch.no_grad()
    def compact_memory(self):
        rows=torch.from_numpy(np.flatnonzero(self.active_cpu))
        state={'ids':rows}
        for name in ('raw_messages','previous_memory','last_update'):
            source=getattr(self,name)
            saved=torch.empty((len(rows),*source.shape[1:]),dtype=source.dtype,device='cpu')
            for start in range(0,len(rows),32768):
                part=slice(start,start+32768)
                saved[part].copy_(source[rows[part].to(source.device)])
            state[name]=saved
        return state

    @torch.no_grad()
    def restore_memory(self,state):
        self.raw_messages.zero_();self.previous_memory.zero_();self.last_update.fill_(-1);self.active.zero_()
        rows=state['ids'].cpu().numpy()
        for start in range(0,len(rows),32768):
            part=slice(start,start+32768)
            ids=torch.as_tensor(rows[part],device=self.device)
            for name in ('raw_messages','previous_memory','last_update'):
                getattr(self,name)[ids]=state[name][part].to(self.device)
            self.active[ids]=True
        self.last_update_cpu.fill(-1);self.active_cpu.fill(False)
        self.last_update_cpu[rows]=state['last_update'].cpu().numpy();self.active_cpu[rows]=True
