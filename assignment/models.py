"""Real PyG message passing for the causal memory-attention recommender.

Matched ablation removes BOTH attention time deltas and message elapsed times.
Chronological ordering and strict-past sampling remain identical in both arms.
"""
import numpy as np
import torch
from torch import nn
from torch_geometric.nn import MessagePassing
from experiments.tgn import TGN as BaseTGN

class WeightedNeighborMessages(MessagePassing):
    def __init__(self):
        super().__init__(aggr='add',node_dim=0);self._edges={};self.calls=0
    def forward(self,messages):
        n,k,d=messages.shape;key=(n,k,str(messages.device))
        if key not in self._edges:
            self._edges[key]=torch.stack([torch.arange(n*k,device=messages.device),torch.arange(n,device=messages.device).repeat_interleave(k)])
        self.calls+=1
        return self.propagate(self._edges[key],x=(messages.reshape(n*k,d),None),size=(n*k,n))
    def message(self,x_j):return x_j

class PyGTGN(BaseTGN):
    def __init__(self,n_users,n_items,dim=16,history_k=5,use_time=True,dropout=.1,normalization=True):
        super().__init__(n_users,n_items,dim,history_k)
        self.use_time=bool(use_time);self.message_passing=WeightedNeighborMessages()
        self.dropout=nn.Dropout(dropout);self.normalization=nn.LayerNorm(dim) if normalization else nn.Identity()
    def encode_components(self,own,neighbor,dt,behaviors,mask):
        if not self.use_time:dt=torch.zeros_like(dt)
        te=torch.cos(self.time_encoding(dt));be=self.behavior_embedding(behaviors)
        features=torch.cat([neighbor,te,be],-1)
        logits=(self.query(own)[:,None,:]*self.key(features)).sum(-1)/(self.dim**.5)
        weights=torch.softmax(logits.masked_fill(~mask,-1e9),-1)*mask
        weights=weights/weights.sum(-1,keepdim=True).clamp_min(1e-12)
        context=self.message_passing(weights[...,None]*self.value(features))
        return self.normalization(self.output(torch.cat([own,self.dropout(context)],-1)))
    def encode(self,nodes,t,history):
        nodes=np.asarray(nodes,np.int64);self._causal(nodes,t);h=history.fetch(nodes,t,self.history_k)
        self._causal(h['neighbor'][h['mask']],t);device=self.device
        own=self.memory(nodes);neighbor=self.memory(h['neighbor'].reshape(-1)).reshape(len(nodes),self.history_k,self.dim)
        dt=torch.as_tensor(np.log1p(np.maximum(t-h['timestamp'],0)).astype(np.float32),device=device)[...,None]
        return self.encode_components(own,neighbor,dt,torch.as_tensor(h['behavior_id'],dtype=torch.int64,device=device),torch.as_tensor(h['mask'],device=device))
    @torch.no_grad()
    def commit_group(self,users,items,behaviors,t):
        super().commit_group(users,items,behaviors,t)
        if not self.use_time:
            ids=torch.as_tensor(np.unique(np.r_[users,self.n_users+np.asarray(items)]),device=self.device)
            self.raw_messages[ids,-1]=0
