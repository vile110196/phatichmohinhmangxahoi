

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

class BatchHistory:
    def __init__(self,index,train_events):self.index=index;self.train_events=int(train_events)
    def fetch(self,nodes,t,k):
        nodes=np.asarray(nodes,dtype=np.int64)
        if np.any(nodes<0) or np.any(nodes>=len(self.index.indptr)-1):raise ValueError('Invalid node')
        start=np.array(self.index.indptr[nodes],copy=True);lo=start.copy();hi=np.array(self.index.indptr[nodes+1],copy=True)
        while np.any(lo<hi):
            active=lo<hi;mid=(lo+hi)//2;safe=np.minimum(mid,len(self.index.timestamps)-1)
            past=self.index.timestamps[safe]<t
            lo=np.where(active&past,mid+1,lo);hi=np.where(active&~past,mid,hi)
        pos=lo[:,None]-np.arange(k,0,-1);mask=pos>=start[:,None]
        safe=np.clip(pos,0,len(self.index.timestamps)-1)
        result={'neighbor':np.where(mask,self.index.neighbors[safe],0),
                'timestamp':np.where(mask,self.index.timestamps[safe],0),
                'event_id':np.where(mask,self.index.event_ids[safe],0),
                'behavior_id':np.where(mask,self.index.behaviors[safe],0),'mask':mask}
        if np.any(result['timestamp'][mask]>=t) or np.any(result['event_id'][mask]>=self.train_events):raise ValueError('Future or non-Train history')
        return result

class MemoryAttentionTGN(nn.Module):
    # Memory/message/time/attention TGN variant; no future node ID embedding features.
    def __init__(self,n_users,n_items,dim=8,history_k=5):
        super().__init__();self.n_users=int(n_users);self.n_items=int(n_items);self.dim=int(dim);self.history_k=int(history_k)
        nodes=self.n_users+self.n_items;raw_dim=2*self.dim+5
        self.message_mlp=nn.Sequential(nn.Linear(raw_dim,self.dim),nn.Tanh(),nn.Linear(self.dim,self.dim))
        self.gru=nn.GRUCell(self.dim,self.dim)
        self.time_encoding=nn.Linear(1,self.dim)
        self.behavior_embedding=nn.Embedding(4,4)
        self.query=nn.Linear(self.dim,self.dim);self.key=nn.Linear(2*self.dim+4,self.dim);self.value=nn.Linear(2*self.dim+4,self.dim)
        self.output=nn.Sequential(nn.Linear(2*self.dim,self.dim),nn.Tanh())
        self.link=nn.Sequential(nn.Linear(3*self.dim,self.dim),nn.ReLU(),nn.Linear(self.dim,1))
        # Non-persistent buffers: checkpoint stores only active rows to save space.
        self.register_buffer('raw_messages',torch.zeros(nodes,raw_dim),persistent=False)
        self.register_buffer('previous_memory',torch.zeros(nodes,self.dim),persistent=False)
        self.register_buffer('last_update',torch.full((nodes,),-1,dtype=torch.int64),persistent=False)
        self.register_buffer('active',torch.zeros(nodes,dtype=torch.bool),persistent=False)
    def memory(self,nodes):
        nodes=torch.as_tensor(nodes,dtype=torch.int64)
        return self.gru(self.message_mlp(self.raw_messages[nodes]),self.previous_memory[nodes])*self.active[nodes,None]
    def _causal(self,nodes,t):
        nodes=torch.as_tensor(nodes,dtype=torch.int64)
        if torch.any(nodes<0) or torch.any(nodes>=len(self.active)):raise ValueError('Node bounds')
        if torch.any(self.active[nodes]&(self.last_update[nodes]>=t)):raise ValueError('Memory contains same-time/future update')
    def encode(self,nodes,t,history):
        nodes=np.asarray(nodes,dtype=np.int64);self._causal(nodes,t)
        own=self.memory(nodes);h=history.fetch(nodes,t,self.history_k);mask=torch.from_numpy(h['mask'])
        self._causal(h['neighbor'][h['mask']],t)
        neighbor_memory=self.memory(h['neighbor'].reshape(-1)).reshape(len(nodes),self.history_k,self.dim)
        dt=torch.from_numpy(np.log1p(np.maximum(t-h['timestamp'],0)).astype(np.float32))[...,None]
        te=torch.cos(self.time_encoding(dt));be=self.behavior_embedding(torch.from_numpy(h['behavior_id'].astype(np.int64)))
        features=torch.cat([neighbor_memory,te,be],dim=-1)
        logits=(self.query(own)[:,None,:]*self.key(features)).sum(-1)/(self.dim**0.5)
        weights=torch.softmax(logits.masked_fill(~mask,-1e9),dim=-1)*mask
        weights=weights/weights.sum(-1,keepdim=True).clamp_min(1e-12)
        context=(weights[...,None]*self.value(features)).sum(1)
        return self.output(torch.cat([own,context],dim=-1))
    def pair_scores(self,users,items,t,history):
        users=np.asarray(users,dtype=np.int64);items=np.asarray(items,dtype=np.int64)
        if np.any(users<0) or np.any(users>=self.n_users) or np.any(items<0) or np.any(items>=self.n_items):raise ValueError('Invalid pair index')
        nodes=np.concatenate([users,self.n_users+items]);unique,inverse=np.unique(nodes,return_inverse=True)
        encoded=self.encode(unique,t,history)[torch.from_numpy(inverse)]
        a,b=encoded[:len(users)],encoded[len(users):]
        return self.link(torch.cat([a,b,a*b],dim=-1)).squeeze(-1)
    @torch.no_grad()
    def commit_group(self,users,items,behaviors,t):
        users=torch.as_tensor(np.asarray(users,dtype=np.int64));items=torch.as_tensor(np.asarray(items,dtype=np.int64))+self.n_users
        behavior=torch.as_tensor(np.asarray(behaviors,dtype=np.int64))
        nodes=torch.cat([users,items]);other=torch.cat([items,users]);unique,inverse=torch.unique(nodes,sorted=True,return_inverse=True)
        self._causal(unique,t)
        before=self.memory(unique).detach();lookup={int(node):j for j,node in enumerate(unique.tolist())}
        other_positions=torch.tensor([lookup[int(x)] for x in other.tolist()],dtype=torch.int64)
        own=before[inverse];counterpart=before[other_positions]
        onehot=F.one_hot(torch.cat([behavior,behavior]),4).float()
        elapsed=torch.where(self.active[nodes],torch.as_tensor(t)-self.last_update[nodes],torch.zeros_like(nodes)).float()
        raw=torch.cat([own,counterpart,onehot,torch.log1p(elapsed)[:,None]],dim=-1)
        aggregate=torch.zeros(len(unique),raw.shape[-1]);aggregate.index_add_(0,inverse,raw)
        multiplicity=torch.bincount(inverse,minlength=len(unique)).float()
        aggregate/=multiplicity[:,None]
        self.previous_memory[unique]=before;self.raw_messages[unique]=aggregate;self.last_update[unique]=t;self.active[unique]=True
    @torch.no_grad()
    def compact_memory(self):
        ids=torch.nonzero(self.active).flatten()
        return {'ids':ids.clone(),'raw_messages':self.raw_messages[ids].clone(),
                'previous_memory':self.previous_memory[ids].clone(),'last_update':self.last_update[ids].clone()}
    @torch.no_grad()
    def restore_memory(self,state):
        self.raw_messages.zero_();self.previous_memory.zero_();self.last_update.fill_(-1);self.active.zero_()
        ids=state['ids'];self.raw_messages[ids]=state['raw_messages'];self.previous_memory[ids]=state['previous_memory']
        self.last_update[ids]=state['last_update'];self.active[ids]=True
    @torch.no_grad()
    def full_catalog_topk(self,user,t,history,train_items,k=20,chunk=50000):
        best_ids=np.empty(0,np.int64);best_scores=np.empty(0,np.float32)
        for start in range(0,train_items,chunk):
            items=np.arange(start,min(start+chunk,train_items),dtype=np.int64)
            scores=self.pair_scores(np.full(len(items),user,np.int64),items,t,history).numpy()
            ids=np.concatenate([best_ids,items]);values=np.concatenate([best_scores,scores])
            order=np.lexsort((ids,-values))[:k];best_ids=ids[order];best_scores=values[order]
        return best_ids

class TGNTrainer:
    def __init__(self,model,optimizer,arrays,offsets,sampler,history,runtime,seed):
        self.model=model;self.optimizer=optimizer;self.arrays=arrays;self.offsets=offsets;self.sampler=sampler;self.history=history;self.runtime=runtime
        self.gate=runtime.CausalBatchGate({s:a['timestamp'] for s,a in arrays.items()},offsets)
        self.rng=np.random.default_rng(seed);self.log=[]
    def train_group(self,start,end):
        a=self.arrays['train'];t=int(a['timestamp'][start]);ids=np.arange(start,end,dtype=np.int64)+self.offsets['train']
        self.gate.begin(ids,'train');self.model.train()
        users=np.asarray(a['user_index'][start:end],dtype=np.int64);items=np.asarray(a['item_index'][start:end],dtype=np.int64)
        selected=[];negatives=[];skipped=0
        for j,(u,i) in enumerate(zip(users,items)):
            try:negative=self.sampler.temporal(int(u),t,int(i),1,self.rng)[0]
            except self.runtime.NoCandidates:skipped+=1;continue
            selected.append(j);negatives.append(int(negative))
        loss_value=None;gru_gradient=0.0
        self.optimizer.zero_grad(set_to_none=True)
        if selected:
            chosen=np.asarray(selected,dtype=np.int64);negatives=np.asarray(negatives,dtype=np.int64)
            positive=self.model.pair_scores(users[chosen],items[chosen],t,self.history)
            negative=self.model.pair_scores(users[chosen],negatives,t,self.history)
            loss=F.softplus(-positive).mean()+F.softplus(negative).mean()
            if not torch.isfinite(loss):raise ValueError('Non-finite TGN loss')
            loss.backward()
            for p in self.model.parameters():
                if p.grad is not None and not torch.isfinite(p.grad).all():raise ValueError('Non-finite gradient')
            gru_gradient=sum(float(p.grad.norm()) for p in self.model.gru.parameters() if p.grad is not None)
            torch.nn.utils.clip_grad_norm_(self.model.parameters(),5.0);self.optimizer.step();loss_value=float(loss.detach())
        # Every positive, including no-negative events, commits only AFTER group predictions/optimization.
        self.model.commit_group(users,items,a['behavior_id'][start:end],t)
        self.gate.finish(update=True)
        row={'group':self.gate.version,'start':int(start),'end':int(end),'timestamp':t,'events':end-start,'loss_examples':len(selected),
             'no_candidate_events':skipped,'loss':loss_value,'gru_gradient_norm':gru_gradient}
        self.log.append(row);return row
    def save(self,path,config,source_fingerprint):
        if self.gate.open is not None:raise ValueError('Cannot checkpoint open group')
        complete=self.gate.next_train==len(self.arrays['train']['timestamp'])
        frozen=self.gate.checkpoint() if complete else None
        state={'model':self.model.state_dict(),'memory':self.model.compact_memory(),'optimizer':self.optimizer.state_dict(),
               'config':config,'next_train':self.gate.next_train,'memory_version':self.gate.version,'training_complete':complete,
               'frozen_gate':frozen,'numpy_rng_state':self.rng.bit_generator.state,'torch_rng_state':torch.get_rng_state(),
               'source_fingerprint':source_fingerprint,'log':self.log}
        torch.save(state,path);return state
    def restore(self,path,source_fingerprint):
        state=torch.load(path,map_location='cpu',weights_only=True)
        if state['source_fingerprint']!=source_fingerprint:raise ValueError('Data checkpoint mismatch')
        self.model.load_state_dict(state['model']);self.model.restore_memory(state['memory']);self.optimizer.load_state_dict(state['optimizer'])
        next_row=int(state['next_train']);ts=self.arrays['train']['timestamp']
        if not 0<=next_row<=len(ts) or (0<next_row<len(ts) and ts[next_row]==ts[next_row-1]):raise ValueError('Checkpoint splits timestamp group')
        if next_row<len(ts) and len(state['memory']['ids']) and torch.any(state['memory']['last_update']>=int(ts[next_row])):raise ValueError('Checkpoint future memory')
        self.gate.reset()
        if state['training_complete']:self.gate.load_checkpoint(state['frozen_gate'])
        else:self.gate.next_train=next_row;self.gate.version=int(state['memory_version'])
        self.rng=np.random.default_rng();self.rng.bit_generator.state=state['numpy_rng_state'];torch.set_rng_state(state['torch_rng_state']);self.log=state['log']
        return state
    @torch.no_grad()
    def evaluate_group(self,ids,phase,policy,k=20):
        self.gate.begin(np.asarray(ids,dtype=np.int64),phase)
        self.model.eval();a=self.arrays[phase];rows=np.asarray(ids)-self.offsets[phase];t=int(a['timestamp'][rows[0]])
        version=self.gate.version;result=[]
        for row in rows:
            user=int(a['user_index'][row]);target=int(a['item_index'][row])
            rec,route=policy.recommend(user,k,lambda u,kk:self.model.full_catalog_topk(u,t,self.history,policy.train_items,kk))
            hit=np.flatnonzero(rec==target);recall=float(bool(len(hit)));ndcg=float(1/np.log2(int(hit[0])+2)) if len(hit) else 0.0
            result.append({'user':user,'target':target,'route':route,'recall_at_k':recall,'ndcg_at_k':ndcg})
        self.gate.finish(update=False)
        if self.gate.version!=version:raise ValueError('Evaluation mutated memory version')
        return result

