"""Frozen Train memory, but temporal embeddings and scores vary for EACH query timestamp."""
from pathlib import Path
import gc
import json
import numpy as np
import torch
from torch.nn import functional as F
from .data import sha256
from .training import atomic_json,module
from .tgn import TGN


def latest_history(data,k=5):
    folder=data.indices/('latest_history_k'+str(k));folder.mkdir(exist_ok=True)
    manifest=folder/'manifest.json'
    source=sha256(data.sampling/'sampling_leakage_report.json')
    if manifest.exists():
        old=json.loads(manifest.read_text())
        if old['source']==source and all(sha256(folder/p)==h for p,h in old['sha256'].items()):return folder
    runtime=module('validated_sampling_index',data.sampling/'sampling_runtime.py')
    index=runtime.TemporalNeighborIndex(data.sampling/'train_temporal_index');N=data.au+data.ai
    specs={'neighbors':np.int32,'timestamps':np.int64,'behaviors':np.uint8,'mask':np.bool_}
    out={key:np.lib.format.open_memmap(folder/(key+'.npy'),mode='w+',dtype=dtype,shape=(N,k)) for key,dtype in specs.items()}
    for start in range(0,N,100000):
        end=min(start+100000,N);nodes=np.arange(start,end);lo=index.indptr[nodes];hi=index.indptr[nodes+1]
        positions=hi[:,None]-np.arange(k,0,-1);mask=positions>=lo[:,None];safe=np.clip(positions,0,len(index.timestamps)-1)
        out['neighbors'][start:end]=np.where(mask,index.neighbors[safe],0)
        out['timestamps'][start:end]=np.where(mask,index.timestamps[safe],0)
        out['behaviors'][start:end]=np.where(mask,index.behaviors[safe],0);out['mask'][start:end]=mask
    for a in out.values():a.flush()
    del out
    atomic_json({'source':source,'k':k,'rows':N,'sha256':{p.name:sha256(p) for p in folder.glob('*.npy')}},manifest)
    return folder


class FrozenTGNScorer:
    def __init__(self,model,memory,neighbors,timestamps,behaviors,mask,cutoff,time_origin,max_time,
                 device='cuda',node_batch=32768,pair_batch=65536):
        self.device=torch.device(device);self.model=model.eval();self.cutoff=int(cutoff)
        if self.device.type=='cuda':torch.backends.cuda.matmul.allow_tf32=False
        self.origin=int(time_origin);self.max_time=int(max_time);self.period=self.max_time-self.origin+2
        self.node_batch=int(node_batch);self.pair_batch=int(pair_batch)
        for parameter in self.model.parameters():parameter.requires_grad_(False)
        self.memory=torch.as_tensor(np.array(memory,copy=True),device=self.device)
        self.neighbors=torch.as_tensor(np.array(neighbors,copy=True),dtype=torch.int64,device=self.device)
        self.times=torch.as_tensor(np.array(timestamps,copy=True),device=self.device)
        self.behaviors=torch.as_tensor(np.array(behaviors,copy=True),dtype=torch.int64,device=self.device)
        self.mask=torch.as_tensor(np.array(mask,copy=True),dtype=torch.bool,device=self.device)
        delta=np.log1p(np.arange(self.max_time-self.origin+2,dtype=np.float64)).astype(np.float32)
        with torch.no_grad():
            inputs=torch.as_tensor(delta,device=self.device)[:,None]
            self.time_table=torch.cos(self.model.time_encoding(inputs))

    @classmethod
    def from_dataset(cls,data,seed,device='cuda'):
        folder=data.out/'tgn'/str(seed);path=folder/'last.pt'
        checkpoint=torch.load(path,map_location='cpu',weights_only=True)
        if not checkpoint['training_complete'] or checkpoint['fingerprint']!=data.fingerprint:
            raise ValueError('Completed matching Train memory is required')
        cfg=checkpoint['config'];model=TGN(data.au,data.ai,cfg['dim'],cfg['history_k']).to(device)
        model.load_state_dict(checkpoint['model']);model.restore_memory(checkpoint['memory'])
        del checkpoint;gc.collect()
        cache=folder/'frozen_memory.npy';manifest=folder/'frozen_memory_manifest.json';checkpoint_hash=sha256(path)
        valid=False
        if cache.exists() and manifest.exists():
            old=json.loads(manifest.read_text());valid=old['checkpoint_sha256']==checkpoint_hash and old['memory_sha256']==sha256(cache)
        if not valid:
            arr=np.lib.format.open_memmap(cache,mode='w+',dtype=np.float32,shape=(data.au+data.ai,cfg['dim']))
            with torch.no_grad():
                for start in range(0,len(arr),100000):
                    end=min(start+100000,len(arr));values=model.memory(np.arange(start,end))
                    if not torch.isfinite(values).all():raise ValueError('Non-finite frozen neural memory')
                    arr[start:end]=values.cpu().numpy()
            arr.flush();del arr
            atomic_json({'checkpoint_sha256':checkpoint_hash,'memory_sha256':sha256(cache),
                'semantics':'Freeze ONLY Train neural memory. Temporal embedding/score still uses every event query timestamp.'},manifest)
        # Raw-message replay buffers are unnecessary once the immutable memory cache is materialized.
        model.raw_messages=torch.empty((0,2*cfg['dim']+5),device=device)
        model.previous_memory=torch.empty((0,cfg['dim']),device=device)
        model.last_update=torch.empty(0,dtype=torch.int64,device=device);model.active=torch.empty(0,dtype=torch.bool,device=device)
        gc.collect()
        if str(device).startswith('cuda'):torch.cuda.empty_cache()
        history=latest_history(data,cfg['history_k'])
        result=cls(model,np.load(cache,mmap_mode='r'),
            np.load(history/'neighbors.npy',mmap_mode='r'),np.load(history/'timestamps.npy',mmap_mode='r'),
            np.load(history/'behaviors.npy',mmap_mode='r'),np.load(history/'mask.npy',mmap_mode='r'),
            cutoff=1512057599,time_origin=1511539200,max_time=1512316799,device=device)
        if result.device.type=='cuda' and cfg['dim'] in (4,8,16,32):
            result.enable_fused(data.indices/'fused_tgn_inference',
                checkpoint_hash+sha256(history/'manifest.json')+sha256(cache),data.nu,data.ni)
        return result

    def enable_fused(self,folder,key,known_users=None,known_items=None):
        from .fused_tgn import FusedTemporalInference
        # Existing graphs are no longer used; release their private activation pools.
        for name in list(vars(self)):
            if name.startswith('encoder_') or name.startswith('link_'):delattr(self,name)
        self.query_keys=np.empty(0,np.int64)
        self.query_embeddings=torch.empty((0,self.model.dim),device=self.device)
        self.fused=FusedTemporalInference(self,folder,key,known_users,known_items)
        self.source_fingerprint=self.fused.source_fingerprint

    @torch.no_grad()
    def _encode_block(self,nodes,timestamps):
        if hasattr(self,'fused'):return self.fused.encode(nodes,timestamps)
        # Fixed padded shapes keep the numeric evaluation path invariant across target/candidate batches.
        count=len(nodes);padded_nodes=np.empty(self.node_batch,np.int64);padded_times=np.empty(self.node_batch,np.int64)
        padded_nodes[:count]=nodes;padded_times[:count]=timestamps
        padded_nodes[count:]=nodes[0];padded_times[count:]=timestamps[0]
        if self.device.type=='cuda':
            if not hasattr(self,'encoder_graph'):self._capture_encoder()
            # Blocking transfer completes before the CPU input buffer is reused;
            # replay and downstream tensor copies are ordered on the same stream.
            self.encoder_host.numpy()[0]=padded_nodes;self.encoder_host.numpy()[1]=padded_times
            self.encoder_input.copy_(self.encoder_host,non_blocking=False)
            self.encoder_graph.replay()
            return self.encoder_output[:count]
        ids=torch.as_tensor(padded_nodes,device=self.device);t=torch.as_tensor(padded_times,device=self.device)
        return self._encode_tensors(ids,t)[:count]

    @torch.no_grad()
    def _capture_encoder(self):
        self.encoder_host=torch.empty((2,self.node_batch),dtype=torch.int64,pin_memory=True)
        self.encoder_host[0].zero_();self.encoder_host[1].fill_(self.cutoff+1)
        self.encoder_input=torch.empty((2,self.node_batch),dtype=torch.int64,device=self.device)
        self.encoder_input.copy_(self.encoder_host)
        stream=torch.cuda.Stream();stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(stream):
            for _ in range(3):temporary=self._encode_tensors(self.encoder_input[0],self.encoder_input[1])
        torch.cuda.current_stream().wait_stream(stream);torch.cuda.synchronize();del temporary
        self.encoder_graph=torch.cuda.CUDAGraph()
        with torch.cuda.graph(self.encoder_graph):
            self.encoder_output=self._encode_tensors(self.encoder_input[0],self.encoder_input[1])
        torch.cuda.synchronize()

    @torch.no_grad()
    def _encode_tensors(self,ids,t):
        own=self.memory[ids];neighbor_memory=self.memory[self.neighbors[ids]];mask=self.mask[ids]
        dt=torch.where(mask,t[:,None]-self.times[ids],torch.zeros((),dtype=torch.int64,device=self.device))
        te=self.time_table[dt];be=self.model.behavior_embedding(self.behaviors[ids])
        features=torch.cat([neighbor_memory,te,be],-1)
        logits=(self.model.query(own)[:,None,:]*self.model.key(features)).sum(-1)/(self.model.dim**.5)
        weights=torch.softmax(logits.masked_fill(~mask,-1e9),-1)*mask
        weights/=weights.sum(-1,keepdim=True).clamp_min(1e-12)
        context=(weights[...,None]*self.model.value(features)).sum(1)
        return self.model.output(torch.cat([own,context],-1))

    @torch.no_grad()
    def prepare_queries(self,users,targets,timestamps):
        """Cache user encodings for this rank call, keyed by BOTH user and time."""
        users=np.asarray(users,dtype=np.int64);times=np.asarray(timestamps,dtype=np.int64)
        if np.any(times<=self.cutoff) or np.any(times>self.max_time):raise ValueError('Invalid query time')
        keys=users*self.period+(times-self.origin);unique=np.unique(keys)
        self.query_keys=unique
        self.query_embeddings=torch.empty((len(unique),self.model.dim),device=self.device)
        for start in range(0,len(unique),self.node_batch):
            end=min(start+self.node_batch,len(unique));key=unique[start:end]
            self.query_embeddings[start:end]=self._encode_block(key//self.period,key%self.period+self.origin)
        if hasattr(self,'link_graph') and len(unique)<=4096:
            self.link_users[:len(unique)].copy_(self.query_embeddings)
        return self.paired_score(users,targets,times)

    @torch.no_grad()
    def _candidate_inputs(self,users,timestamps,candidates):
        """Exact shared-candidate grid, encoding each (item,timestamp) once.

        Fixed padded neural shapes match paired_score; the saved Train memory
        never changes and each encoding still receives its actual query time.
        """
        users=np.asarray(users,dtype=np.int64);times=np.asarray(timestamps,dtype=np.int64)
        candidates=np.asarray(candidates,dtype=np.int64);W=len(candidates)
        if not W or not len(users):raise ValueError('Empty score grid')
        if np.any(candidates<0) or np.any(candidates>=self.model.n_items):raise ValueError('Candidate bounds')
        keys=users*self.period+(times-self.origin);position=np.searchsorted(self.query_keys,keys)
        if np.any(position>=len(self.query_keys)) or np.any(self.query_keys[position]!=keys):
            raise ValueError('Prepare this exact user/timestamp query before scoring candidates')
        unique_times,inverse=np.unique(times,return_inverse=True)
        item_nodes=np.tile(self.model.n_users+candidates,len(unique_times));item_times=np.repeat(unique_times,W)
        if hasattr(self,'fused'):
            # Each node is independent in the fused kernel: one transfer/launch
            # preserves canonical scores and removes thousands of tiny copies.
            return self._encode_block(item_nodes,item_times),position,inverse
        encoded=torch.empty((len(item_nodes),self.model.dim),device=self.device)
        for start in range(0,len(item_nodes),self.node_batch):
            end=min(start+self.node_batch,len(item_nodes))
            encoded[start:end]=self._encode_block(item_nodes[start:end],item_times[start:end])
        return encoded,position,inverse

    @torch.no_grad()
    def candidate_scores(self,users,timestamps,candidates):
        encoded,position,inverse=self._candidate_inputs(users,timestamps,candidates);W=len(candidates)
        if hasattr(self,'fused'):
            return self.fused.grid(self.query_embeddings,encoded,position,inverse,W)
        if self.device.type=='cuda' and len(self.query_keys)<=4096 and len(users)<=4096 and len(encoded)<=131072:
            if not hasattr(self,'link_graph'):self._capture_link()
            self.link_users[:len(self.query_keys)].copy_(self.query_embeddings)
            self.link_items[:len(encoded)].copy_(encoded)
            pack=self.link_host.numpy();pack.fill(0)
            pack[0]=W;pack[2]=len(users)*W;pack[3:3+len(users)]=position
            pack[4099:4099+len(users)]=inverse
            N=len(users)*W;output=np.empty(N,np.float32)
            for start in range(0,N,self.pair_batch):
                end=min(start+self.pair_batch,N);pack[1]=start
                self.link_input.copy_(self.link_host,non_blocking=False);self.link_graph.replay()
                output[start:end]=self.link_output[:end-start].cpu().numpy()
            return output.reshape(len(users),W)
        lookup=torch.as_tensor(position,device=self.device);time_row=torch.as_tensor(inverse,device=self.device)
        N=len(users)*W;output=np.empty(N,np.float32)
        for start in range(0,N,self.pair_batch):
            end=min(start+self.pair_batch,N);count=end-start
            flat=torch.arange(start,end,device=self.device);row=flat//W;column=flat%W
            u=self.query_embeddings[lookup[row]];i=encoded[time_row[row]*W+column]
            raw=torch.empty((self.pair_batch,3*self.model.dim),device=self.device)
            raw[:count]=torch.cat([u,i,u*i],-1);raw[count:]=raw[0]
            output[start:end]=self.model.link(raw).squeeze(-1)[:count].cpu().numpy()
        return output.reshape(len(users),W)

    @torch.no_grad()
    def candidate_counts(self,users,targets,timestamps,candidates,target_scores):
        if hasattr(self,'fused'):
            encoded,position,inverse=self._candidate_inputs(users,timestamps,candidates)
            return self.fused.rank_counts(self.query_embeddings,encoded,position,inverse,candidates,targets,target_scores)
        values=self.candidate_scores(users,timestamps,candidates)
        if not np.isfinite(values).all():raise ValueError('Non-finite candidate scores')
        better=(values>target_scores[:,None])|((values==target_scores[:,None])&(candidates[None,:]<targets[:,None]))
        better&=candidates[None,:]!=targets[:,None]
        return better.sum(1).astype(np.int32)

    @torch.no_grad()
    def _link_grid(self):
        x=self.link_input;W=x[0];start=x[1];total=x[2]
        flat=self.link_flat+start;flat=torch.where(flat<total,flat,start)
        row=flat//W;column=flat%W
        u=self.link_users[x[3:4099][row]]
        i=self.link_items[x[4099:8195][row]*W+column]
        return self.model.link(torch.cat([u,i,u*i],-1)).squeeze(-1)

    @torch.no_grad()
    def _capture_link(self):
        self.link_host=torch.zeros(8195,dtype=torch.int64,pin_memory=True)
        self.link_host[0]=self.link_host[2]=1
        self.link_input=self.link_host.to(self.device)
        self.link_users=torch.zeros((4096,self.model.dim),device=self.device)
        self.link_items=torch.zeros((131072,self.model.dim),device=self.device)
        self.link_flat=torch.arange(self.pair_batch,device=self.device)
        stream=torch.cuda.Stream();stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(stream):
            for _ in range(3):temporary=self._link_grid()
        torch.cuda.current_stream().wait_stream(stream);torch.cuda.synchronize();del temporary
        self.link_graph=torch.cuda.CUDAGraph()
        with torch.cuda.graph(self.link_graph):self.link_output=self._link_grid()
        torch.cuda.synchronize()

    @torch.no_grad()
    def paired_score(self,users,items,timestamps):
        users=np.asarray(users,dtype=np.int64);items=np.asarray(items,dtype=np.int64);times=np.asarray(timestamps,dtype=np.int64)
        if np.any(times<=self.cutoff) or np.any(times>self.max_time):raise ValueError('Query time outside the frozen-Train evaluation window')
        nodes=np.concatenate([users,self.model.n_users+items]);ts=np.concatenate([times,times])
        encoded_key=nodes*self.period+(ts-self.origin)
        unique,inverse=np.unique(encoded_key,return_inverse=True)
        unique_nodes=unique//self.period;unique_times=unique%self.period+self.origin
        embeddings=torch.empty((len(unique),self.model.dim),device=self.device)
        for start in range(0,len(unique),self.node_batch):
            end=min(start+self.node_batch,len(unique));embeddings[start:end]=self._encode_block(unique_nodes[start:end],unique_times[start:end])
        if hasattr(self,'fused'):return self.fused.paired(embeddings,inverse,len(users))
        output=np.empty(len(users),np.float32);N=len(users)
        for start in range(0,N,self.pair_batch):
            end=min(start+self.pair_batch,N);count=end-start
            u=embeddings[torch.as_tensor(inverse[start:end],device=self.device)]
            i=embeddings[torch.as_tensor(inverse[N+start:N+end],device=self.device)]
            raw=torch.empty((self.pair_batch,3*self.model.dim),device=self.device)
            raw[:count]=torch.cat([u,i,u*i],-1);raw[count:]=raw[0]
            output[start:end]=self.model.link(raw).squeeze(-1)[:count].cpu().numpy()
        return output
