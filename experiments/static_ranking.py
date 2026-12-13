"""Exact reusable full-catalogue Top 20 for time-independent CF models."""
from pathlib import Path
import gc
import json
import time
import numpy as np
import torch
from .data import sha256
from .training import atomic_json,append_log


def packed_score_keys(scores,item_ids):
    """Lexicographic (float32 score descending, item ID ascending), without epsilon."""
    if scores.dtype!=torch.float32:raise ValueError('Canonical float32 scores required')
    if not torch.isfinite(scores).all():raise ValueError('Non-finite ranking score')
    scores=scores.contiguous();scores[scores==0]=0.0 # Canonicalize negative zero.
    keys=scores.view(torch.int32).to(torch.int64)
    negative=keys<0
    selector=torch.where(negative,-1,0x80000000)
    keys.bitwise_xor_(selector);del selector,negative
    keys.bitwise_and_(0xffffffff);keys.sub_(0x80000000);keys.bitwise_left_shift_(32)
    keys.bitwise_or_(0xffffffff-item_ids)
    return keys


class StaticTopK:
    def __init__(self,recommendations,complete,certified_miss=None,target_keys=None,n_items=None):
        self.recommendations=recommendations;self.complete=complete;self.certified_miss=certified_miss
        self.target_keys=target_keys;self.n_items=n_items
    def topk_rank(self,users,targets):
        users=np.asarray(users,dtype=np.int64);targets=np.asarray(targets,dtype=np.int64)
        full=self.complete[users]
        safe=full if self.certified_miss is None else full|self.certified_miss[users]
        if not np.all(safe):raise ValueError('Incomplete user rank cache')
        if (~full).any():
            keys=users[~full]*self.n_items+targets[~full]
            pos=np.searchsorted(self.target_keys,keys)
            valid=pos<len(self.target_keys)
            if not valid.all() or not np.all(self.target_keys[pos]==keys):
                raise ValueError('Target is outside this split-specific miss certificate')
        ranks=np.full(len(users),-1,np.int32)
        matches=self.recommendations[users[full]]==targets[full,None]
        ranks[full]=np.where(matches.any(1),matches.argmax(1)+1,-1)
        return ranks


def screen_all_targets(query,items,target_items,target_users,candidate_ids,k,item_batch):
    """Prove every requested target misses using >=K better catalogue items.

    All score matrices have the same padded shape as exhaustive ranking.
    A screened user is valid ONLY for the specific split's requested targets.
    """
    device=query.device;B=len(query)
    maximum=torch.full((B,),-torch.inf,dtype=torch.float32,device=device)
    unique,inverse=np.unique(target_items,return_inverse=True)
    for start in range(0,len(unique),item_batch):
        end=min(start+item_batch,len(unique));block=torch.zeros((item_batch,items.shape[1]),device=device)
        block[:end-start]=items[torch.as_tensor(unique[start:end],device=device)]
        scores=query@block.T
        mask=(inverse>=start)&(inverse<end)
        us=torch.as_tensor(target_users[mask],device=device)
        values=scores[us,torch.as_tensor(inverse[mask]-start,device=device)]
        maximum.scatter_reduce_(0,us,values,reduce='amax',include_self=True)
    block=torch.zeros((item_batch,items.shape[1]),device=device);count=len(candidate_ids)
    block[:count]=items[torch.as_tensor(candidate_ids,device=device)]
    scores=query@block.T
    if count<k:return np.zeros(B,dtype=bool)
    scores[:,count:]=-torch.inf
    boundary=torch.topk(scores,k,dim=1,sorted=True).values[:,-1]
    return (boundary>maximum).cpu().numpy()


def load_or_build(data,kind,seed,split='validation',device='cuda',k=20,user_batch=512,item_batch=32768):
    from filelock import FileLock
    folder=data.out/kind/str(seed);checkpoint=folder/'last.pt'
    signature={'checkpoint_sha256':sha256(checkpoint),'embedding_sha256':
        {name:sha256(folder/name) for name in ['user_embeddings.npy','item_embeddings.npy']},'k':k,'score_dtype':'float32',
        'tie_break':'ascending item_index, exact packed IEEE score keys','fingerprint':data.fingerprint}
    meta=folder/'topk_cache_manifest.json';rec_path=folder/'recommendations.npy';done_path=folder/'ranked_users.npy'
    with FileLock(str(folder/'topk_cache.lock'),timeout=0):
        new=not(meta.exists() and rec_path.exists() and done_path.exists())
        if not new:
            old=json.loads(meta.read_text());new=old['signature']!=signature
        if new:
            rec=np.lib.format.open_memmap(rec_path,mode='w+',dtype=np.int32,shape=(data.nu,k))
            done=np.lib.format.open_memmap(done_path,mode='w+',dtype=np.bool_,shape=(data.nu,));done[:]=False;done.flush()
            atomic_json({'signature':signature,'complete_users':0},meta)
        else:
            rec=np.load(rec_path,mmap_mode='r+');done=np.load(done_path,mmap_mode='r+')
        # Evaluation targets select inference work/certify ranks; parameters stay frozen.
        required=np.unique(data.arrays[split]['user_index']);required=required[required<data.nu]
        a=data.arrays[split];held_users=np.asarray(a['user_index']);held_items=np.asarray(a['item_index'])
        warm=(held_users<data.nu)&(held_items<data.ni)
        target_keys=np.unique(held_users[warm].astype(np.int64)*data.ni+held_items[warm])
        miss_path=folder/(split+'_certified_miss_users.npy');miss_meta=folder/(split+'_screen_manifest.json')
        miss_signature={'signature':signature,'split':split,'proof':'20 catalogue items exceed every queried target key',
            'ranking_shapes':[user_batch,item_batch]}
        if miss_path.exists() and miss_meta.exists() and json.loads(miss_meta.read_text())==miss_signature:
            miss=np.load(miss_path,mmap_mode='r+')
        else:
            miss=np.lib.format.open_memmap(miss_path,mode='w+',dtype=np.bool_,shape=(data.nu,));miss[:]=False;miss.flush()
            atomic_json(miss_signature,miss_meta)
        pending=required[~(done[required]|miss[required])]
        if len(pending):
            torch.set_num_threads(4)
            torch.backends.cuda.matmul.allow_tf32=False
            target=torch.device(device)
            users=torch.as_tensor(np.array(np.load(folder/'user_embeddings.npy',mmap_mode='r'),copy=True),device=target)
            items=torch.as_tensor(np.array(np.load(folder/'item_embeddings.npy',mmap_mode='r'),copy=True),device=target)
            if not torch.isfinite(users).all() or not torch.isfinite(items).all():raise ValueError('Non-finite embeddings')
            dot_bound=float(users.abs().max())*float(items.abs().max())*users.shape[1]
            if dot_bound>np.finfo(np.float32).max/4:raise ValueError('Unsafe float32 dot-product magnitude')
            # Distinct warm targets, sorted by user, support exact per-user screening.
            user_ids=target_keys//data.ni
            pointers=np.searchsorted(user_ids,np.arange(data.nu+1))
            from .evaluation import load_popularity
            screen_candidates=load_popularity(data,seed).order[:item_batch].astype(np.int64)
            began=time.perf_counter();completed=int((done|miss).sum());initial=completed
            uncertain_ids=[]
            for start in range(0,len(pending),user_batch):
                ids=pending[start:start+user_batch];B=len(ids)
                query=torch.empty((user_batch,users.shape[1]),device=target)
                query[:B]=users[torch.as_tensor(ids.astype(np.int64),device=target)];query[B:]=query[0]
                lo=pointers[ids];hi=pointers[ids+1];counts=hi-lo
                local=np.repeat(np.arange(B),counts)
                positions=np.repeat(lo,counts)+np.arange(int(counts.sum()))-np.repeat(np.cumsum(counts)-counts,counts)
                queried_items=(target_keys[positions]%data.ni).astype(np.int64)
                screened=screen_all_targets(query,items,queried_items,local,screen_candidates,k,item_batch)[:B]
                miss[ids[screened]]=True;miss.flush()
                uncertain_ids.extend(ids[~screened].tolist());completed+=int(screened.sum())
                if start==0 or (start//user_batch)%64==0 or start+B==len(pending):
                    append_log(folder/'ranking_cache.jsonl',{'model':kind,'split':split,'phase':'target_screen',
                        'screened_users':start+B,'total_pending':len(pending),'uncertain_users':len(uncertain_ids),
                        'seconds':time.perf_counter()-began})
            exhaustive=np.asarray(uncertain_ids,dtype=np.int64)
            for start in range(0,len(exhaustive),user_batch):
                ids=exhaustive[start:start+user_batch];B=len(ids)
                query=torch.empty((user_batch,users.shape[1]),device=target)
                query[:B]=users[torch.as_tensor(ids,device=target)];query[B:]=query[0]
                best=torch.full((user_batch,k),torch.iinfo(torch.int64).min,dtype=torch.int64,device=target)
                invalid=torch.zeros(1,dtype=torch.int32,device=target)
                for item_start in range(0,data.ni,item_batch):
                    end=min(item_start+item_batch,data.ni);count=end-item_start
                    block=torch.zeros((item_batch,items.shape[1]),device=target);block[:count]=items[item_start:end]
                    scores=query@block.T
                    item_ids=torch.arange(item_start,item_start+item_batch,device=target,dtype=torch.int64)
                    if target.type=='cuda':
                        from .fast_topk import exact_block_keys
                        keys=exact_block_keys(scores,item_start,count,k,invalid)
                        local=torch.topk(keys,k,dim=1,sorted=True).values
                    else:
                        keys=packed_score_keys(scores,item_ids)
                        if count<item_batch:keys[:,count:]=torch.iinfo(torch.int64).min
                        local=torch.topk(keys,k,dim=1,sorted=True).values
                    best=torch.topk(torch.cat([best,local],1),k,dim=1,sorted=True).values
                    del block,scores,keys,local
                selected=(0xffffffff-(best[:B]&0xffffffff)).to(torch.int32).cpu().numpy()
                if invalid.item():raise ValueError('Non-finite full-catalogue score')
                assert np.all(selected>=0) and np.all(selected<data.ni)
                rec[ids]=selected;rec.flush();done[ids]=True;done.flush()
                completed+=B
                if start==0 or (start//user_batch)%16==0 or start+B==len(exhaustive):
                    atomic_json({'signature':signature,'complete_users':completed,'required_split':split,
                        'required_users':len(required),'remaining_users':max(0,len(exhaustive)-(start+B))},meta)
                    append_log(folder/'ranking_cache.jsonl',{'model':kind,'split':split,'complete_users':completed,
                        'newly_completed':completed-initial,'pending_initially':len(pending),'seconds':time.perf_counter()-began})
            del users,items,query;gc.collect()
            if target.type=='cuda':torch.cuda.empty_cache()
        if not (done[required]|miss[required]).all():raise AssertionError('Missing required evaluation user')
        atomic_json({'signature':signature,'complete_users':len(required),'required_split':split,
            'required_users':len(required),'remaining_users':0,
            'exhaustive_users':int(done[required].sum()),'screened_users':int((miss[required]&~done[required]).sum())},meta)
    result=StaticTopK(rec,done,miss,target_keys,data.ni)
    result.provenance={'method':'Exact target rank certificates: screen all requested targets per user; exhaustive catalogue TopK for remaining users',
        'catalogue_items':data.ni,'required_users':len(required),'cache_manifest_sha256':sha256(meta),
        'signature':signature,'screen_manifest_sha256':sha256(miss_meta),'split':split,
        'exhaustive_users':int(done[required].sum()),'screened_users':int((miss[required]&~done[required]).sum())}
    return result
