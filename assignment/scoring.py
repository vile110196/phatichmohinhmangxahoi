"""Frozen Train memory with actual query times, PyG oracle and normalized CUDA scorer."""
from pathlib import Path
import gc,json,hashlib
import numpy as np
import torch
import time,psutil
from .models import PyGTGN
from .revision import write,sha
from experiments.tgn_scoring import FrozenTGNScorer,latest_history

class PyGFrozenScorer(FrozenTGNScorer):
    @torch.no_grad()
    def _encode_tensors(self,ids,t):
        own=self.memory[ids];mask=self.mask[ids]
        neighbors=self.memory[self.neighbors[ids]]
        dt=torch.log1p(torch.where(mask,t[:,None]-self.times[ids],0).float())[...,None]
        return self.model.encode_components(own,neighbors,dt,self.behaviors[ids],mask)

class WaitingForPower(RuntimeError):pass

def enable_fusion(scorer,folder,key,n_users,n_items):
    scorer.enable_fused(folder,key,n_users,n_items)
    from experiments.stage4_softmax import enable
    from experiments.stage4_counts import enable as enable_counts
    enable(scorer);base_encode=scorer.fused.encode
    def normalized_encode(nodes,times):return scorer.model.normalization(base_encode(nodes,times))
    scorer.fused.encode=normalized_encode;enable_counts(scorer)
    return scorer

def load(data,seed):
    folder=data.out/'tgn'/str(seed);path=folder/'last.pt';cp_hash=sha(path)
    cp=torch.load(path,map_location='cpu',weights_only=True);cfg=cp['config']
    assert cp['training_complete'] and cp['next_train']==61795767 and cp['fingerprint']==data.fingerprint
    model=PyGTGN(data.au,data.ai,cfg['dim'],cfg['history_k'],cfg['use_time'],cfg['dropout'],True).cuda();model.load_state_dict(cp['model']);model.restore_memory(cp['memory']);del cp;gc.collect()
    memory_path=folder/'frozen_memory.npy';meta=folder/'frozen_memory_manifest.json'
    valid=memory_path.exists() and meta.exists() and json.loads(meta.read_text()).get('checkpoint_sha256')==cp_hash
    if valid:valid=sha(memory_path)==json.loads(meta.read_text())['memory_sha256']
    if not valid:
        memory=np.lib.format.open_memmap(memory_path,mode='w+',dtype=np.float32,shape=(data.au+data.ai,cfg['dim']))
        with torch.no_grad():
            for start in range(0,len(memory),65536):
                end=min(start+65536,len(memory));memory[start:end]=model.memory(np.arange(start,end)).cpu().numpy()
        memory.flush();del memory;write(meta,{'checkpoint_sha256':cp_hash,'memory_sha256':sha(memory_path)})
    model.raw_messages=torch.empty((0,2*cfg['dim']+5),device='cuda');model.previous_memory=torch.empty((0,cfg['dim']),device='cuda');model.last_update=torch.empty(0,dtype=torch.int64,device='cuda');model.active=torch.empty(0,dtype=torch.bool,device='cuda');gc.collect();torch.cuda.empty_cache()
    history=latest_history(data,5)
    scorer=PyGFrozenScorer(model,np.load(memory_path,mmap_mode='r'),*[np.load(history/(name+'.npy'),mmap_mode='r') for name in ['neighbors','timestamps','behaviors','mask']],cutoff=1512057599,time_origin=1511539200,max_time=1512316799,device='cuda')
    if not cfg['use_time']:scorer.time_table.copy_(scorer.time_table[:1].clone().expand_as(scorer.time_table))
    enable_fusion(scorer,data.out/'inference_coefficients',cp_hash+sha(history/'manifest.json')+sha(memory_path),data.nu,data.ni)
    scorer.source_fingerprint=dict(scorer.source_fingerprint,assignment_models=sha(Path(__file__).with_name('models.py')),assignment_scoring=sha(Path(__file__)),time_features=cfg['use_time'],normalization='LayerNorm eval',dropout='disabled at eval')
    oracle(data,scorer,seed,history,memory_path)
    original_counts=scorer.candidate_counts;last_check=[0.]
    def guarded_counts(*args,**kwargs):
        if time.monotonic()-last_check[0]>30:
            last_check[0]=time.monotonic();power=psutil.sensors_battery()
            if power is not None and not power.power_plugged and power.percent<=25:
                write(folder/'power_guard.json',{'status':'WAITING_FOR_POWER','phase':'validation','completed_shards_preserved':True,'battery_percent':power.percent})
                raise WaitingForPower('Validation shards saved; connect charger before resuming')
        return original_counts(*args,**kwargs)
    scorer.candidate_counts=guarded_counts
    return scorer

def oracle(data,scorer,seed,history,memory_path):
    """Independent PyG forward compared with fused inference; canonical rank consistency."""
    folder=data.out/'tgn'/str(seed);rng=np.random.default_rng(77);N=128
    users=rng.integers(0,data.nu,N);items=rng.integers(0,data.ni,N);ts=rng.integers(1512057600,1512316800,N)
    nodes=np.r_[users,data.au+items];times=np.r_[ts,ts]
    m=scorer.model;mem=np.load(memory_path,mmap_mode='r');neigh=np.load(history/'neighbors.npy',mmap_mode='r');ht=np.load(history/'timestamps.npy',mmap_mode='r');hb=np.load(history/'behaviors.npy',mmap_mode='r');mask=np.load(history/'mask.npy',mmap_mode='r')
    device='cuda'
    with torch.no_grad():
        mm=torch.as_tensor(np.array(mask[nodes]),device=device)
        dt=np.log1p(np.maximum(times[:,None]-ht[nodes],0)).astype(np.float32)
        reference=m.encode_components(torch.as_tensor(np.array(mem[nodes]),device=device),torch.as_tensor(np.array(mem[neigh[nodes]]),device=device),torch.as_tensor(dt[...,None],device=device),torch.as_tensor(np.array(hb[nodes]),dtype=torch.int64,device=device),mm)
        actual=scorer._encode_block(nodes,times)
        torch.testing.assert_close(actual,reference,rtol=3e-4,atol=3e-4)
        max_embedding_error=float((actual-reference).abs().max())
    # Pair and candidate grid MUST have identical score bits along canonical path.
    uu=users[:8];tt=np.full(8,1512187200);candidates=items[:16]
    paired=scorer.prepare_queries(uu,items[:8],tt);grid=scorer.candidate_scores(uu,tt,candidates)
    direct=scorer.paired_score(np.repeat(uu,16),np.tile(candidates,8),np.repeat(tt,16)).reshape(8,16)
    np.testing.assert_array_equal(grid,direct)
    if not m.use_time:
        one=scorer.paired_score(uu,items[:8],tt);two=scorer.paired_score(uu,items[:8],tt+86400);np.testing.assert_array_equal(one,two)
    write(folder/'scoring_oracle.json',{'status':'PASS','real_checkpoint':True,'checkpoint_sha256':sha(folder/'last.pt'),'pyg_queries':N,'max_embedding_abs_error':max_embedding_error,'pyg_vs_fused_tolerance':3e-4,'target_candidate_bitwise_identical':True,'time_off_invariant_verified':not m.use_time,'source_fingerprint':scorer.source_fingerprint})
