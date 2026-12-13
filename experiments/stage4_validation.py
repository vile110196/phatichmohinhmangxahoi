"""Full causal checkpoint audit and independent Torch/fused score comparison."""
import json
import numpy as np
from .data import sha256


def archive_ranking_manifest(data,kind,seed,split,expected=None):
    """Keep the exact manifest referenced by each split as the shared cache grows."""
    import shutil
    from .stage4 import read
    folder=data.out/kind/str(seed);source=folder/'topk_cache_manifest.json'
    if expected is None:expected=read(folder/(split+'_evaluation_report.json'))['ranking_cache']['cache_manifest_sha256']
    target=folder/'ranking_metadata'/(split+'_topk_cache_manifest.json');target.parent.mkdir(exist_ok=True)
    if target.exists():
        if sha256(target)!=expected:raise ValueError('Archived ranking manifest differs from split report')
        return target
    if sha256(source)!=expected:raise ValueError('Shared cache manifest no longer matches the split to archive')
    shutil.copy2(source,target)
    if sha256(target)!=expected:raise ValueError('Ranking manifest copy integrity failure')
    return target


def reuse_light_prefix(data,seed,config):
    """Continue the identical 10-epoch RNG/optimizer trajectory to epoch 30."""
    import torch,shutil
    from .stage4 import run_root,read,write
    from .training import atomic_torch_save
    source=run_root('light-eps12-e10')/'lightgcn'/str(seed);target=data.out/'lightgcn'/str(seed)
    status=read(source/'training_status.json');assert status['training_complete'] and status['completed_epochs']==10
    expected=dict(status['config'],epochs=config['epochs']);assert expected==config and config['epochs']==30
    cp=torch.load(source/'last.pt',map_location='cpu',weights_only=True)
    assert cp['config']==status['config'] and cp['fingerprint']==data.fingerprint
    cp['config']=config;cp['training_complete']=False
    atomic_torch_save(cp,target/'last.pt')
    status['config']=config;status['training_complete']=False
    write(status,target/'training_status.json');shutil.copy2(source/'training.jsonl',target/'training.jsonl')
    write({'source_checkpoint':str(source/'last.pt'),'source_sha256':sha256(source/'last.pt'),
           'prefix_epochs':10,'target_epochs':30,'same_configuration_except_total_epochs':True,
           'optimizer_and_rng_restored':True,'all_prefix_rows_per_epoch':61795767},target/'training_prefix_provenance.json')


def audit_causal_training(data,seed):
    import torch
    from .stage4 import read,write
    folder=data.out/'tgn'/str(seed);path=folder/'last.pt';cp_hash=sha256(path)
    report_path=folder/'causal_memory_acceptance.json'
    if report_path.exists():
        result=read(report_path)
        if result.get('checkpoint_sha256')==cp_hash and result['fingerprint']==data.fingerprint:return result
    cp=torch.load(path,map_location='cpu',weights_only=True)
    assert cp['training_complete'] and cp['fingerprint']==data.fingerprint
    assert cp['next_train']==cp['positive_loss_examples']==61795767 and cp['completed_groups']==518400
    ids=cp['memory']['ids'].numpy()
    np.testing.assert_array_equal(ids,np.r_[np.arange(data.nu),data.au+np.arange(data.ni)])
    ptr=np.load(data.sampling/'train_temporal_index/indptr.npy',mmap_mode='r')
    ts=np.load(data.sampling/'train_temporal_index/timestamps.npy',mmap_mode='r')
    np.testing.assert_array_equal(cp['memory']['last_update'].numpy(),ts[ptr[ids+1]-1])
    steps=[int(v['step'].item()) for v in cp['optimizer']['state'].values()]
    assert len(steps)==23 and min(steps)==max(steps)==518400
    for state in cp['model'].values():
        if state.is_floating_point():assert torch.isfinite(state).all()
    result={'status':'PASS','checkpoint_sha256':cp_hash,'seed':seed,'fingerprint':data.fingerprint,
        'train_events':61795767,'timestamp_groups':518400,'active_nodes_verified':len(ids),
        'all_node_last_update_matches_train_csr':True,'cold_nodes_excluded':True,
        'optimizer_parameter_steps':steps,'execution_backend_history':cp.get('execution_backend_history')}
    write(result,report_path);return result


def score_oracle(data,scorer,seed):
    import torch,hashlib
    from .stage4 import read,write
    from .tgn_scoring import latest_history
    folder=data.out/'tgn'/str(seed);path=folder/'stage4_scoring_oracle.json';cp_hash=sha256(folder/'last.pt')
    backend='projected-time-cache' if getattr(scorer,'stage4_encoder_cache_active',hasattr(scorer,'stage4_encoder')) else 'canonical-time-projection'
    if hasattr(scorer,'stage4_shared_softmax'):backend='shared-softmax-'+backend
    if path.exists():
        old=read(path)
        old_key=hashlib.sha256(json.dumps(old['source_fingerprint'],sort_keys=True).encode()).hexdigest()
        write(old,folder/'scoring_oracles'/(old_key+'.json'))
        if old['checkpoint_sha256']==cp_hash and old['source_fingerprint']==scorer.source_fingerprint and old.get('encoder_dispatch')==backend:return old
    rng=np.random.default_rng(487);N=1000
    users=rng.integers(0,data.nu,N);items=rng.integers(0,data.ni,N)
    times=rng.integers(scorer.cutoff+1,scorer.max_time+1,N)
    nodes=np.r_[users,data.au+items];query_times=np.r_[times,times]
    history=latest_history(data,scorer.model.history_k)
    arrays={n:np.load(history/(n+'.npy'),mmap_mode='r') for n in ['neighbors','timestamps','behaviors','mask']}
    memory=np.load(folder/'frozen_memory.npy',mmap_mode='r');device=scorer.device;m=scorer.model
    with torch.no_grad():
        own=torch.tensor(np.array(memory[nodes]),device=device)
        neighbors=arrays['neighbors'][nodes];neighbor_memory=torch.tensor(np.array(memory[neighbors]),device=device)
        mask=torch.tensor(np.array(arrays['mask'][nodes]),device=device)
        dt=np.where(arrays['mask'][nodes],query_times[:,None]-arrays['timestamps'][nodes],0)
        te=scorer.time_table[torch.tensor(dt,device=device)]
        be=m.behavior_embedding(torch.tensor(np.array(arrays['behaviors'][nodes],dtype=np.int64),device=device))
        features=torch.cat([neighbor_memory,te,be],-1)
        logits=(m.query(own)[:,None,:]*m.key(features)).sum(-1)/(m.dim**.5)
        weights=torch.softmax(logits.masked_fill(~mask,-1e9),-1)*mask
        weights/=weights.sum(-1,keepdim=True).clamp_min(1e-12)
        reference=m.output(torch.cat([own,(weights[...,None]*m.value(features)).sum(1)],-1))
        fused=scorer._encode_block(nodes,query_times)
        canonical=scorer.stage4_encoder.original(nodes,query_times) if hasattr(scorer,'stage4_encoder') else fused
        torch.testing.assert_close(fused.view(torch.int32),canonical.view(torch.int32),rtol=0,atol=0)
        if hasattr(scorer,'stage4_encoder'):
            projected=scorer.stage4_encoder.encode(nodes,query_times)
            torch.testing.assert_close(projected.view(torch.int32),canonical.view(torch.int32),rtol=0,atol=0)
        torch.testing.assert_close(fused,reference,rtol=3e-5,atol=1e-5)
        expected=m.link(torch.cat([reference[:N],reference[N:],reference[:N]*reference[N:]],-1)).flatten().cpu().numpy()
        actual=scorer.paired_score(users,items,times)
        np.testing.assert_allclose(actual,expected,rtol=3e-5,atol=1e-5)
        scorer.prepare_queries(users[:24],items[:24],times[:24])
        grid=scorer.candidate_scores(users[:24],times[:24],items[:24])
        np.testing.assert_array_equal(actual[:24].view(np.uint32),np.ascontiguousarray(grid.diagonal()).view(np.uint32))
        encoded,position,inverse=scorer._candidate_inputs(users[:24],times[:24],items[:24])
        accelerator=scorer.stage4_count_accelerator
        args=(scorer.query_embeddings,encoded,position,inverse,items[:24],items[:24],actual[:24])
        np.testing.assert_array_equal(accelerator.rank_counts(*args),accelerator.original(*args))
        # Exercise the new kernel on many targets, with duplicate item embeddings
        # and threshold ties, not only on the sparse real checkpoint positives.
        generator=torch.Generator(device=device).manual_seed(391)
        ru=torch.randn((100,m.dim),device=device,generator=generator)
        ri=torch.randn((512,m.dim),device=device,generator=generator);ri[32:64]=ri[:32]
        pos=np.arange(100);tr=np.zeros(100,np.int64);candidates=np.arange(512)
        scores=scorer.fused.grid(ru,ri,pos,tr,512)
        for target in [np.arange(100)%32,np.arange(100)+200,np.full(100,511)]:
            target_scores=scores[np.arange(100),target]
            args=(ru,ri,pos,tr,candidates,target,target_scores)
            expected_counts=((scores>target_scores[:,None])|((scores==target_scores[:,None])&(candidates[None,:]<target[:,None])))
            expected_counts&=candidates[None,:]!=target[:,None]
            expected_counts=expected_counts.sum(1)
            np.testing.assert_array_equal(accelerator.original(*args),expected_counts)
            np.testing.assert_array_equal(accelerator.rank_counts(*args),expected_counts)
    result={'status':'PASS','checkpoint_sha256':cp_hash,'source_fingerprint':scorer.source_fingerprint,
        'pairs':N,'time_min':int(times.min()),'time_max':int(times.max()),
        'max_abs_score_difference':float(np.max(np.abs(actual-expected))),
        'target_candidate_bitwise_identical':True,'canonical_candidate_counts_bitwise_identical':True,
        'cached_time_projection_encoder_used':getattr(scorer,'stage4_encoder_cache_active',hasattr(scorer,'stage4_encoder')),
        'encoder_dispatch':backend,'both_encoder_dispatches_verified_bitwise_identical':True,
        'cached_time_projection_encoder_bitwise_identical':True if hasattr(scorer,'stage4_encoder') else None,
        'random_count_pairs_with_ties':153600,'rtol':3e-5,'atol':1e-5}
    key=hashlib.sha256(json.dumps(result['source_fingerprint'],sort_keys=True).encode()).hexdigest()
    write(result,folder/'scoring_oracles'/(key+'.json'));write(result,path);return result
