"""Exact event-level Recall/NDCG via rank certificates, never sampled metrics."""
from pathlib import Path
import json
import time
import os
import hashlib
import numpy as np
import torch
import pyarrow as pa
import pyarrow.parquet as pq
from .data import sha256
from .models import Popularity
from .training import atomic_json,append_log


class StaticScorer:
    def __init__(self,user_embeddings,item_embeddings,device='cuda'):
        self.device=torch.device(device)
        self.users=torch.as_tensor(np.array(user_embeddings,copy=True),device=self.device)
        self.items=torch.as_tensor(np.array(item_embeddings,copy=True),device=self.device)

    @torch.no_grad()
    def paired_score(self,users,items,timestamps):
        u=torch.as_tensor(np.asarray(users,dtype=np.int64),device=self.device)
        i=torch.as_tensor(np.asarray(items,dtype=np.int64),device=self.device)
        return (self.users[u]*self.items[i]).sum(-1).cpu().numpy()


def rank_certificates(scorer,users,targets,timestamps,item_order,k=20,max_pairs=None):
    """Return exact hit ranks, or a proven >k bound. Every candidate is unique.

    A miss needs only k known candidates outranking the target. A possible hit
    scans ALL remaining candidates. Thus the resulting Recall/NDCG are exact
    over the full catalogue, regardless of the Train-only candidate scan order.
    """
    users=np.asarray(users,dtype=np.int64);targets=np.asarray(targets,dtype=np.int64)
    if max_pairs is None:max_pairs=4194304 if hasattr(scorer,'fused') else 131072
    times=np.asarray(timestamps,dtype=np.int64);order=np.asarray(item_order,dtype=np.int64)
    N=len(users);count=np.zeros(N,dtype=np.int32);examined=np.zeros(N,dtype=np.int32)
    exact=np.full(N,-1,dtype=np.int32)
    target_score=scorer.prepare_queries(users,targets,times) if hasattr(scorer,'prepare_queries') else scorer.paired_score(users,targets,times)
    if not np.isfinite(target_score).all():raise ValueError('Non-finite target score')
    active=np.arange(N);position=0;block=32
    while len(active) and position<len(order):
        width=min(block,len(order)-position,max(1,max_pairs//max(1,len(active))))
        candidates=order[position:position+width]
        for start in range(0,len(active),max(1,max_pairs//width)):
            selected=active[start:start+max(1,max_pairs//width)]
            if hasattr(scorer,'candidate_counts'):
                added=scorer.candidate_counts(users[selected],targets[selected],times[selected],candidates,target_score[selected])
                count[selected]+=added;examined[selected]+=width
                continue
            if hasattr(scorer,'candidate_scores'):
                values=scorer.candidate_scores(users[selected],times[selected],candidates)
            else:
                us=np.repeat(users[selected],width);its=np.tile(candidates,len(selected));ts=np.repeat(times[selected],width)
                values=scorer.paired_score(us,its,ts).reshape(len(selected),width)
            if not np.isfinite(values).all():raise ValueError('Non-finite candidate score')
            better=(values>target_score[selected,None]) | ((values==target_score[selected,None])&(candidates[None,:]<targets[selected,None]))
            better&=candidates[None,:]!=targets[selected,None]
            count[selected]+=better.sum(1).astype(np.int32);examined[selected]+=width
        position+=width
        if position==len(order):exact[active]=count[active]+1
        active=active[count[active]<k]
        block=min(block*2,32768)
    lower=count+1
    hit=(exact>=1)&(exact<=k)
    if np.any(~hit & (lower<=k)):raise AssertionError('Uncertified rank result')
    return exact,lower,examined


def fit_popularity(data,seed):
    import duckdb
    folder=data.out/'popularity'/str(seed);folder.mkdir(parents=True,exist_ok=True)
    c=duckdb.connect()
    rows=c.execute('SELECT item_index,train_interactions FROM read_parquet(?) ORDER BY train_interactions DESC,item_index',
        [str(data.mapping/'train_popularity.parquet')]).df();c.close()
    order=rows.item_index.to_numpy(dtype=np.int32);counts=np.empty(data.ni,dtype=np.int64)
    counts[order]=rows.train_interactions.to_numpy(dtype=np.int64)
    if len(order)!=data.ni or int(counts.sum())!=61795767:raise ValueError('Popularity source mismatch')
    model=Popularity(order,counts)
    np.savez_compressed(folder/'popularity_model.npz',order=order,counts=counts,rank=model.rank)
    atomic_json({'training_complete':True,'model':'popularity','source_split':'train','train_events':int(counts.sum()),
        'n_items':data.ni,'applies_to':'Every user, not only cold-start','fingerprint':data.fingerprint,
        'model_sha256':sha256(folder/'popularity_model.npz')},folder/'training_status.json')
    return model


def load_popularity(data,seed):
    path=data.out/'popularity'/str(seed)/'popularity_model.npz'
    if not path.exists():return fit_popularity(data,seed)
    arrays=np.load(path);return Popularity(arrays['order'],arrays['counts'])


def load_scorer(data,kind,seed,device='cuda',split='validation'):
    folder=data.out/kind/str(seed)
    status=json.loads((folder/'training_status.json').read_text())
    if not status['training_complete'] or status['fingerprint']!=data.fingerprint:
        raise ValueError('Complete matching Train model required before loading an evaluation scorer')
    if kind in ('bpr-mf','lightgcn'):
        from .static_ranking import load_or_build
        return load_or_build(data,kind,seed,split,device)
    if kind=='tgn':
        from .tgn_scoring import FrozenTGNScorer
        return FrozenTGNScorer.from_dataset(data,seed,device)
    raise ValueError(kind)


def evaluate(data,kind,seed,split,scorer=None,k=20,event_batch=4096):
    if k!=20:raise ValueError('This experiment protocol is locked to K=20')
    if split not in ('validation','test'):raise ValueError('Held-out split required')
    folder=data.out/kind/str(seed);folder.mkdir(parents=True,exist_ok=True)
    status=json.loads((folder/'training_status.json').read_text())
    if not status['training_complete'] or status['fingerprint']!=data.fingerprint:raise ValueError('Complete matching Train model required')
    popularity=load_popularity(data,seed);a=data.arrays[split];N=len(a['timestamp'])
    output=folder/(split+'_rank_certificates.parquet');writer=None
    asset=folder/('popularity_model.npz' if kind=='popularity' else 'last.pt')
    signature={'model_sha256':sha256(asset),'fingerprint':data.fingerprint,'split':split,'seed':seed,
        'k':k,'event_batch':event_batch,'events':N,'torch':str(torch.__version__),
        'device':str(getattr(scorer,'device','static-topk')),'evaluation_source':sha256(Path(__file__)),
        'node_batch':getattr(scorer,'node_batch',None),'pair_batch':getattr(scorer,'pair_batch',None),
        'scoring_dependencies':getattr(scorer,'source_fingerprint',None),
        'scoring_source':sha256(Path(__file__).with_name('tgn_scoring.py' if kind=='tgn' else 'static_ranking.py'))}
    run_hash=hashlib.sha256(json.dumps(signature,sort_keys=True).encode()).hexdigest()
    shard_dir=folder/(split+'_shards')/run_hash
    report_shard_path=shard_dir.relative_to(data.out)
    if os.name=='nt':
        raw=str(shard_dir.resolve())
        prefix='\\\\?\\'
        if not raw.startswith(prefix):
            shard_dir=Path(prefix+('UNC\\'+raw[2:] if raw.startswith('\\\\') else raw))
    shard_dir.mkdir(parents=True,exist_ok=True)
    atomic_json(signature,shard_dir/'manifest.json')
    from .evaluation_resume import import_compatible_fused_shards
    compatible_imports=import_compatible_fused_shards(scorer,folder,split,signature,shard_dir)
    totals={group:{'events':0,'hits':0,'ndcg_sum':0.0} for group in ['all','warm','pv','fav','cart','buy']}
    behavior_names={0:'pv',1:'fav',2:'cart',3:'buy'}
    started=time.perf_counter();neural_candidates=0
    try:
        for start in range(0,N,event_batch):
            end=min(start+event_batch,N);B=end-start
            users=np.asarray(a['user_index'][start:end],dtype=np.int64);items=np.asarray(a['item_index'][start:end],dtype=np.int64)
            times=np.asarray(a['timestamp'][start:end],dtype=np.int64);behavior=np.asarray(a['behavior_id'][start:end])
            known_item=items<data.ni;warm=(users<data.nu)&known_item
            shard=shard_dir/(str(start).zfill(12)+'.parquet')
            reused=shard.exists()
            if reused:
                with shard.open('rb') as source:
                    table=pq.read_table(source)
                if table.num_rows!=B:raise ValueError('Incomplete evaluation shard')
                np.testing.assert_array_equal(table['event_id'].to_numpy(),np.arange(data.split_info[split]['event_offset']+start,data.split_info[split]['event_offset']+end))
                hit=table['hit_at_20'].to_numpy();ndcg=table['ndcg_at_20'].to_numpy()
                neural_candidates+=int(table['candidate_scores_computed'].to_numpy().sum())
            else:
                table=_score_batch(data,kind,popularity,scorer,users,items,times,start,end,split,k)
                hit=table['hit_at_20'].to_numpy();ndcg=table['ndcg_at_20'].to_numpy()
                neural_candidates+=int(table['candidate_scores_computed'].to_numpy().sum())
                temporary=shard.with_suffix('.parquet.tmp')
                with temporary.open('wb') as sink:
                    pq.write_table(table,sink,compression='zstd')
                os.replace(temporary,shard)
            masks={'all':np.ones(B,dtype=bool),'warm':warm}
            masks.update({name:behavior==value for value,name in behavior_names.items()})
            for group,mask in masks.items():
                totals[group]['events']+=int(mask.sum());totals[group]['hits']+=int(hit[mask].sum());totals[group]['ndcg_sum']+=float(ndcg[mask].sum())
            if writer is None:writer=pq.ParquetWriter(output,table.schema,compression='zstd')
            writer.write_table(table)
            progress={'model':kind,'split':split,'events':end,'total':N,'hits':totals['all']['hits'],
                'candidate_scores':neural_candidates,'seconds':time.perf_counter()-started,'reused_shard':reused,'shard_signature':run_hash}
            atomic_json(progress,folder/(split+'_evaluation_progress.json'))
            if start==0 or (start//event_batch)%16==0 or end==N:
                append_log(folder/(split+'_evaluation.jsonl'),progress)
    finally:
        if writer is not None:writer.close()
    assert totals['all']['events']==N and pq.read_metadata(output).num_rows==N
    rows=[]
    for group,values in totals.items():
        count=values['events'];rows.append({'model':kind,'seed':seed,'split':split,'group':group,'events':count,
            'recall_at_20':values['hits']/count if count else 0.0,'ndcg_at_20':values['ndcg_sum']/count if count else 0.0,
            'hits':values['hits'],'ndcg_sum':values['ndcg_sum'],'catalog_size':data.ni,'exact_full_catalog_metric':True})
    import pandas as pd
    pd.DataFrame(rows).to_csv(folder/(split+'_metrics.csv'),index=False)
    report={'status':'PASS','model':kind,'seed':seed,'split':split,'events':N,'metrics':rows,'seconds':time.perf_counter()-started,
        'event_timestamp_scoring':kind=='tgn','frozen_train_state':True,'full_catalog':True,'sampling':False,
        'rank_certificates':'Misses have >=20 proven better items; possible hits exhaust all candidates; ascending item-index ties.',
        'neural_candidate_scores_computed':neural_candidates,'fingerprint':data.fingerprint,'certificates_sha256':sha256(output),
        'evaluation_shard_signature':run_hash,'shards':str(report_shard_path),
        'compatible_imports':compatible_imports}
    if scorer is not None and hasattr(scorer,'provenance'):
        report['ranking_cache']=scorer.provenance
        report['rank_certificates']='Per-user target screening proves >=20 better catalogue items for every requested target; remaining users use exhaustive full-catalogue Top20. Ascending item-index ties.'
        report['neural_candidate_scores_computed_note']='Counts exclude scores previously computed in the full-catalogue ranking cache.'
    if kind=='tgn':
        report['tgn_scoring_implementation']={'memory':'Frozen completed Train neural memory',
            'temporal_embedding':'Recomputed for the actual event timestamp',
            'query_cache_key':['user_index','timestamp'],'candidate_grid_key':['item_index','timestamp'],
            'cuda_encoder_graph':hasattr(scorer,'encoder_graph'),'node_batch':scorer.node_batch,'pair_batch':scorer.pair_batch}
        report['tgn_scoring_implementation']['fused_cuda_kernels']=hasattr(scorer,'fused')
        report['tgn_scoring_implementation']['source_fingerprint']=getattr(scorer,'source_fingerprint',None)
        report['model_artifact_sha256']=sha256(folder/'last.pt')
    atomic_json(report,folder/(split+'_evaluation_report.json'));return report


def _score_batch(data,kind,popularity,scorer,users,items,times,start,end,split,k):
    B=len(users);known_item=items<data.ni;warm=(users<data.nu)&known_item
    exact=np.full(B,data.ni+1,dtype=np.int32);bound=exact.copy();examined=np.zeros(B,dtype=np.int32)
    route=np.zeros(B,dtype=np.uint8) # 0 cold target, 1 popularity/cold-user, 2 neural
    pop_mask=known_item if kind=='popularity' else (known_item&~warm)
    if pop_mask.any():
        exact[pop_mask]=popularity.target_rank(items[pop_mask]);bound[pop_mask]=exact[pop_mask];route[pop_mask]=1
    neural=warm if kind!='popularity' else np.zeros(B,dtype=bool)
    if neural.any():
        if scorer is None:raise ValueError('Missing neural scorer')
        if hasattr(scorer,'topk_rank'):
            r=scorer.topk_rank(users[neural],items[neural]);lower=np.where(r>0,r,k+1)
            count=np.zeros(len(r),dtype=np.int32) # Full candidate ranks were cached once per user.
        else:
            r,lower,count=rank_certificates(scorer,users[neural],items[neural],times[neural],popularity.order,k)
        exact[neural]=r;bound[neural]=lower;examined[neural]=count;route[neural]=2
    hit=known_item&(exact>=1)&(exact<=k);ndcg=np.zeros(B,dtype=np.float64);ndcg[hit]=1/np.log2(exact[hit]+1)
    table=pa.table({'event_id':np.arange(data.split_info[split]['event_offset']+start,data.split_info[split]['event_offset']+end,dtype=np.int64),
        'exact_rank':pa.array(exact,mask=exact<0),'rank_lower_bound':bound,'candidate_scores_computed':examined,
        'route':route,'hit_at_20':hit,'ndcg_at_20':ndcg})
    return table
