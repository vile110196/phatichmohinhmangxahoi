import gpu_bootstrap
import tempfile
from pathlib import Path
import unittest
import numpy as np
import torch
from experiments.models import Popularity,BPRMF,LightGCN,BipartiteOperator,bpr_proxy_loss
from experiments.sampling import VectorNegativeSampler
from experiments.tgn import TGN
from experiments.evaluation import rank_certificates
from experiments.tgn_scoring import FrozenTGNScorer
from experiments.static_ranking import packed_score_keys,screen_all_targets,StaticTopK
from experiments.static_ranking import load_or_build
from experiments.rolling_history import RollingTrainHistory


class FullDataModelsTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(4)
        cls.device=torch.device('cuda' if torch.cuda.is_available() else 'cpu')

    def test_popularity_rank_includes_cold_targets_as_miss(self):
        model=Popularity([2,0,1],[4,1,6])
        np.testing.assert_array_equal(model.target_rank([2,0,1,3]),[1,2,3,4])

    def test_vector_negative_static_and_strict_temporal(self):
        # User 0 will interact with item 2 at t=20; it must remain eligible at t=15.
        keys=np.array([0,1,2,6,11],np.int64);times=np.array([10,10,20,5,5])
        sampler=VectorNegativeSampler(4,keys,times,np.array([2,3,0,1]),np.array([5,5,10,10]))
        rng=np.random.default_rng(3)
        for _ in range(30):
            self.assertEqual(int(sampler.static([0],rng)[0]),3)
            values,valid=sampler.temporal(np.zeros(100,dtype=np.int64),np.ones(100,dtype=np.int64),15,rng)
            self.assertTrue(valid.all());self.assertTrue(set(values).issubset({2,3}));self.assertIn(2,values)
        _,valid=sampler.temporal([0],[2],5,rng);self.assertFalse(valid[0])

    def test_sparse_mf_optimizer_and_checkpoint(self):
        torch.manual_seed(2);model=BPRMF(3,4,4).to(self.device)
        opt=torch.optim.SparseAdam(model.parameters(),lr=.03)
        u=torch.tensor([0,1,2],device=self.device);p=torch.tensor([0,1,2],device=self.device);n=torch.tensor([1,2,3],device=self.device)
        initial=float(model.loss(u,p,n).detach())
        for _ in range(3):
            opt.zero_grad(set_to_none=True);loss=model.loss(u,p,n);loss.backward();opt.step()
        self.assertLess(float(model.loss(u,p,n).detach()),initial)
        with tempfile.TemporaryDirectory() as td:
            path=Path(td)/'state.pt';torch.save({'model':model.state_dict(),'optimizer':opt.state_dict()},path)
            loaded=torch.load(path,map_location=self.device,weights_only=True)
            other=BPRMF(3,4,4).to(self.device);other.load_state_dict(loaded['model'])
            torch.testing.assert_close(model.loss(u,p,n),other.loss(u,p,n),rtol=0,atol=0)

    def test_full_batch_lightgcn_chain_rule_matches_dense_reference(self):
        device=self.device
        ptr=np.array([0,2,3]);items=np.array([0,2,1]);weights=np.array([.5,.8,.7],np.float32)
        operator=BipartiteOperator(ptr,items,weights,2,3,device)
        dense=torch.zeros(5,5,device=device)
        dense[0,2]=dense[2,0]=.5;dense[0,4]=dense[4,0]=.8;dense[1,3]=dense[3,1]=.7
        torch.manual_seed(4);model=LightGCN(2,3,4,2).to(device)
        expected=(model.embedding+dense@model.embedding+dense@dense@model.embedding)/3
        actual=model.propagate(operator);torch.testing.assert_close(actual,expected)
        u=torch.tensor([0,1,0],device=device);p=torch.tensor([2,3,4],device=device);n=torch.tensor([3,4,3],device=device)
        loss=torch.nn.functional.softplus(-((actual[u]*actual[p]).sum(-1)-(actual[u]*actual[n]).sum(-1))).mean()
        loss.backward();reference=model.embedding.grad.detach().clone();model.zero_grad(set_to_none=True)
        z=model.propagate(operator);proxy=torch.nn.Embedding.from_pretrained(z.detach(),freeze=False,sparse=True)
        accumulated=torch.zeros_like(z)
        for a,b in [(0,1),(1,3)]:
            proxy.weight.grad=None;bpr_proxy_loss(proxy,u[a:b],p[a:b],n[a:b],3).backward()
            gradient=proxy.weight.grad.coalesce();accumulated.index_add_(0,gradient.indices()[0],gradient.values())
        z.backward(accumulated);torch.testing.assert_close(model.embedding.grad,reference,rtol=2e-5,atol=1e-7)

    def test_device_tgn_neural_gradient_and_causal_memory(self):
        class EmptyHistory:
            def fetch(self,nodes,t,k):
                shape=(len(nodes),k)
                return {'neighbor':np.zeros(shape,np.int64),'timestamp':np.zeros(shape,np.int64),
                    'event_id':np.zeros(shape,np.int64),'behavior_id':np.zeros(shape,np.uint8),'mask':np.zeros(shape,bool)}
        model=TGN(3,5,4,2).to(self.device);history=EmptyHistory()
        model.commit_group(np.array([0,1]),np.array([0,1]),np.array([0,1]),5)
        score=model.pair_scores([0,1],[1,2],10,history);score.sum().backward()
        self.assertGreater(sum(float(p.grad.norm()) for p in model.gru.parameters() if p.grad is not None),0)
        with self.assertRaises(ValueError):model.pair_scores([0],[1],5,history)
        state=model.compact_memory();other=TGN(3,5,4,2).to(self.device);other.load_state_dict(model.state_dict());other.restore_memory(state)
        torch.testing.assert_close(model.pair_scores([0],[1],10,history),other.pair_scores([0],[1],10,history),rtol=0,atol=0)

    def test_rank_certificate_matches_exhaustive_with_ties_and_time(self):
        class Scorer:
            def paired_score(self,users,items,times):
                return ((np.asarray(users)*3+np.asarray(items)*7+np.asarray(times))%11).astype(np.float32)
        scorer=Scorer();users=np.arange(40)%7;targets=np.arange(40)%101;times=np.arange(40)*3
        order=np.random.default_rng(4).permutation(101)
        exact,lower,examined=rank_certificates(scorer,users,targets,times,order,k=5,max_pairs=300)
        for j in range(len(users)):
            scores=scorer.paired_score(np.repeat(users[j],101),np.arange(101),np.repeat(times[j],101))
            score=scorer.paired_score([users[j]],[targets[j]],[times[j]])[0]
            true_rank=int(np.count_nonzero((scores>score)|((scores==score)&(np.arange(101)<targets[j]))))+1
            self.assertEqual(bool(1<=exact[j]<=5),true_rank<=5)
            if true_rank<=5:self.assertEqual(exact[j],true_rank);self.assertEqual(examined[j],101)
            else:self.assertGreater(lower[j],5)

    def test_cached_tgn_keeps_event_time_and_batch_invariant_scores(self):
        torch.manual_seed(9);model=TGN(3,5,4,2).to(self.device)
        model.commit_group(np.array([0,1]),np.array([0,1]),np.array([0,1]),5)
        neighbors=np.zeros((8,2),np.int64);times=np.zeros((8,2),np.int64)
        behaviors=np.zeros((8,2),np.uint8);mask=np.zeros((8,2),bool)
        for node,other,behavior in [(0,3,0),(3,0,0),(1,4,1),(4,1,1)]:
            neighbors[node,-1]=other;times[node,-1]=5;behaviors[node,-1]=behavior;mask[node,-1]=True
        class History:
            def fetch(self,nodes,t,k):
                return {'neighbor':neighbors[nodes],'timestamp':times[nodes],'behavior_id':behaviors[nodes],
                        'mask':mask[nodes],'event_id':np.zeros((len(nodes),2),np.int64)}
        with torch.no_grad():memory=model.memory(np.arange(8)).cpu().numpy()
        cache=FrozenTGNScorer(model,memory,neighbors,times,behaviors,mask,5,0,100,self.device,node_batch=8,pair_batch=16)
        for query_time in [10,11,60]:
            with torch.no_grad():expected=model.pair_scores([0],[1],query_time,History()).cpu().numpy()
            actual=cache.paired_score([0],[1],[query_time]);np.testing.assert_allclose(actual,expected,rtol=1e-5,atol=1e-6)
        one=cache.paired_score([0],[1],[10])[0]
        many=cache.paired_score([0,1,0],[1,0,1],[10,11,10])
        self.assertEqual(one,many[0]);self.assertEqual(one,many[2])
        users=np.array([0,1,0]);query_times=np.array([10,11,10]);candidates=np.array([0,1,2,3,4])
        cache.prepare_queries(users,[1,0,1],query_times)
        grid=cache.candidate_scores(users,query_times,candidates)
        expected_grid=cache.paired_score(np.repeat(users,5),np.tile(candidates,3),np.repeat(query_times,5)).reshape(3,5)
        np.testing.assert_array_equal(grid,expected_grid)
        exact,lower,examined=rank_certificates(cache,users,np.array([1,0,1]),query_times,candidates,k=2,max_pairs=7)
        for row,target in enumerate([1,0,1]):
            order=np.lexsort((candidates,-expected_grid[row]));true_rank=int(np.flatnonzero(order==target)[0])+1
            self.assertEqual(bool(1<=exact[row]<=2),true_rank<=2)
            if true_rank<=2:self.assertEqual(exact[row],true_rank);self.assertEqual(examined[row],len(candidates))
            else:self.assertGreater(lower[row],2)
        with self.assertRaises(ValueError):cache.candidate_scores([0],[12],candidates)
        with self.assertRaises(ValueError):cache.paired_score([0],[1],[5])

    def test_packed_topk_orders_negative_scores_and_exact_ties(self):
        values=np.array([[0.,-0.,-3.,2.,2.,-.5],[1.,1.,-1.,0.,3.,3.]],np.float32)
        ids=np.arange(6,dtype=np.int64)
        scores=torch.as_tensor(values,device=self.device)
        keys=packed_score_keys(scores,torch.as_tensor(ids,device=self.device))
        actual=torch.topk(keys,6,dim=1,sorted=True).indices.cpu().numpy()
        for row in range(len(values)):
            expected=np.lexsort((ids,-values[row]));np.testing.assert_array_equal(actual[row],expected)

    def test_rolling_history_matches_strict_past_with_duplicates_and_resume(self):
        a={'user_index':np.array([0,0,1,0,1,0,1,0]),'item_index':np.array([0,1,0,1,1,0,0,0]),
            'timestamp':np.array([5,5,5,6,6,8,9,9]),'behavior_id':np.arange(8,dtype=np.uint8)%4}
        h=RollingTrainHistory(5,3,a)
        for start,end in [(0,3),(3,5),(5,6),(6,8)]:
            t=a['timestamp'][start];actual=h.fetch(np.arange(5),t,3)
            for node in range(5):
                ids=np.flatnonzero(((a['user_index']==node)|(a['item_index']+2==node))&(a['timestamp']<t))[-3:]
                mask=actual['mask'][node];np.testing.assert_array_equal(actual['event_id'][node,mask],ids)
                other=np.where(a['user_index'][ids]==node,a['item_index'][ids]+2,a['user_index'][ids])
                np.testing.assert_array_equal(actual['neighbor'][node,mask],other)
                np.testing.assert_array_equal(actual['timestamp'][node,mask],a['timestamp'][ids])
                np.testing.assert_array_equal(actual['behavior_id'][node,mask],a['behavior_id'][ids])
            h.append(start,end,2)
            with self.assertRaises(ValueError):h.fetch(np.arange(5),t,3)
        restored=RollingTrainHistory(5,3,a);restored.replay_to(8,2,chunk=2)
        for name in ['neighbors','timestamps','event_ids','behaviors','count']:
            np.testing.assert_array_equal(getattr(h,name),getattr(restored,name))

    def test_target_screen_never_discards_full_catalogue_hit(self):
        rng=np.random.default_rng(44);B=8;NI=37;D=16;block_size=16;k=3
        q=torch.as_tensor(rng.integers(-2,3,(B,D)).astype(np.float32),device=self.device)
        items=torch.as_tensor(rng.integers(-2,3,(NI,D)).astype(np.float32),device=self.device)
        items[4]=items[3] # Exact ties must still favor the smaller item ID.
        full=[]
        for start in range(0,NI,block_size):
            block=torch.zeros((block_size,D),device=self.device);end=min(start+block_size,NI)
            block[:end-start]=items[start:end];full.append((q@block.T)[:,:end-start].cpu().numpy())
        scores=np.concatenate(full,axis=1)
        for _ in range(12):
            us=np.repeat(np.arange(B),4);targets=rng.integers(0,NI,len(us),dtype=np.int64)
            candidates=rng.permutation(NI)[:block_size].astype(np.int64)
            safe=screen_all_targets(q,items,targets,us,candidates,k,block_size)
            for row in range(B):
                top=np.lexsort((np.arange(NI),-scores[row]))[:k]
                if np.isin(targets[us==row],top).any():self.assertFalse(safe[row])
                if safe[row]:self.assertFalse(np.isin(targets[us==row],top).any())

    def test_split_specific_miss_certificate_rejects_other_targets(self):
        rec=np.array([[1,2],[2,1]],np.int32)
        scorer=StaticTopK(rec,np.array([True,False]),np.array([False,True]),np.array([8]),5)
        np.testing.assert_array_equal(scorer.topk_rank([0,1],[1,3]),[1,-1])
        with self.assertRaises(ValueError):scorer.topk_rank([1],[4])

    def test_static_ranking_pipeline_matches_full_catalogue_and_resumes(self):
        from types import SimpleNamespace
        rng=np.random.default_rng(31);NU=7;NI=37;D=16
        q=rng.integers(-2,3,(NU,D)).astype(np.float32);items=rng.integers(-2,3,(NI,D)).astype(np.float32)
        q[0]=0.;items[3]=items[4]
        scores=q@items.T;order=np.stack([np.lexsort((np.arange(NI),-row)) for row in scores])
        targets=np.stack([order[u,[-1,-2]] if u%2 else order[u,[0,4]] for u in range(NU)])
        us=np.repeat(np.arange(NU),2);ts=targets.reshape(-1)
        with tempfile.TemporaryDirectory() as td:
            out=Path(td);folder=out/'bpr-mf/1';folder.mkdir(parents=True)
            (folder/'last.pt').write_bytes(b'unit-model-checkpoint')
            np.save(folder/'user_embeddings.npy',q);np.save(folder/'item_embeddings.npy',items)
            pop=out/'popularity/1';pop.mkdir(parents=True)
            np.savez_compressed(pop/'popularity_model.npz',order=np.arange(NI),counts=np.ones(NI))
            data=SimpleNamespace(out=out,nu=NU,ni=NI,fingerprint={'unit':'test'},
                arrays={'validation':{'user_index':us,'item_index':ts}})
            for _ in range(2):
                scorer=load_or_build(data,'bpr-mf',1,'validation',str(self.device),20,8,32)
                ranks=scorer.topk_rank(us,ts)
                expected=np.array([np.flatnonzero(order[u]==t)[0]+1 for u,t in zip(us,ts)])
                expected[expected>20]=-1
                np.testing.assert_array_equal(ranks,expected)
                # Close Windows memory-maps before TemporaryDirectory cleanup.
                for arr in [scorer.recommendations,scorer.complete,scorer.certified_miss]:arr._mmap.close()

    def test_cuda_graph_updates_match_eager_causal_training(self):
        if self.device.type!='cuda':self.skipTest('CUDA graph parity requires CUDA')
        from experiments.tgn_cuda_graph import CudaGraphTGNEngine
        rng=np.random.default_rng(8);sizes=[1,2,6,3,8,1,6,2,8,3,1,2]
        N=sum(sizes);a={'user_index':rng.integers(0,3,N),'item_index':rng.integers(0,4,N),
            'timestamp':np.repeat(np.arange(10,10+len(sizes)),sizes),'behavior_id':rng.integers(0,4,N,dtype=np.uint8)}
        torch.manual_seed(29);reference=TGN(3,5,4,2).to(self.device)
        model=TGN(3,5,4,2).to(self.device);model.load_state_dict(reference.state_dict())
        opt=torch.optim.Adam(reference.parameters(),lr=.001)
        engine=CudaGraphTGNEngine(model,torch.optim.Adam(model.parameters(),lr=.001),7,[2,4,8])
        history=RollingTrainHistory(8,2,a);start=0
        for count in sizes:
            end=start+count;t=int(a['timestamp'][start]);u=a['user_index'][start:end];i=a['item_index'][start:end]
            b=a['behavior_id'][start:end];neg=(i+1)%4;valid=np.full(count,start>0)
            opt.zero_grad(set_to_none=True)
            scores=reference.pair_scores(np.r_[u,u[valid]],np.r_[i,neg[valid]],t,history)
            loss=torch.nn.functional.softplus(-scores[:count]).mean()
            if valid.any():loss=loss+torch.nn.functional.softplus(scores[count:]).sum()/count
            loss.backward();torch.nn.utils.clip_grad_norm_(reference.parameters(),5.,error_if_nonfinite=True);opt.step()
            reference.commit_group(u,i,b,t)
            value=engine.step(u,i,b,t,neg,valid,history)
            self.assertAlmostEqual(float(loss.detach()),value,places=5)
            for expected,actual in zip(reference.parameters(),model.parameters()):
                torch.testing.assert_close(actual,expected,rtol=3e-5,atol=3e-6)
            torch.testing.assert_close(model.raw_messages,reference.raw_messages,rtol=3e-5,atol=3e-6)
            torch.testing.assert_close(model.previous_memory,reference.previous_memory,rtol=3e-5,atol=3e-6)
            torch.testing.assert_close(model.active,reference.active,rtol=0,atol=0)
            torch.testing.assert_close(model.last_update,reference.last_update,rtol=0,atol=0)
            self.assertFalse(model.active_cpu[7]);self.assertFalse(bool(model.active[7]))
            history.append(start,end,3);start=end
        with self.assertRaises(ValueError):engine.step(u,i,b,t,neg,valid,history)

    def test_evaluation_shards_resume_without_rescoring_and_keep_cold_misses(self):
        import json
        from types import SimpleNamespace
        from experiments.evaluation import evaluate
        from experiments.acceptance import audit_validation
        class Scorer:
            def __init__(self):self.calls=0
            def paired_score(self,users,items,times):
                self.calls+=1
                return ((np.asarray(users)+1)*np.asarray(items)).astype(np.float32)
        class NoScore:
            def paired_score(self,*args):raise AssertionError('Completed shard must not be rescored')
        with tempfile.TemporaryDirectory() as td:
            out=Path(td);folder=out/'bpr-mf/1';folder.mkdir(parents=True)
            (folder/'last.pt').write_bytes(b'fixed-unit-model')
            fp={'test':'resume'};(folder/'training_status.json').write_text(json.dumps({'training_complete':True,'fingerprint':fp}))
            pop=out/'popularity/1';pop.mkdir(parents=True)
            np.savez_compressed(pop/'popularity_model.npz',order=np.arange(5),counts=np.ones(5))
            N=17;a={'user_index':np.arange(N)%3,'item_index':np.arange(N)%6,
                'timestamp':np.arange(N)+100,'behavior_id':np.arange(N)%4}
            data=SimpleNamespace(out=out,nu=2,ni=5,fingerprint=fp,arrays={'validation':a},
                split_info={'validation':{'event_offset':22}})
            scorer=Scorer();first=evaluate(data,'bpr-mf',1,'validation',scorer,event_batch=4)
            self.assertGreater(scorer.calls,0)
            self.assertEqual(first['metrics'][0]['hits'],int((a['item_index']<5).sum()))
            second=evaluate(data,'bpr-mf',1,'validation',NoScore(),event_batch=4)
            self.assertEqual(first['metrics'],second['metrics'])
            self.assertEqual(audit_validation(data,'bpr-mf',1)['events_verified'],N)

    def test_fused_temporal_inference_matches_torch_and_keeps_canonical_scores(self):
        if self.device.type!='cuda':self.skipTest('CUDA NVRTC required')
        torch.manual_seed(41);model=TGN(3,5,4,2).cuda()
        model.commit_group(np.array([0,1]),np.array([0,1]),np.array([0,3]),5)
        neighbors=np.zeros((8,2),np.int64);times=np.zeros((8,2),np.int64)
        behavior=np.zeros((8,2),np.uint8);mask=np.zeros((8,2),bool)
        for node,other,b in [(0,3,0),(3,0,0),(1,4,3),(4,1,3)]:
            neighbors[node,-1]=other;times[node,-1]=5;behavior[node,-1]=b;mask[node,-1]=True
        with torch.no_grad():memory=model.memory(np.arange(8)).cpu().numpy()
        cache=FrozenTGNScorer(model,memory,neighbors,times,behavior,mask,5,0,100,'cuda',node_batch=8,pair_batch=16)
        u=np.array([0,1,0,2,1,0]);i=np.array([0,1,2,3,4,1]);t=np.array([6,7,10,20,50,60])
        expected=cache.paired_score(u,i,t)
        with tempfile.TemporaryDirectory() as td:
            cache.enable_fused(td,'unit-model')
            actual=cache.paired_score(u,i,t)
            np.testing.assert_allclose(actual,expected,rtol=1e-4,atol=1e-5)
            test_nodes=np.resize(np.arange(8),2048);test_times=np.resize(np.arange(6,101),2048)
            whole=cache.fused.encode(test_nodes,test_times)
            pieces=torch.cat([cache.fused.encode(test_nodes[j:j+8],test_times[j:j+8]) for j in range(0,2048,8)])
            torch.testing.assert_close(whole,pieces,rtol=0,atol=0)
            candidates=np.arange(5);cache.prepare_queries(u,i,t)
            grid=cache.candidate_scores(u,t,candidates)
            paired=cache.paired_score(np.repeat(u,5),np.tile(candidates,len(u)),np.repeat(t,5)).reshape(len(u),5)
            np.testing.assert_array_equal(grid,paired)
            counts=cache.candidate_counts(u,i,t,candidates,actual)
            better=(paired>actual[:,None])|((paired==actual[:,None])&(candidates[None,:]<i[:,None]))
            better&=candidates[None,:]!=i[:,None]
            np.testing.assert_array_equal(counts,better.sum(1))
            exact,lower,examined=rank_certificates(cache,u,i,t,candidates,k=2,max_pairs=11)
            for row,target in enumerate(i):
                true_rank=int(np.flatnonzero(np.lexsort((candidates,-paired[row]))==target)[0])+1
                self.assertEqual(bool(1<=exact[row]<=2),true_rank<=2)
                if true_rank<=2:self.assertEqual(exact[row],true_rank)
                else:self.assertGreater(lower[row],2)

    def test_fused_large_grid_counts_preserve_exact_item_id_ties(self):
        if self.device.type!='cuda':self.skipTest('CUDA NVRTC required')
        NI=5000;NU=3;NN=NU+NI;torch.manual_seed(52)
        model=TGN(NU,NI,4,2).cuda();shape=(NN,2)
        cache=FrozenTGNScorer(model,np.zeros((NN,4),np.float32),np.zeros(shape,np.int64),
            np.zeros(shape,np.int64),np.zeros(shape,np.uint8),np.zeros(shape,bool),5,0,100,'cuda',node_batch=256,pair_batch=128)
        with tempfile.TemporaryDirectory() as td:
            cache.enable_fused(td,'large-exact-tie-oracle')
            users=np.arange(128)%NU;targets=np.resize(np.array([0,1,18,19,20,21,255,4999]),128)
            times=np.full(128,10);order=np.random.default_rng(31).permutation(NI)
            exact,lower,examined=rank_certificates(cache,users,targets,times,order,k=20)
            hit=targets<20
            np.testing.assert_array_equal((exact>0)&(exact<=20),hit)
            np.testing.assert_array_equal(exact[hit],targets[hit]+1)
            self.assertTrue(np.all(lower[~hit]>20));self.assertTrue(np.all(examined[hit]==NI))

    def test_fused_shard_import_requires_identical_model_and_coefficients(self):
        import json
        import pyarrow as pa
        import pyarrow.parquet as pq
        from types import SimpleNamespace
        from experiments.data import sha256
        from experiments.evaluation_resume import import_compatible_fused_shards,LEGACY_CORE
        with tempfile.TemporaryDirectory() as td:
            root=Path(td);coeff=root/'coeff';old=coeff/'old';new=coeff/'new'
            old.mkdir(parents=True);new.mkdir()
            meta={'signature':{'key':'same','dim':4,'k':2,'known_users':3,'known_items':5,'torch':'unit'},
                'sha256':{'a.npy':'identical-array-bytes'}}
            for folder in [old,new]:(folder/'manifest.json').write_text(json.dumps(meta))
            model=root/'model';previous=model/'validation_shards/previous';previous.mkdir(parents=True)
            signature={'model_sha256':'same-model','fingerprint':{'data':'same'},'split':'validation','seed':1,
                'k':20,'event_batch':4,'events':4,'torch':'unit','device':'cuda','node_batch':8,'pair_batch':16}
            before=dict(signature,scoring_dependencies={'kernel':LEGACY_CORE,'cache_manifest':sha256(old/'manifest.json')})
            (previous/'manifest.json').write_text(json.dumps(before))
            pq.write_table(pa.table({'event_id':np.arange(4)}),previous/'000000000000.parquet')
            scorer=SimpleNamespace(fused=SimpleNamespace(folder=new))
            destination=model/'validation_shards/current';destination.mkdir()
            proof=import_compatible_fused_shards(scorer,model,'validation',signature,destination)
            self.assertEqual(proof[0]['imported_shards'],1)
            self.assertEqual(sha256(destination/'000000000000.parquet'),sha256(previous/'000000000000.parquet'))
            wrong=model/'validation_shards/wrong';wrong.mkdir()
            self.assertEqual(import_compatible_fused_shards(scorer,model,'validation',dict(signature,model_sha256='different'),wrong),[])
            meta['sha256']['a.npy']='changed';(new/'manifest.json').write_text(json.dumps(meta))
            self.assertEqual(import_compatible_fused_shards(scorer,model,'validation',signature,wrong),[])


if __name__=='__main__':unittest.main()
