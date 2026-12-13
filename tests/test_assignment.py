import gpu_bootstrap
import unittest
import numpy as np
import torch
from assignment.models import PyGTGN,WeightedNeighborMessages
from experiments.rolling_history import RollingTrainHistory

class AssignmentModelsTest(unittest.TestCase):
    def setUp(self):torch.set_num_threads(4);self.device='cuda' if torch.cuda.is_available() else 'cpu'
    def test_real_pyg_message_passing_matches_independent_sum_and_gradient(self):
        layer=WeightedNeighborMessages().to(self.device);torch.manual_seed(9)
        x=torch.randn(7,5,4,device=self.device,requires_grad=True);weights=torch.randn(7,4,device=self.device)
        out=layer(x);expected=torch.stack([sum(x[row,col] for col in range(5)) for row in range(7)])
        torch.testing.assert_close(out,expected,atol=1e-6,rtol=1e-6)
        grad=torch.autograd.grad((out*weights).sum(),x)[0]
        torch.testing.assert_close(grad,weights[:,None,:].expand_as(x),atol=0,rtol=0)
        self.assertGreater(layer.calls,0)
    def test_matched_time_off_removes_both_elapsed_and_query_delta(self):
        models=[]
        a={'user_index':np.array([0,0,1]),'item_index':np.array([0,1,0]),'timestamp':np.array([5,8,8]),'behavior_id':np.array([0,1,0],np.uint8)}
        for time_on in [True,False]:
            torch.manual_seed(7);m=PyGTGN(3,4,4,2,time_on,0,True).to(self.device).eval();history=RollingTrainHistory(7,2,a)
            m.commit_group([0],[0],[0],5);history.append(0,1,3)
            m.commit_group([0,1],[1,0],[1,0],8);history.append(1,3,3)
            with torch.no_grad():
                one=m.pair_scores([0],[0],10,history);two=m.pair_scores([0],[0],60,history)
            if time_on:self.assertGreater(float((one-two).abs().max()),1e-7)
            else:
                torch.testing.assert_close(one,two,rtol=0,atol=0)
                self.assertEqual(float(m.raw_messages[:,-1].abs().sum()),0)
            models.append(m)
        with self.assertRaises(ValueError):models[0].pair_scores([0],[0],8,history)
    def test_layernorm_and_dropout_are_active_and_eval_is_deterministic(self):
        torch.manual_seed(3);m=PyGTGN(3,4,4,2,True,.5,True).to(self.device)
        own=torch.randn(8,4,device=self.device);neighbor=torch.randn(8,2,4,device=self.device)
        dt=torch.ones(8,2,1,device=self.device);behavior=torch.zeros(8,2,dtype=torch.int64,device=self.device);mask=torch.ones(8,2,dtype=torch.bool,device=self.device)
        one=m.encode_components(own,neighbor,dt,behavior,mask);two=m.encode_components(own,neighbor,dt,behavior,mask)
        self.assertFalse(torch.equal(one,two));torch.testing.assert_close(one.mean(-1),torch.zeros(8,device=self.device),atol=1e-5,rtol=0)
        m.eval();one=m.encode_components(own,neighbor,dt,behavior,mask);two=m.encode_components(own,neighbor,dt,behavior,mask);torch.testing.assert_close(one,two,rtol=0,atol=0)
    def test_captured_pyg_update_matches_eager_without_dropout(self):
        if self.device!='cuda':self.skipTest('CUDA graph oracle requires CUDA')
        from assignment.graph_engine import CudaGraphTGNEngine
        a={'user_index':np.array([0,1,0,1,0]),'item_index':np.array([0,1,1,0,0]),'timestamp':np.array([5,5,8,8,11]),'behavior_id':np.array([0,1,2,3,0],np.uint8)}
        torch.manual_seed(91);reference=PyGTGN(3,6,4,2,True,0,True).cuda();captured=PyGTGN(3,6,4,2,True,0,True).cuda();captured.load_state_dict(reference.state_dict())
        opt=torch.optim.Adam(reference.parameters(),lr=.001,fused=True,capturable=True);other=torch.optim.Adam(captured.parameters(),lr=.001)
        engine=CudaGraphTGNEngine(captured,other,8,[8]);histories=[RollingTrainHistory(9,2,a),RollingTrainHistory(9,2,a)]
        for start,end in [(0,2),(2,4),(4,5)]:
            u=a['user_index'][start:end];i=a['item_index'][start:end];b=a['behavior_id'][start:end];t=int(a['timestamp'][start]);negative=np.full(len(u),4);valid=np.ones(len(u),bool)
            from torch.nn import functional as F
            opt.zero_grad(set_to_none=False);scores=reference.pair_scores(np.r_[u,u],np.r_[i,negative],t,histories[0]);B=len(u)
            loss=F.softplus(-scores[:B]).mean()+F.softplus(scores[B:]).mean();loss.backward();torch.nn.utils.clip_grad_norm_(reference.parameters(),5,foreach=False);opt.step();reference.commit_group(u,i,b,t)
            actual=engine.step(u,i,b,t,negative,valid,histories[1]);self.assertAlmostEqual(float(loss.detach()),actual,places=5)
            for h in histories:h.append(start,end,3)
            for one,two in zip(reference.parameters(),captured.parameters()):torch.testing.assert_close(one,two,rtol=2e-4,atol=2e-6)
            torch.testing.assert_close(reference.memory(np.arange(7)),captured.memory(np.arange(7)),rtol=2e-4,atol=2e-6)
    def test_dropout_cuda_graph_resume_restores_training_trajectory(self):
        if self.device!='cuda':self.skipTest('CUDA required')
        import copy
        from assignment.graph_engine import CudaGraphTGNEngine
        a={'user_index':np.array([0,1,0,1,0]),'item_index':np.array([0,1,1,0,0]),'timestamp':np.array([5,5,8,8,11]),'behavior_id':np.array([0,1,2,3,0],np.uint8)}
        torch.manual_seed(118);m=PyGTGN(3,6,4,2,True,.2,True).cuda();engine=CudaGraphTGNEngine(m,torch.optim.Adam(m.parameters(),lr=.001),8,[8]);h=RollingTrainHistory(9,2,a)
        for lo,hi in [(0,2),(2,4)]:
            engine.step(a['user_index'][lo:hi],a['item_index'][lo:hi],a['behavior_id'][lo:hi],int(a['timestamp'][lo]),np.full(hi-lo,4),np.ones(hi-lo,bool),h);h.append(lo,hi,3)
        state=copy.deepcopy(m.state_dict());memory=m.compact_memory();opt=copy.deepcopy(engine.optimizer.state_dict());rng=torch.cuda.get_rng_state()
        expected=engine.step([0],[0],[0],11,np.array([4]),np.array([True]),h)
        other=PyGTGN(3,6,4,2,True,.2,True).cuda();other.load_state_dict(state);other.restore_memory(memory);optimizer=torch.optim.Adam(other.parameters(),lr=.001);optimizer.load_state_dict(opt)
        torch.cuda.set_rng_state(rng);resumed=CudaGraphTGNEngine(other,optimizer,8,[8]);hh=RollingTrainHistory(9,2,a);hh.replay_to(4,3)
        actual=resumed.step([0],[0],[0],11,np.array([4]),np.array([True]),hh)
        self.assertAlmostEqual(expected,actual,places=6)
        for one,two in zip(m.parameters(),other.parameters()):torch.testing.assert_close(one,two,rtol=1e-5,atol=1e-6)
    def test_normalized_fused_inference_matches_pyg_and_exact_full_catalog_ranks(self):
        if self.device!='cuda':self.skipTest('CUDA required')
        import tempfile
        from assignment.scoring import PyGFrozenScorer,enable_fusion
        from experiments.evaluation import rank_certificates
        rng=np.random.default_rng(229)
        for time_on in [True,False]:
            torch.manual_seed(231);m=PyGTGN(3,37,4,2,time_on,.1,True).cuda().eval();memory=rng.normal(size=(40,4)).astype(np.float32)
            neighbors=rng.integers(0,40,(40,2));times=np.full((40,2),5,np.int64);behavior=np.zeros((40,2),np.uint8);mask=np.ones((40,2),bool)
            scorer=PyGFrozenScorer(m,memory,neighbors,times,behavior,mask,5,0,100,'cuda',node_batch=64,pair_batch=128)
            if not time_on:scorer.time_table.copy_(scorer.time_table[:1].clone().expand_as(scorer.time_table))
            nodes=np.arange(40);qt=np.full(40,11)
            with torch.no_grad():reference=scorer._encode_tensors(torch.as_tensor(nodes,device='cuda'),torch.as_tensor(qt,device='cuda'))
            with tempfile.TemporaryDirectory() as td:
                enable_fusion(scorer,td,'unit-normalized',3,37);actual=scorer._encode_block(nodes,qt)
                torch.testing.assert_close(actual,reference,rtol=3e-4,atol=3e-4)
                users=np.arange(12)%3;ts=np.full(12,12);target=np.arange(12)%37;candidates=np.arange(37)
                scorer.prepare_queries(users,target,ts);grid=scorer.candidate_scores(users,ts,candidates)
                pairs=scorer.paired_score(np.repeat(users,37),np.tile(candidates,12),np.repeat(ts,37)).reshape(12,37)
                np.testing.assert_array_equal(grid,pairs)
                ranks,lower,examined=rank_certificates(scorer,users,target,ts,candidates,k=20,max_pairs=100)
                for j in range(12):
                    order=np.lexsort((candidates,-grid[j]));rank=int(np.flatnonzero(order==target[j])[0])+1
                    self.assertEqual(1<=ranks[j]<=20,rank<=20)
                    if rank<=20:self.assertEqual(ranks[j],rank);self.assertEqual(examined[j],37)
                if not time_on:np.testing.assert_array_equal(scorer.paired_score(users,target,ts),scorer.paired_score(users,target,ts+20))

if __name__=='__main__':unittest.main()
