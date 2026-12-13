import gpu_bootstrap
import unittest
import numpy as np
import torch
import tempfile,json
from pathlib import Path
from unittest.mock import patch
from experiments.static_ranking import packed_score_keys
from experiments.fast_topk import exact_block_keys
from experiments import stage4
from experiments.data import sha256


class Stage4Test(unittest.TestCase):
    def test_selection_uses_validation_ndcg_then_recall_then_name(self):
        options=[('b',{'ndcg_at_20':.1,'recall_at_20':.9},None),
                 ('a',{'ndcg_at_20':.2,'recall_at_20':.3},None),
                 ('z',{'ndcg_at_20':.2,'recall_at_20':.4},None),
                 ('c',{'ndcg_at_20':.2,'recall_at_20':.4},None)]
        self.assertEqual(stage4.select_winner(options)[0],'c')
        with self.assertRaises(ValueError):stage4.select_winner([])

    def test_cold_group_keeps_denominator_and_sums(self):
        rows=[dict(group='all',events=10,hits=4,ndcg_sum=2.,recall_at_20=.4,ndcg_at_20=.2),
              dict(group='warm',events=6,hits=3,ndcg_sum=1.5,recall_at_20=.5,ndcg_at_20=.25)]
        result=stage4.with_cold_group(rows)[-1]
        self.assertEqual(result['events'],4);self.assertEqual(result['hits'],1)
        self.assertEqual(result['recall_at_20'],.25);self.assertEqual(result['ndcg_at_20'],.125)
        self.assertEqual(len(rows),2)

    def test_test_lock_rejects_unregistered_and_changed_inference_assets(self):
        with tempfile.TemporaryDirectory() as directory:
            root=Path(directory);asset=root/'last.pt';asset.write_bytes(b'checkpoint')
            emb=root/'item_embeddings.npy';emb.write_bytes(b'embeddings')
            for name in ['experiment_plan.json','selection_lock.json']:(root/name).write_text('{}')
            lock={'plan_sha256':sha256(root/'experiment_plan.json'),'selection_sha256':sha256(root/'selection_lock.json'),
                'artifacts':[dict(candidate='chosen',model='lightgcn',seed=1,asset=str(asset),sha256=sha256(asset),
                    inference_assets_sha256={str(emb):sha256(emb)})]}
            (root/'test_lock.json').write_text(json.dumps(lock))
            with patch.object(stage4,'OUT',root),patch.object(stage4,'initialize',return_value={}):
                self.assertEqual(stage4.assert_test_allowed('chosen','lightgcn',1)['seed'],1)
                with self.assertRaises(ValueError):stage4.assert_test_allowed('chosen','lightgcn',2)
                emb.write_bytes(b'changed after looking at Test')
                with self.assertRaises(ValueError):stage4.assert_test_allowed('chosen','lightgcn',1)

    def test_atomic_replace_retries_only_permission_errors(self):
        from experiments.atomic_io import replace
        with patch('experiments.atomic_io.os.replace',side_effect=[PermissionError(),None]) as operation,patch('experiments.atomic_io.time.sleep'):
            replace('a','b');self.assertEqual(operation.call_count,2)
        with patch('experiments.atomic_io.os.replace',side_effect=FileNotFoundError()):
            with self.assertRaises(FileNotFoundError):replace('a','b')

    def test_prefix_count_acceleration_matches_canonical_scores_and_ties(self):
        if not torch.cuda.is_available():self.skipTest('CUDA required')
        from experiments.tgn import TGN
        from experiments.tgn_scoring import FrozenTGNScorer
        from experiments.stage4_counts import enable
        torch.manual_seed(32);rng=np.random.default_rng(31);NU=3;NI=37;NN=NU+NI
        for equal in [False,True]:
            model=TGN(NU,NI,4,2).cuda()
            memory=np.zeros((NN,4),np.float32) if equal else rng.normal(size=(NN,4)).astype(np.float32)
            shape=(NN,2)
            history_times=np.zeros(shape,np.int64);history_times[:,-1]=5
            mask=np.zeros(shape,bool)
            if not equal:mask[::3,-1]=True
            scorer=FrozenTGNScorer(model,memory,np.zeros(shape,np.int64),history_times,
                np.zeros(shape,np.uint8),mask,5,0,100,'cuda',node_batch=256,pair_batch=128)
            with tempfile.TemporaryDirectory() as td:
                scorer.enable_fused(td,'prefix-oracle');enable(scorer)
                nodes=np.arange(NN);qt=np.arange(NN)+6
                before=scorer.fused.encode(nodes,qt)
                from experiments.stage4_encoder import enable as enable_encoder
                enable_encoder(scorer)
                after=scorer.fused.encode(nodes,qt)
                torch.testing.assert_close(after.view(torch.int32),before.view(torch.int32),rtol=0,atol=0)
                scorer.fused.encode=scorer.stage4_encoder.original
                from experiments.stage4_softmax import enable as enable_shared_softmax
                enable_shared_softmax(scorer)
                shared=scorer.fused.encode(nodes,qt)
                torch.testing.assert_close(shared.view(torch.int32),before.view(torch.int32),rtol=0,atol=0)
                users=np.arange(111)%NU;targets=np.arange(111)%NI;times=np.full(111,10);candidates=rng.permutation(NI)
                target=scorer.prepare_queries(users,targets,times);scores=scorer.candidate_scores(users,times,candidates)
                expected=((scores>target[:,None])|((scores==target[:,None])&(candidates[None,:]<targets[:,None])))
                expected&=candidates[None,:]!=targets[:,None]
                actual=scorer.candidate_counts(users,targets,times,candidates,target)
                np.testing.assert_array_equal(actual,expected.sum(1))
                if equal:np.testing.assert_array_equal(actual,targets)

    def test_fast_float_topk_matches_exhaustive_ieee_ties_and_padding(self):
        if not torch.cuda.is_available():self.skipTest('CUDA required')
        rng=np.random.default_rng(49)
        for count in [5,20,21,31,32,53]:
            values=rng.integers(-3,4,(23,64)).astype(np.float32)
            values[0]=0;values[1]=-.5;values[2,::2]=-0.
            scores=torch.as_tensor(values,device='cuda')
            keys=packed_score_keys(scores.clone(),torch.arange(200,264,device='cuda'))
            keys[:,count:]=torch.iinfo(torch.int64).min
            expected=torch.topk(keys,20,dim=1,sorted=True).values
            actual=exact_block_keys(scores,200,count,20)
            actual=torch.topk(actual,20,dim=1,sorted=True).values
            torch.testing.assert_close(actual,expected,rtol=0,atol=0)


if __name__=='__main__':unittest.main()
