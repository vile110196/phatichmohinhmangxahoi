"""Independent cross-file checks of exported metrics, source locks and scoring oracles."""
import hashlib,json
import numpy as np
import pandas as pd
from .data import sha256


def verify():
    from .stage4 import ROOT,OUT,SEEDS,MODELS,read,write,run_root,with_cold_group
    from .stage4_runtime_lock import guard
    guard();lock=read(OUT/'test_lock.json');frame=pd.read_csv(OUT/'metrics.csv');summary=pd.read_csv(OUT/'metrics_summary.csv')
    evidence=[];reports=0
    for artifact in lock['artifacts']:
        folder=run_root(artifact['candidate'])/artifact['model']/str(artifact['seed'])
        for split in ['validation','test']:
            path=folder/(split+'_evaluation_report.json');report=read(path);audit=read(folder/(split+'_acceptance_report.json'))
            assert audit['status']=='PASS' and audit['source_evaluation_report_sha256']==sha256(path)
            assert audit['events_verified']==report['events'];reports+=1
            if artifact['model'] in ('bpr-mf','lightgcn'):
                snapshot=folder/'ranking_metadata'/(split+'_topk_cache_manifest.json')
                assert sha256(snapshot)==report['ranking_cache']['cache_manifest_sha256']
                assert read(snapshot)['signature']==report['ranking_cache']['signature']
            for seed in (SEEDS if artifact['model']=='popularity' else [artifact['seed']]):
                part=frame[(frame.model==artifact['model'])&(frame.seed==seed)&(frame.split==split)]
                assert len(part)==7
                for row in with_cold_group(report['metrics']):
                    chosen=part[part.group==row['group']];assert len(chosen)==1;chosen=chosen.iloc[0]
                    for name in ['events','hits','catalog_size']:assert int(chosen[name])==row[name]
                    for name in ['recall_at_20','ndcg_at_20','ndcg_sum']:
                        np.testing.assert_allclose(chosen[name],row[name],rtol=1e-13,atol=1e-13)
                    assert chosen.checkpoint_sha256==artifact['sha256'] and chosen.report_sha256==sha256(path)
            if artifact['model']=='tgn':
                fp=report['tgn_scoring_implementation']['source_fingerprint']
                candidates=[p for p in [folder/'stage4_scoring_oracle.json']+list((folder/'scoring_oracles').glob('*.json')) if p.exists()]
                matching=[p for p in candidates if read(p).get('source_fingerprint')==fp]
                if matching:
                    proof=read(matching[0]);assert proof['status']=='PASS' and proof['checkpoint_sha256']==artifact['sha256']
                    assert proof['target_candidate_bitwise_identical'] and proof['canonical_candidate_counts_bitwise_identical']
                    evidence.append({'seed':artifact['seed'],'split':split,'oracle':str(matching[0]),'sha256':sha256(matching[0])})
                else:
                    assert artifact['seed']==SEEDS[0] and split=='validation'
                    adopted=OUT/'tgn_20261118_validation_oracle.json'
                    parent=adopted if adopted.is_file() else ROOT/'outputs/stage03_models_training/fused_inference_real_oracle_report.json'
                    proof=read(parent)
                    assert proof['status']=='PASS' and proof['fingerprint']==report['fingerprint']
                    if parent==adopted:
                        assert proof['checkpoint_sha256']==artifact['sha256']==report['model_artifact_sha256']
                        assert proof['target_candidate_scores_bitwise_identical'] and proof['rank_counts_match_scores']
                    for key in ['builder','kernel','driver_bridge']:assert proof['source_fingerprint'][key]==fp[key]
                    evidence.append({'seed':artifact['seed'],'split':split,'oracle':str(parent),'sha256':sha256(parent),
                        'inherited_stage3_real_checkpoint_subset_oracle':parent!=adopted})
    assert reports==20 and len(evidence)==6 and len(summary)==56
    for _,row in summary.iterrows():
        part=frame[(frame.split==row['split'])&(frame.model==row.model)&(frame.group==row.group)]
        assert sorted(part.seed.tolist())==SEEDS and part.events.nunique()==1
        assert int(row.events_per_seed)==int(part.events.iloc[0])
        for metric in ['recall_at_20','ndcg_at_20']:
            values=part[metric].to_numpy()
            np.testing.assert_allclose(row[metric+'_mean'],np.mean(values),rtol=1e-12,atol=1e-15)
            np.testing.assert_allclose(row[metric+'_std'],np.std(values,ddof=1),rtol=1e-12,atol=1e-15)
    result={'status':'PASS','evaluations_cross_checked':reports,'exported_rows':len(frame),'summary_rows':len(summary),
        'mean_sample_std_independently_recomputed':True,'csv_json_checkpoint_links_verified':True,
        'split_ranking_manifest_snapshots_verified':True,'tgn_scoring_oracles':evidence}
    write(result,OUT/'export_acceptance_report.json');return result
