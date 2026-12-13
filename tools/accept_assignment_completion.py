"""Independent final audit of paired controls and full-data run receipts."""
from pathlib import Path
import sys
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from assignment.revision import OUT,read,write,sha

def accept(archived_sources=None):
    p=OUT/'04';plan=read(p/'ablation_plan.json');lock=read(p/'source_lock.json')
    matched_archive = []
    for name, expected in lock['sha256'].items():
        current = ROOT / name
        if current.is_file() and sha(current) == expected:
            continue
        archived = Path(archived_sources) / name if archived_sources is not None else None
        assert archived is not None and archived.is_file() and sha(archived) == expected, name
        matched_archive.append(name)
    rows=[]
    for arm in ['time_on','time_off']:
        folder=p/'runs'/arm/'tgn'/str(plan['seed'])
        initial=read(folder.parent.parent/'initialization.json')
        status=read(folder/'training_status.json')
        accepted=read(folder/'validation_acceptance_report.json')
        evaluated=read(folder/'validation_evaluation_report.json')
        oracle=read(folder/'scoring_oracle.json')
        assert status['training_complete'] and status['next_train']==61795767 and status['completed_groups']==518400
        assert status['positive_loss_examples']==61795767 and status['negative_loss_examples']==61795608
        assert accepted['status']=='PASS' and accepted['events_verified']==10859436
        assert evaluated['full_catalog'] and evaluated['event_timestamp_scoring'] and oracle['status']=='PASS'
        assert status['config']['use_time']==(arm=='time_on')
        assert status['config']['dropout']==.1 and status['config']['normalization']=='LayerNorm'
        checkpoint_hash=sha(folder/'last.pt')
        assert evaluated['model_artifact_sha256']==checkpoint_hash and oracle['checkpoint_sha256']==checkpoint_hash
        rows.append({'arm':arm,'initial_parameter_sha256':initial['initial_parameter_sha256'],'checkpoint_sha256':checkpoint_hash,'training':status,'acceptance_sha256':sha(folder/'validation_acceptance_report.json'),'oracle_sha256':sha(folder/'scoring_oracle.json')})
    assert rows[0]['initial_parameter_sha256']==rows[1]['initial_parameter_sha256']
    assert rows[0]['training']['fingerprint']==rows[1]['training']['fingerprint']
    a=dict(rows[0]['training']['config']);b=dict(rows[1]['training']['config']);a.pop('use_time');b.pop('use_time');assert a==b
    result=read(p/'ablation_result.json');assert result['status']=='COMPLETE'
    for run,metric in zip(rows,result['metrics']):assert run['arm']==metric['arm'] and run['checkpoint_sha256']==metric['checkpoint_sha256']
    for metric in ['recall_at_20','ndcg_at_20']:
        assert result['time_on_minus_off'][metric]==result['metrics'][0][metric]-result['metrics'][1][metric]
    report={'status':'PASS','same_initial_weights':True,'same_non_treatment_configuration':True,'same_data_and_sampler_fingerprint':True,'all_source_hashes_unchanged':not matched_archive,'archived_source_matches':matched_archive,'full_train_and_validation_each_arm':True,'runs':rows}
    write(p/'paired_control_acceptance.json',report);print('PASS paired-control independent acceptance');return report

if __name__=='__main__':accept()
