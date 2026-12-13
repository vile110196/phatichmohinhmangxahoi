"""Honest summaries of registered, full-data Validation ablation results."""
import csv
from .experiment import ROOT,OUT,SEED,data_for,register
from .revision import read,write,sha
def summarize():
    plan=register();rows=[]
    for arm in ['time_on','time_off']:
        folder=data_for(arm).out/'tgn'/str(SEED)
        proof=read(folder/'validation_acceptance_report.json');assert proof['status']=='PASS' and proof['events_verified']==10859436
        report=read(folder/'validation_evaluation_report.json');assert report['full_catalog'] and report['event_timestamp_scoring']
        oracle=read(folder/'scoring_oracle.json');assert oracle['status']=='PASS'
        row=next(x for x in report['metrics'] if x['group']=='all');row=dict(row,arm=arm,checkpoint_sha256=sha(folder/'last.pt'));rows.append(row)
    with (OUT/'04/ablation_metrics.csv').open('w',encoding='utf8',newline='') as f:
        w=csv.DictWriter(f,fieldnames=rows[0].keys());w.writeheader();w.writerows(rows)
    delta={metric:rows[0][metric]-rows[1][metric] for metric in ['recall_at_20','ndcg_at_20']}
    result={'status':'COMPLETE','full_train_each_arm':61795767,'full_validation_each_arm':10859436,'full_catalog':3490684,'seed':SEED,'metrics':rows,'time_on_minus_off':delta,
        'interpretation':'Positive delta favors time features in this matched setup; negative delta does not. One seed is descriptive; no significance or fresh Test claim. Causal ordering is retained in both arms, so this isolates explicit time channels, not every temporal mechanism.'}
    write(OUT/'04/ablation_result.json',result);return result
