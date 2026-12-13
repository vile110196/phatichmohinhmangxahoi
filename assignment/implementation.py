"""Evidence-based completion gate for implementation; never starts heavy jobs."""
from .revision import ROOT, OUT, read, write, sha

def inspect():
    assert read(OUT/'03/acceptance.json')['status']=='COMPLETE'
    folder=OUT/'04'
    log=(folder/'unit_tests.log').read_text(encoding='utf-8-sig')
    plan=read(folder/'ablation_plan.json')
    statuses={}
    for arm in plan['arms']:
        base=folder/'runs'/arm/'tgn'/str(plan['seed'])
        p=base/'training_status.json'
        statuses[arm]=read(p) if p.exists() else {'next_train':0,'training_complete':False}
    portable=read(OUT/'portable_acceptance.json') if (OUT/'portable_acceptance.json').exists() else {}
    depth=read(folder/'depth_diagnostic/report.json')
    result=read(folder/'ablation_result.json') if (folder/'ablation_result.json').exists() else {}
    models=(ROOT/'assignment/models.py').read_text(encoding='utf8')
    checks={
        'previous_requirements_complete':True,
        'pyg_message_passing_and_regularization':'self.propagate(' in models and 'nn.LayerNorm(' in models and 'nn.Dropout(' in models,
        'unit_tests_pass':'Ran 29 tests' in log and log.rstrip().endswith('OK'),
        'depth_diagnostic_exported':bool(depth) and (folder/'depth_diagnostic/depth_probe.png').exists(),
        'matched_experiment_registered':plan['registered_before_new_validation'] and not plan['selection_uses_test'],
        'portable_real_queries_pass':portable.get('status')=='PASS',
        'both_full_training_complete':all(s.get('training_complete') and s.get('next_train')==61795767 for s in statuses.values()),
        'both_full_validation_accepted':result.get('status')=='COMPLETE',
    }
    pipeline=read(folder/'pipeline_status.json') if (folder/'pipeline_status.json').exists() else {}
    report={'requirement':4,'status':'COMPLETE' if all(checks.values()) else pipeline.get('status','IN_PROGRESS'),
            'checks':checks,'training':statuses,'remaining':[k for k,v in checks.items() if not v],
            'resume':'powershell -ExecutionPolicy Bypass -File assignment/start-runs.ps1',
            'limits':'Do not label partial training as a full-data experiment. Original Stage04 benchmark is unchanged. Portable inference tested in this machine environment, not on a second machine.'}
    write(folder/'implementation_report.json',report)
    if all(checks.values()):write(folder/'acceptance.json',report)
    return report

if __name__=='__main__':
    import json
    print(json.dumps(inspect(),ensure_ascii=False,indent=2))
