"""Registered, paired time-feature ablation; full Train and full Validation only.

Earlier Test results are already known. These new runs do not claim a fresh Test
holdout. A single matched seed gives a descriptive ablation, not significance.
"""
from pathlib import Path
import json,os,time,copy,hashlib
import numpy as np
from .revision import ROOT,OUT,read,write,sha
from experiments.data import Dataset
SEED=20261121
def data_for(arm):
    assert arm in ['time_on','time_off']
    data=Dataset(ROOT);data.out=OUT/'04/runs'/arm;data.out.mkdir(parents=True,exist_ok=True);return data
def register():
    assert read(OUT/'03/acceptance.json')['status']=='COMPLETE'
    folder=OUT/'04';folder.mkdir(parents=True,exist_ok=True);p=folder/'ablation_plan.json'
    base=read(ROOT/'outputs/stage04_experiments/experiment_plan.json')['candidates']['baseline']['config']['tgn']
    base.update(seed=SEED,dropout=.1,normalization='LayerNorm',architecture='PyGTGN',use_time=True)
    plan={'registered_before_new_validation':True,'seed':SEED,'arms':{a:dict(base,use_time=a=='time_on') for a in ['time_on','time_off']},
          'train_events':61795767,'validation_events':10859436,'catalog':3490684,'selection_uses_test':False,
          'paired_controls':['same seed and initial weights','same full Train groups and behaviors','same chronological order and causal masks','same negatives and candidate eligibility','same architecture, Dropout0.1, LayerNorm, dim16, K5, lr0.001','same full Validation and per-event timestamps'],
          'treatment':'time_off sets attention log-delta and message elapsed-time channels to zero; causal ordering remains; this isolates time features rather than all sequential structure.',
          'evaluation':'Frozen Train memory, each real event timestamp; full catalog exact rank certificates; no Test rerun or Test selection.',
          'inference_only_ablation':False,'limits':'One matched seed; descriptive delta. Historical Test has been viewed, so new results are Validation evidence only, not an unseen Test claim.'}
    if p.exists():assert read(p)==plan
    else:write(p,plan)
    return plan
def config(arm):return register()['arms'][arm]
def state(arm):
    p=data_for(arm).out/'tgn'/str(SEED)/'training_status.json'
    return read(p) if p.exists() else {'training_complete':False,'next_train':0}
def train(arm,max_groups=None):
    from .training import train_tgn
    data=data_for(arm);cfg=config(arm)
    # Production proof is independent of small test fixtures.
    from .models import PyGTGN
    import torch,torch_geometric
    torch.manual_seed(SEED);probe=PyGTGN(2,3,16,5,cfg['use_time'],cfg['dropout'],True)
    h=hashlib.sha256()
    for name,value in probe.state_dict().items():h.update(name.encode());h.update(value.numpy().tobytes())
    initial=h.hexdigest();del probe
    write(data.out/'initialization.json',{'initial_parameter_sha256':initial,'seed':SEED,'pyg_version':torch_geometric.__version__,'configuration':cfg})
    result=train_tgn(data,cfg,max_groups=max_groups)
    return result
def freeze_sources():
    files=list((ROOT/'assignment').glob('*.py'))+[ROOT/'experiments'/n for n in ['tgn.py','tgn_base.py','rolling_history.py','sampling.py','evaluation.py','acceptance.py']]
    p=OUT/'04/source_lock.json';current={x.relative_to(ROOT).as_posix():sha(x) for x in files}
    if p.exists():assert read(p)['sha256']==current,'Sources changed after new experiment registration'
    else:write(p,{'sha256':current})
    return current
