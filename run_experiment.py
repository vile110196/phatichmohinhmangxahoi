"""CLI for full-data experiments; no model is complete from a smoke run."""
import gpu_bootstrap
import argparse
import json
import os
import time
from pathlib import Path


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('command',choices=['prepare','train','fit-popularity','validate','test'])
    parser.add_argument('--model',choices=['popularity','bpr-mf','lightgcn','tgn'],default='bpr-mf')
    parser.add_argument('--seed',type=int,default=20261118)
    parser.add_argument('--epochs',type=int,default=3)
    parser.add_argument('--dim',type=int,default=16)
    parser.add_argument('--device',default='cuda')
    parser.add_argument('--max-groups',type=int)
    parser.add_argument('--tgn-engine',choices=['auto','eager','cuda-graph'],default='auto')
    args=parser.parse_args()
    from experiments.data import Dataset
    data=Dataset(Path(__file__).resolve().parent)
    if args.command=='prepare':print(json.dumps(data.prepare_pair_lookup(),indent=2));return
    if args.command=='fit-popularity':
        from experiments.evaluation import fit_popularity
        fit_popularity(data,args.seed)
        print((data.out/'popularity'/str(args.seed)/'training_status.json').read_text(),flush=True);return
    if args.command in ('validate','test'):
        if args.command=='test':
            gate=data.out/'stage_completion_report.json'
            if not gate.exists() or json.loads(gate.read_text())['status']!='STAGE_COMPLETE':
                raise ValueError('Accept Stage 3 before evaluating the held-out Test')
        from experiments.evaluation import load_scorer,evaluate
        from experiments.training import atomic_json
        from filelock import FileLock
        import psutil
        split='validation' if args.command=='validate' else 'test'
        folder=data.out/args.model/str(args.seed);folder.mkdir(parents=True,exist_ok=True)
        with FileLock(str(folder/(split+'_evaluation.lock')),timeout=0):
            state={'pid':os.getpid(),'process_created':psutil.Process().create_time(),'running':True,
                'model':args.model,'seed':args.seed,'split':split}
            atomic_json(state,folder/(split+'_run_state.json'))
            try:
                scorer=None if args.model=='popularity' else load_scorer(data,args.model,args.seed,args.device,split)
                result=evaluate(data,args.model,args.seed,split,scorer)
                state['success']=True
                print(json.dumps(result,indent=2),flush=True)
            finally:
                state['running']=False;state['ended_at']=time.time();atomic_json(state,folder/(split+'_run_state.json'))
        return
    if args.model=='popularity':parser.error('Use fit-popularity for the count-based model')
    if args.model=='tgn' and args.epochs!=1:parser.error('TGN currently implements one full causal replay; specify --epochs 1')
    from experiments.training import train_static,train_tgn
    config={'seed':args.seed,'epochs':args.epochs,'dim':args.dim,'device':args.device,'layers':1,
        'batch_size':65536,'mf_lr':.01,'light_lr':.003,'tgn_lr':.001,'regularization':1e-4,
        'history_k':5,'checkpoint_groups':10000,'target_behavior':['pv','fav','cart','buy'],
        'tgn_evaluation':'per_event_timestamp_frozen_train_memory','full_train_events':61795767}
    data.prepare_pair_lookup()
    from filelock import FileLock
    from experiments.training import atomic_json
    import psutil
    folder=data.out/args.model/str(args.seed);folder.mkdir(parents=True,exist_ok=True)
    with FileLock(str(folder/'training.lock'),timeout=0):
        state={'pid':os.getpid(),'process_created':psutil.Process().create_time(),'running':True,'model':args.model,'seed':args.seed}
        atomic_json(state,folder/'run_state.json')
        try:
            result=train_tgn(data,config,args.max_groups,args.tgn_engine) if args.model=='tgn' else train_static(data,args.model,config)
            state['success']=True
            print(json.dumps(result,indent=2),flush=True)
        finally:
            state['running']=False;state['ended_at']=time.time();atomic_json(state,folder/'run_state.json')


if __name__=='__main__':main()
