import gpu_bootstrap
import argparse,os,time
import psutil
from filelock import FileLock
from .stage4 import ROOT,OUT,read,write,data_for,config_for,job_state,assert_test_allowed,initialize


def main():
    p=argparse.ArgumentParser();p.add_argument('--candidate',required=True);p.add_argument('--model',required=True)
    p.add_argument('--seed',type=int,required=True);p.add_argument('--action',choices=['train','validation','test'],required=True)
    args=p.parse_args();initialize();data=data_for(args.candidate)
    config=config_for(args.candidate,args.model,args.seed)
    folder=data.out/args.model/str(args.seed);folder.mkdir(parents=True,exist_ok=True)
    state={'pid':os.getpid(),'process_created':psutil.Process().create_time(),'running':True,
        'candidate':args.candidate,'model':args.model,'seed':args.seed,'action':args.action,'started_at':time.time()}
    path=job_state(args.candidate,args.model,args.seed,args.action)
    with FileLock(str(OUT/'gpu_job.lock'),timeout=0),FileLock(str(folder/(args.action+'_job.lock')),timeout=0):
        write(state,path)
        try:
            if args.action=='train':
                from .training import train_static,train_tgn
                if args.candidate=='light-eps12-e30' and args.seed==20261118 and not (folder/'last.pt').exists():
                    from .stage4_validation import reuse_light_prefix
                    reuse_light_prefix(data,args.seed,config)
                if args.model=='tgn':result=train_tgn(data,config)
                else:result=train_static(data,args.model,config)
                if args.model=='tgn':
                    from .stage4_validation import audit_causal_training
                    audit_causal_training(data,args.seed)
            else:
                if args.action=='test':
                    assert_test_allowed(args.candidate,args.model,args.seed)
                    from .stage4_runtime_lock import guard
                    guard()
                from .evaluation import fit_popularity,load_scorer,evaluate
                if not (data.out/'popularity'/str(args.seed)/'popularity_model.npz').exists():fit_popularity(data,args.seed)
                if args.action=='test' and args.model in ('bpr-mf','lightgcn'):
                    from .stage4_validation import archive_ranking_manifest
                    archive_ranking_manifest(data,args.model,args.seed,'validation')
                scorer=None if args.model=='popularity' else load_scorer(data,args.model,args.seed,'cuda',args.action)
                if args.model in ('bpr-mf','lightgcn'):
                    from .stage4_validation import archive_ranking_manifest
                    archive_ranking_manifest(data,args.model,args.seed,args.action,scorer.provenance['cache_manifest_sha256'])
                if args.model=='tgn':
                    from .stage4_counts import enable
                    enable(scorer)
                    # Both encoders use the identical float32 FMA chain. Keep
                    # their shared source identity for already certified shards;
                    # the canonical encoder was faster on this 4 GB GPU.
                    from .stage4_encoder import enable as enable_encoder
                    enable_encoder(scorer)
                    scorer.fused.encode=scorer.stage4_encoder.original
                    scorer.stage4_encoder_cache_active=False
                    from .stage4_softmax import enable as enable_shared_softmax
                    enable_shared_softmax(scorer)
                    from .stage4_validation import score_oracle
                    score_oracle(data,scorer,args.seed)
                result=evaluate(data,args.model,args.seed,args.action,scorer)
                from .acceptance import audit_validation
                audit_validation(data,args.model,args.seed,args.action)
                if args.action=='test':guard()
            state['success']=True
            print(result,flush=True)
        finally:
            state['running']=False;state['ended_at']=time.time();write(state,path)


if __name__=='__main__':main()
