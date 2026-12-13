import gpu_bootstrap
import argparse,json,time,os
import psutil
from .experiment import OUT,write,data_for,state,train,SEED,register
def main():
    p=argparse.ArgumentParser();p.add_argument('--arm',required=True,choices=['time_on','time_off']);p.add_argument('--action',choices=['train','validation'],default='train');p.add_argument('--max-groups',type=int);a=p.parse_args()
    folder=data_for(a.arm).out;path=folder/(a.action+'_worker.json')
    info={'pid':os.getpid(),'process_created':psutil.Process().create_time(),'running':True,'arm':a.arm,'action':a.action,'started':time.time()};write(path,info)
    try:
        if a.action=='train':result=train(a.arm,a.max_groups)
        else:
            from .scoring import load
            from experiments.evaluation import evaluate
            from experiments.acceptance import audit_validation
            data=data_for(a.arm);scorer=load(data,SEED);result=evaluate(data,'tgn',SEED,'validation',scorer);audit_validation(data,'tgn',SEED)
        info['success']=True;print(json.dumps(result,indent=2),flush=True)
    except Exception as e:
        if type(e).__name__!='WaitingForPower':raise
        info['waiting_for_power']=True;print(str(e),flush=True)
    finally:info['running']=False;info['ended']=time.time();write(path,info)
if __name__=='__main__':main()
