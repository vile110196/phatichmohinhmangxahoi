"""Sequential, restartable full-data jobs, with a checkpointed battery guard."""
import argparse,subprocess,os,sys,time,json
from pathlib import Path
import psutil
from .experiment import ROOT,OUT,register,state,SEED,data_for,write
def enough_power():
    b=psutil.sensors_battery();return b is None or b.power_plugged or b.percent>25
def run():
    from .experiment import freeze_sources
    register();freeze_sources();exe=ROOT/'.venv-gpu/Scripts/python.exe';progress=OUT/'04/pipeline_status.json'
    for arm in ['time_on','time_off']:
        for action in ['train','validation']:
            folder=data_for(arm).out/'tgn'/str(SEED)
            if action=='train' and state(arm).get('training_complete'):continue
            if action=='validation' and (folder/'validation_acceptance_report.json').exists():continue
            if not enough_power():
                write(progress,{'status':'WAITING_FOR_POWER','arm':arm,'action':action,'checkpoint_preserved':True});return
            freeze_sources()
            write(progress,{'status':'RUNNING','arm':arm,'action':action,'started':time.time()})
            cmd=[str(exe),'-X','utf8','-u','-m','assignment.worker','--arm',arm,'--action',action]
            log=OUT/'04'/f'{arm}-{action}.log'
            with log.open('a',encoding='utf8') as f:
                result=subprocess.run(cmd,cwd=ROOT,stdout=f,stderr=subprocess.STDOUT,creationflags=getattr(subprocess,'CREATE_NO_WINDOW',0))
            if result.returncode:write(progress,{'status':'FAILED','arm':arm,'action':action,'exit_code':result.returncode});raise SystemExit(result.returncode)
            if action=='train' and not state(arm).get('training_complete'):
                write(progress,{'status':'WAITING_FOR_POWER','arm':arm,'action':action,'checkpoint_preserved':True});return
            if action=='validation' and not (folder/'validation_acceptance_report.json').exists():
                write(progress,{'status':'WAITING_FOR_POWER','arm':arm,'action':action,'evaluation_shards_preserved':True});return
    from .results import summarize
    summarize();write(progress,{'status':'COMPLETE','completed':time.time()})
    from .implementation import inspect
    inspect()
if __name__=='__main__':
    from filelock import FileLock
    with FileLock(str(OUT/'04/pipeline.lock'),timeout=0):run()
