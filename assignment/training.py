"""Full-Train PyG variant; two registered time ablation arms, no accepted model edits."""
from pathlib import Path
import gc,json,time
import numpy as np
import torch
import psutil
from torch.nn import functional as F
from experiments.training import module,make_sampler,atomic_torch_save,atomic_json,append_log

def train_tgn(data,config,max_groups=None,execution_backend='auto'):
    from .models import PyGTGN as TGN
    from experiments.tgn import BatchHistory
    from experiments.rolling_history import RollingTrainHistory
    seed=int(config["seed"]);torch.manual_seed(seed);torch.set_num_threads(4)
    device=torch.device(config["device"]);folder=data.out/"tgn"/str(seed);folder.mkdir(parents=True,exist_ok=True)
    runtime=module("validated_sampling",data.sampling/"sampling_runtime.py")
    history=RollingTrainHistory(data.au+data.ai,config['history_k'],data.arrays['train'])
    sampler=make_sampler(data);rng=np.random.default_rng(seed)
    model=TGN(data.au,data.ai,config["dim"],config["history_k"],use_time=config["use_time"],dropout=config["dropout"],normalization=True).to(device)
    optimizer=torch.optim.Adam(model.parameters(),lr=config["tgn_lr"])
    gate=runtime.CausalBatchGate({s:a["timestamp"] for s,a in data.arrays.items()},
        {s:i["event_offset"] for s,i in data.split_info.items()})
    path=folder/"last.pt";log_path=folder/"training.jsonl";group=0;positive_count=0;negative_count=0;backend_history=[]
    if path.exists():
        old=torch.load(path,map_location="cpu",weights_only=True)
        if old["fingerprint"]!=data.fingerprint or old["config"]!=config:raise ValueError("TGN checkpoint mismatch")
        model.load_state_dict(old["model"]);model.restore_memory(old["memory"]);optimizer.load_state_dict(old["optimizer"])
        gate.next_train=old["next_train"];gate.version=old["completed_groups"]
        group=old["completed_groups"];positive_count=old["positive_loss_examples"];negative_count=old["negative_loss_examples"]
        rng.bit_generator.state=old["numpy_rng_state"];torch.set_rng_state(old["torch_rng_state"])
        if 'cuda_rng_state' in old:torch.cuda.set_rng_state(old['cuda_rng_state'])
        backend_history=old.get('execution_backend_history',[{'backend':'eager','first_group':1,'last_completed_group':group}])
        del old;gc.collect()
    history.replay_to(gate.next_train,data.au)
    use_graph=execution_backend=='cuda-graph' or (execution_backend=='auto' and device.type=='cuda')
    engine=None
    if use_graph:
        from .graph_engine import CudaGraphTGNEngine,bucket
        capacities=sorted(set([32,128,max(128,bucket(int(np.max(data.ends-data.starts))))]))
        engine=CudaGraphTGNEngine(model,optimizer,data.au+data.ai-1,capacities);optimizer=engine.optimizer
    backend='cuda-graph/fused-adam/three-capacities' if engine else 'eager'
    limit=len(data.starts) if max_groups is None else min(len(data.starts),group+max_groups)
    a=data.arrays["train"];began=time.perf_counter();window_loss=0.0;window_events=0
    for j in range(group,limit):
        stop_power=False
        if (j+1)%10000==0:
            power=psutil.sensors_battery()
            stop_power=power is not None and not power.power_plugged and power.percent<=25
        start,end=int(data.starts[j]),int(data.ends[j]);t=int(a["timestamp"][start])
        gate.begin(np.arange(start,end,dtype=np.int64),"train")
        users=np.asarray(a["user_index"][start:end],dtype=np.int64);items=np.asarray(a["item_index"][start:end],dtype=np.int64)
        negatives,valid=sampler.temporal(users,items,t,rng)
        B=len(users)
        if engine:
            loss_value=engine.step(users,items,a['behavior_id'][start:end],t,negatives,valid,history)
        else:
            all_users=np.concatenate([users,users[valid]]);all_items=np.concatenate([items,negatives[valid]])
            optimizer.zero_grad(set_to_none=True)
            logits=model.pair_scores(all_users,all_items,t,history)
            # Keep every positive; NoCandidates skips only its negative term.
            loss=F.softplus(-logits[:B]).mean()
            if valid.any():loss=loss+F.softplus(logits[B:]).sum()/B
            if not torch.isfinite(loss):raise ValueError("Non-finite TGN loss")
            loss.backward();torch.nn.utils.clip_grad_norm_(model.parameters(),5.0,error_if_nonfinite=True);optimizer.step()
            model.commit_group(users,items,a["behavior_id"][start:end],t);loss_value=float(loss.detach())
        gate.finish(update=True)
        history.append(start,end,data.au)
        positive_count+=B;negative_count+=int(valid.sum());window_loss+=loss_value*B;window_events+=B
        if j==group or (j+1)%1000==0 or j+1==limit:
            if device.type=="cuda":torch.cuda.synchronize()
            append_log(log_path,{"model":"tgn","phase":"train_progress","completed_groups":j+1,
                "total_groups":len(data.starts),"train_events":end,"total_train_events":len(a["timestamp"]),
                "positive_loss_examples":positive_count,"negative_loss_examples":negative_count,
                "window_loss":window_loss/window_events,"seconds":time.perf_counter()-began,
                'execution_backend':backend,'captured_shapes':len(engine.graphs) if engine else 0})
            window_loss=0.0;window_events=0
        if (j+1)%config["checkpoint_groups"]==0 or j+1==limit or stop_power:
            state={"model":{k:v.detach().cpu() for k,v in model.state_dict().items()},"memory":model.compact_memory(),
                "optimizer":optimizer.state_dict(),"config":config,"fingerprint":data.fingerprint,
                "next_train":end,"completed_groups":j+1,"training_complete":j+1==len(data.starts),
                "positive_loss_examples":positive_count,"negative_loss_examples":negative_count,
                "numpy_rng_state":rng.bit_generator.state,"torch_rng_state":torch.get_rng_state(),"cuda_rng_state":torch.cuda.get_rng_state(),
                'execution_backend_history':backend_history+[{'backend':backend,'first_group':group+1,'last_completed_group':j+1}]}
            atomic_torch_save(state,path)
            atomic_json({k:state[k] for k in ["config","fingerprint","next_train","completed_groups","training_complete","positive_loss_examples","negative_loss_examples","execution_backend_history"]},folder/"training_status.json")
            del state;gc.collect()
            if stop_power:
                atomic_json({"status":"WAITING_FOR_POWER","saved_train_events":end,"battery_percent":power.percent},folder/"power_guard.json")
                return json.loads((folder/"training_status.json").read_text())
    if gate.next_train==len(a["timestamp"]):
        assert positive_count==len(a["timestamp"])
        assert not model.active_cpu[data.nu:data.au].any() and not model.active_cpu[data.au+data.ni:].any()
        assert model.active_cpu.sum()==data.nu+data.ni
    return json.loads((folder/"training_status.json").read_text())
