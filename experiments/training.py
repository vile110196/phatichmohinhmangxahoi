"""Full-Train runs. Integration/smoke flags never satisfy stage acceptance."""
from pathlib import Path
import gc
import importlib.util
import json
import os
import time
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from .data import sha256
from .models import BPRMF, LightGCN, BipartiteOperator, bpr_proxy_loss
from .sampling import VectorNegativeSampler
from .atomic_io import replace


def module(name,path):
    spec=importlib.util.spec_from_file_location(name,path)
    result=importlib.util.module_from_spec(spec);spec.loader.exec_module(result);return result


def atomic_torch_save(value,path):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    temporary=path.with_suffix(path.suffix+".tmp")
    torch.save(value,temporary);replace(temporary,path)


def atomic_json(value,path):
    path=Path(path);temporary=path.with_suffix(path.suffix+".tmp")
    temporary.write_text(json.dumps(value,indent=2),encoding="utf-8");replace(temporary,path)


def append_log(path,record):
    with open(path,"a",encoding="utf-8") as stream:stream.write(json.dumps(record)+"\n")
    print(json.dumps(record),flush=True)


def make_sampler(data):
    return VectorNegativeSampler(data.ni,np.load(data.indices/"train_pair_keys.npy",mmap_mode="r"),
        np.load(data.indices/"train_pair_first_seen.npy",mmap_mode="r"),
        np.load(data.sampling/"temporal_candidate_order.npy",mmap_mode="r"),
        np.load(data.sampling/"temporal_candidate_first_seen_sorted.npy",mmap_mode="r"),
        np.load(data.indices/'pair_bloom.npy',mmap_mode='r') if (data.indices/'pair_bloom.npy').exists() else None)


def tensor(values,device):return torch.as_tensor(np.asarray(values,dtype=np.int64),device=device)


def train_static(data,kind,config):
    seed=int(config["seed"]);torch.manual_seed(seed)
    device=torch.device(config["device"]);torch.set_num_threads(4)
    folder=data.out/kind/str(seed);folder.mkdir(parents=True,exist_ok=True)
    log_path=folder/"training.jsonl";checkpoint=folder/"last.pt"
    rng=np.random.default_rng(seed);sampler=make_sampler(data)
    N=len(data.arrays["train"]["user_index"])
    if kind=="bpr-mf":
        model=BPRMF(data.nu,data.ni,config["dim"]).to(device)
        optimizer=torch.optim.SparseAdam(model.parameters(),lr=config["mf_lr"])
        operator=None
    elif kind=="lightgcn":
        model=LightGCN(data.nu,data.ni,config["dim"],config["layers"]).to(device)
        optimizer=torch.optim.Adam(model.parameters(),lr=config["light_lr"],eps=config.get('adam_eps',1e-8))
        E=data.unique_pairs
        operator=BipartiteOperator(np.load(data.graph/"lightgcn/train_positive_indptr.npy",mmap_mode="r"),
            np.load(data.graph/"lightgcn/train_positive_items.npy",mmap_mode="r"),
            np.load(data.graph/"lightgcn/normalized_edge_weight.npy",mmap_mode="r")[:E],data.nu,data.ni,device)
    else:raise ValueError(kind)
    start_epoch=0;completed=0
    if checkpoint.exists():
        old=torch.load(checkpoint,map_location=device,weights_only=True)
        if old["fingerprint"]!=data.fingerprint or old["config"]!=config:raise ValueError("Training checkpoint config/source mismatch")
        model.load_state_dict(old["model"]);optimizer.load_state_dict(old["optimizer"])
        start_epoch=old["completed_epochs"];completed=old["examples_processed"]
        rng.bit_generator.state=old["numpy_rng_state"];torch.set_rng_state(old["torch_rng_state"].cpu())
        del old;gc.collect()
    for epoch in range(start_epoch,config["epochs"]):
        began=time.perf_counter();order=np.arange(N,dtype=np.int32);rng.shuffle(order)
        seen=np.zeros(N,dtype=bool);loss_sum=0.0
        if kind=="lightgcn":
            optimizer.zero_grad(set_to_none=True)
            propagated=model.propagate(operator)
            proxy=nn.Embedding.from_pretrained(propagated.detach(),freeze=False,sparse=True)
            accumulated=torch.zeros_like(propagated)
        for start in range(0,N,config["batch_size"]):
            rows=order[start:min(start+config["batch_size"],N)]
            assert not seen[rows].any();seen[rows]=True
            u=np.asarray(data.arrays["train"]["user_index"][rows],dtype=np.int64)
            p=np.asarray(data.arrays["train"]["item_index"][rows],dtype=np.int64)
            negative=sampler.static(u,rng)
            users=tensor(u,device);positive=tensor(p,device);neg=tensor(negative,device)
            if kind=="bpr-mf":
                optimizer.zero_grad(set_to_none=True)
                loss=model.loss(users,positive,neg,config["regularization"])
                if not torch.isfinite(loss):raise ValueError("Non-finite MF loss")
                loss.backward();optimizer.step();loss_sum+=float(loss.detach())*len(rows)
            else:
                proxy.weight.grad=None
                loss=bpr_proxy_loss(proxy,users,data.nu+positive,data.nu+neg,N)
                if not torch.isfinite(loss):raise ValueError("Non-finite LightGCN loss")
                loss.backward();sparse=proxy.weight.grad.coalesce()
                accumulated.index_add_(0,sparse.indices()[0],sparse.values())
                loss_sum+=float(loss.detach())*N
                proxy.weight.grad=None
            if start==0 or start//config["batch_size"]%64==0:
                append_log(log_path,{"model":kind,"epoch":epoch+1,"phase":"train_progress",
                    "epoch_examples":start+len(rows),"epoch_total":N,"seconds":time.perf_counter()-began})
        assert seen.all()
        if kind=="lightgcn":
            # Chain rule once per full epoch, rather than repropagating 96M edges per minibatch.
            propagated.backward(accumulated)
            with torch.no_grad():
                model.embedding.grad.add_(model.embedding,alpha=2*config["regularization"]/(data.nu+data.ni))
            if not torch.isfinite(model.embedding.grad).all():raise ValueError("Non-finite LightGCN gradient")
            del proxy,accumulated,propagated;gc.collect();optimizer.step()
        completed+=N
        if device.type=="cuda":torch.cuda.synchronize()
        record={"model":kind,"epoch":epoch+1,"phase":"epoch_complete","loss":loss_sum/N,
            "epoch_examples":N,"examples_processed":completed,"every_train_row_once":True,"seconds":time.perf_counter()-began}
        append_log(log_path,record)
        state={"model":model.state_dict(),"optimizer":optimizer.state_dict(),"config":config,
            "fingerprint":data.fingerprint,"completed_epochs":epoch+1,"examples_processed":completed,
            "training_complete":epoch+1>=config["epochs"],"numpy_rng_state":rng.bit_generator.state,"torch_rng_state":torch.get_rng_state()}
        atomic_torch_save(state,checkpoint)
        atomic_json({k:v for k,v in state.items() if k in ["config","fingerprint","completed_epochs","examples_processed","training_complete"]},folder/"training_status.json")
        del order,seen;gc.collect()
    model.eval()
    with torch.no_grad():
        if kind=="bpr-mf":
            np.save(folder/"user_embeddings.npy",model.user.weight.detach().cpu().numpy())
            np.save(folder/"item_embeddings.npy",model.item.weight.detach().cpu().numpy())
        else:
            z=model.propagate(operator)
            np.save(folder/"user_embeddings.npy",z[:data.nu].cpu().numpy())
            np.save(folder/"item_embeddings.npy",z[data.nu:].cpu().numpy())
    return json.loads((folder/"training_status.json").read_text())


def train_tgn(data,config,max_groups=None,execution_backend='auto'):
    from .tgn import TGN,BatchHistory
    from .rolling_history import RollingTrainHistory
    seed=int(config["seed"]);torch.manual_seed(seed);torch.set_num_threads(4)
    device=torch.device(config["device"]);folder=data.out/"tgn"/str(seed);folder.mkdir(parents=True,exist_ok=True)
    runtime=module("validated_sampling",data.sampling/"sampling_runtime.py")
    history=RollingTrainHistory(data.au+data.ai,config['history_k'],data.arrays['train'])
    sampler=make_sampler(data);rng=np.random.default_rng(seed)
    model=TGN(data.au,data.ai,config["dim"],config["history_k"]).to(device)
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
        backend_history=old.get('execution_backend_history',[{'backend':'eager','first_group':1,'last_completed_group':group}])
        del old;gc.collect()
    history.replay_to(gate.next_train,data.au)
    use_graph=execution_backend=='cuda-graph' or (execution_backend=='auto' and device.type=='cuda')
    engine=None
    if use_graph:
        from .tgn_cuda_graph import CudaGraphTGNEngine,bucket
        capacities=sorted(set([32,128,max(128,bucket(int(np.max(data.ends-data.starts))))]))
        engine=CudaGraphTGNEngine(model,optimizer,data.au+data.ai-1,capacities);optimizer=engine.optimizer
    backend='cuda-graph/fused-adam/three-capacities' if engine else 'eager'
    limit=len(data.starts) if max_groups is None else min(len(data.starts),group+max_groups)
    a=data.arrays["train"];began=time.perf_counter();window_loss=0.0;window_events=0
    for j in range(group,limit):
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
        if (j+1)%config["checkpoint_groups"]==0 or j+1==limit:
            state={"model":{k:v.detach().cpu() for k,v in model.state_dict().items()},"memory":model.compact_memory(),
                "optimizer":optimizer.state_dict(),"config":config,"fingerprint":data.fingerprint,
                "next_train":end,"completed_groups":j+1,"training_complete":j+1==len(data.starts),
                "positive_loss_examples":positive_count,"negative_loss_examples":negative_count,
                "numpy_rng_state":rng.bit_generator.state,"torch_rng_state":torch.get_rng_state(),
                'execution_backend_history':backend_history+[{'backend':backend,'first_group':group+1,'last_completed_group':j+1}]}
            atomic_torch_save(state,path)
            atomic_json({k:state[k] for k in ["config","fingerprint","next_train","completed_groups","training_complete","positive_loss_examples","negative_loss_examples","execution_backend_history"]},folder/"training_status.json")
            del state;gc.collect()
    if gate.next_train==len(a["timestamp"]):
        assert positive_count==len(a["timestamp"])
        assert not model.active_cpu[data.nu:data.au].any() and not model.active_cpu[data.au+data.ni:].any()
        assert model.active_cpu.sum()==data.nu+data.ni
    return json.loads((folder/"training_status.json").read_text())
