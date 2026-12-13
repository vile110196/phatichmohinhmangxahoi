"""Same full-catalogue IEEE score/ID order, using float top-k plus exact tie repair."""
import ctypes as C
from pathlib import Path
import torch
from .cuda_runtime import CudaModule
_modules={}


def exact_block_keys(scores,item_start,count,k=20,invalid=None):
    if scores.device.type!='cuda' or scores.dtype!=torch.float32:raise ValueError('CUDA float32 scores required')
    if scores.shape[1]<k+1:raise ValueError('Padded block must have at least K+1 columns')
    if count<scores.shape[1]:scores[:,count:]=-torch.inf
    values,indices=torch.topk(scores,k+1,dim=1,sorted=True)
    device=torch.cuda.current_device()
    if device not in _modules:_modules[device]=CudaModule(Path(__file__).with_name('fast_topk.cu').read_text(),1,1)
    keys=torch.empty((len(scores),k),dtype=torch.int64,device=scores.device)
    own_flag=invalid is None
    if own_flag:invalid=torch.zeros(1,dtype=torch.int32,device=scores.device)
    _modules[device].launch('topk_keys',len(scores),[scores,values,indices,keys,invalid,
        C.c_int(len(scores)),C.c_int(scores.shape[1]),C.c_int(count),C.c_int(item_start),C.c_int(k)])
    if own_flag and invalid.item():raise ValueError('Non-finite static top-k score')
    return keys
