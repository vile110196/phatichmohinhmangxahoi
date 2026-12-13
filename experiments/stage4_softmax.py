"""Compute identical attention weights once per node, then broadcast across dimensions."""
import ctypes as C
from pathlib import Path
import numpy as np
import torch
from .cuda_runtime import CudaModule
from .data import sha256


class ExactSharedSoftmax:
    def __init__(self,scorer):
        self.fused=scorer.fused;self.device=scorer.device;self.original=self.fused.encode;self.dim=scorer.model.dim
        path=Path(__file__).with_name('fused_tgn_kernels.cu');source=path.read_text()
        begin=source.index(' float context=0.f;');end=source.index(' output[row*D+lane]',begin)
        source=source[:begin]+''' float context=0.f;
 unsigned valid_active=__ballot_sync(active,valid_count>0);
 if(valid_count) {
   float alpha[K];
   #pragma unroll
   for(int j=0;j<K;j++)alpha[j]=0.f;
   if(lane==0) {
     float maximum=logits[0];
     #pragma unroll
     for(int j=1;j<K;j++)maximum=fmaxf(maximum,logits[j]);
     float denominator=0.f;
     #pragma unroll
     for(int j=0;j<K;j++){alpha[j]=mask[node*K+j]?expf(logits[j]-maximum):0.f;denominator+=alpha[j];}
     float renormalize=0.f;
     #pragma unroll
     for(int j=0;j<K;j++){alpha[j]/=denominator;renormalize+=alpha[j];}
     #pragma unroll
     for(int j=0;j<K;j++)alpha[j]/=renormalize;
   }
   #pragma unroll
   for(int j=0;j<K;j++){
     float weight=__shfl_sync(valid_active,alpha[j],0,D);
     context+=weight*(values[(node*K+j)*D+lane]+projected[j]);
   }
 }
'''+source[end:]
        source=source.replace('void encode_nodes(','void encode_nodes_shared_softmax(')
        self.module=CudaModule(source,self.dim,scorer.model.history_k)
        self.fused.encode=self.encode
        scorer.source_fingerprint=dict(scorer.source_fingerprint,stage4_shared_softmax=sha256(Path(__file__)))

    def encode(self,nodes,timestamps):
        packed=torch.as_tensor(np.stack([nodes,timestamps]).astype(np.int64,copy=False),device=self.device)
        ids,times=packed[0],packed[1];count=len(nodes);f=self.fused;a=f.arrays
        output=torch.empty((count,self.dim),device=self.device)
        self.module.launch('encode_nodes_shared_softmax',count*self.dim,[ids,times,a['a'],a['c'],a['l'],a['values'],
            a['times'],a['mask'],f.table,f.projection_t,output,C.c_int(count),C.c_int(f.au),C.c_int(f.nu),C.c_int(f.ni)])
        return output


def enable(scorer):
    scorer.stage4_shared_softmax=ExactSharedSoftmax(scorer);return scorer
