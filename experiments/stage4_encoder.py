"""Cache only time projection coefficients; actual event-time attention stays dynamic."""
import ctypes as C
from pathlib import Path
import numpy as np
import torch
from .cuda_runtime import CudaModule
from .data import sha256

PROJECTION=r'''
extern "C" __global__ void build_time_projection(const float* table,const float* matrix,float* output,int rows) {
 int flat=blockIdx.x*blockDim.x+threadIdx.x;if(flat>=rows*D)return;
 int row=flat/D,lane=flat%D;float z=0.f;
 #pragma unroll
 for(int m=0;m<D;m++)z=fmaf(matrix[m*D+lane],table[row*D+m],z);
 output[flat]=z;
}
'''


class ExactTimeProjection:
    def __init__(self,scorer):
        self.fused=scorer.fused;self.device=scorer.device;self.original=self.fused.encode
        path=Path(__file__).with_name('fused_tgn_kernels.cu');source=path.read_text()
        old='''   float z=0.f;
   #pragma unroll
   for(int m=0;m<D;m++)z=fmaf(projection_t[m*D+lane],__shfl_sync(active,te,m,D),z);
   projected[j]=z;'''
        new='''   projected[j]=valid?projection_t[(query_time[row]-history_time[node*K+j])*D+lane]:0.f;'''
        if source.count(old)!=1:raise ValueError('Canonical encoder source changed; revalidate projection cache')
        source=source.replace(old,new).replace('void encode_nodes(','void encode_nodes_cached_projection(')+PROJECTION
        self.module=CudaModule(source,scorer.model.dim,scorer.model.history_k)
        self.projected=torch.empty_like(self.fused.table)
        rows=len(self.projected);self.dim=scorer.model.dim
        self.module.launch('build_time_projection',rows*self.dim,[self.fused.table,self.fused.projection_t,
                            self.projected,C.c_int(rows)])
        self.fused.encode=self.encode
        scorer.source_fingerprint=dict(scorer.source_fingerprint,stage4_encoder=sha256(Path(__file__)))

    def encode(self,nodes,timestamps):
        packed=torch.as_tensor(np.stack([nodes,timestamps]).astype(np.int64,copy=False),device=self.device)
        ids,times=packed[0],packed[1];count=len(nodes);f=self.fused;a=f.arrays
        output=torch.empty((count,self.dim),device=self.device)
        self.module.launch('encode_nodes_cached_projection',count*self.dim,[ids,times,a['a'],a['c'],a['l'],
            a['values'],a['times'],a['mask'],f.table,self.projected,output,C.c_int(count),C.c_int(f.au),C.c_int(f.nu),C.c_int(f.ni)])
        return output


def enable(scorer):
    scorer.stage4_encoder=ExactTimeProjection(scorer);return scorer
