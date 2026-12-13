"""Algebraic caches for immutable Train memory; temporal attention stays dynamic.

z(t)=tanh(A + sum_j alpha_j(t)*(D_j+R*te_j(t)))
alpha(t)=softmax(L_j + C*te_j(t)). No time-dependent embedding is frozen.
CUDA reductions use one deterministic canonical function for targets/candidates.
"""
import ctypes as C
import hashlib,json,gc
from pathlib import Path
import numpy as np
import torch
from torch.nn import functional as F
from .data import sha256
from .training import atomic_json
from .cuda_runtime import CudaModule


class FusedTemporalInference:
    def __init__(self,scorer,folder,key,known_users=None,known_items=None):
        m=scorer.model;D=m.dim;K=m.history_k
        if D not in (4,8,16,32):raise ValueError('Fused inference requires a power-of-two dimension <=32')
        self.device=scorer.device;self.D=D;self.K=K;self.au=m.n_users
        self.nu=int(known_users if known_users is not None else m.n_users)
        self.ni=int(known_items if known_items is not None else m.n_items)
        self.table=scorer.time_table
        source=Path(__file__).with_name('fused_tgn_kernels.cu')
        signature={'key':key,'dim':D,'k':K,'known_users':self.nu,'known_items':self.ni,
            'torch':str(torch.__version__),'kernel':sha256(source),'cache_builder':sha256(Path(__file__))}
        digest=hashlib.sha256(json.dumps(signature,sort_keys=True).encode()).hexdigest()
        self.folder=Path(folder)/digest;self.folder.mkdir(parents=True,exist_ok=True)
        meta=self.folder/'manifest.json';valid=False
        if meta.exists():
            old=json.loads(meta.read_text());valid=old['signature']==signature and all(sha256(self.folder/p)==h for p,h in old['sha256'].items())
        if not valid:self._build(scorer,signature,meta)
        self.projection_t=(m.output[0].weight[:,D:]@m.value.weight[:,D:2*D]).T.contiguous().detach()
        # Original neural memory/neighbor buffers can be released after coefficient export.
        # Loading the coefficients in chunks avoids a second full-size host copy.
        for name in ['memory','neighbors','times','behaviors','mask']:
            setattr(scorer,name,torch.empty(0,device=self.device))
        gc.collect();torch.cuda.empty_cache()
        self.arrays={}
        for name in ['a','c','l','values','times','mask']:
            array=np.load(self.folder/(name+'.npy'),mmap_mode='r')
            dtype=torch.from_numpy(np.empty(0,dtype=array.dtype)).dtype
            value=torch.empty(array.shape,dtype=dtype,device=self.device)
            for start in range(0,len(array),65536):
                end=min(start+65536,len(array))
                value[start:end].copy_(torch.from_numpy(np.array(array[start:end],copy=True)))
            self.arrays[name]=value;array._mmap.close()
        self.module=CudaModule(source.read_text(),D,K)
        for name,tensor in [('link_w',m.link[0].weight),('link_b',m.link[0].bias),
            ('link_v',m.link[2].weight),('link_out',m.link[2].bias)]:
            self.module.constant(name,np.ascontiguousarray(tensor.detach().cpu().numpy().reshape(-1)))
        self.source_fingerprint={'builder':sha256(Path(__file__)),'kernel':sha256(source),
            'driver_bridge':sha256(Path(__file__).with_name('cuda_runtime.py')),'cache_manifest':sha256(meta)}

    @torch.no_grad()
    def _build(self,s,signature,meta):
        m=s.model;D=self.D;K=self.K;N=self.nu+self.ni
        specs={'a':((N+1,D),np.float32),'c':((N+1,D),np.float32),
            'l':((N+1,K),np.float32),'values':((N+1,K,D),np.float32),
            'times':((N+1,K),np.int64),'mask':((N+1,K),np.bool_)}
        arrays={name:np.lib.format.open_memmap(self.folder/(name+'.npy'),mode='w+',dtype=dtype,shape=shape)
            for name,(shape,dtype) in specs.items()}
        for start in range(0,N,32768):
            end=min(start+32768,N);local=np.arange(start,end,dtype=np.int64)
            global_ids=np.where(local<self.nu,local,local-self.nu+self.au)
            ids=torch.as_tensor(global_ids,device=self.device);own=s.memory[ids]
            neighbor=s.memory[s.neighbors[ids]];behavior=m.behavior_embedding(s.behaviors[ids])
            zero=torch.zeros_like(neighbor);base=torch.cat([neighbor,zero,behavior],-1)
            q=m.query(own);key_base=m.key(base);value_base=m.value(base)
            out=m.output[0]
            values={'a':F.linear(own,out.weight[:,:D],out.bias),
                'c':(q@m.key.weight[:,D:2*D])/(D**.5),
                'l':(q[:,None,:]*key_base).sum(-1)/(D**.5),
                'values':F.linear(value_base,out.weight[:,D:]),'times':s.times[ids],'mask':s.mask[ids]}
            if any(not torch.isfinite(v).all() for v in values.values() if v.is_floating_point()):
                raise ValueError('Non-finite frozen inference coefficient')
            for name,value in values.items():arrays[name][start:end]=value.cpu().numpy()
        for name,array in arrays.items():array[N]=0
        arrays['a'][N]=m.output[0].bias.detach().cpu().numpy()
        for array in arrays.values():array.flush();array._mmap.close()
        atomic_json({'signature':signature,'rows':N+1,'sha256':{p.name:sha256(p) for p in self.folder.glob('*.npy')},
            'semantics':'Only time-independent linear coefficients cached; time encoding, softmax and embeddings recomputed for every timestamp.'},meta)

    def encode(self,nodes,timestamps):
        packed=torch.as_tensor(np.stack([nodes,timestamps]).astype(np.int64,copy=False),device=self.device)
        ids,times=packed[0],packed[1]
        count=len(nodes);output=torch.empty((count,self.D),device=self.device);a=self.arrays
        self.module.launch('encode_nodes',count*self.D,[ids,times,a['a'],a['c'],a['l'],a['values'],
            a['times'],a['mask'],self.table,self.projection_t,output,C.c_int(count),C.c_int(self.au),C.c_int(self.nu),C.c_int(self.ni)])
        return output

    def paired(self,embeddings,inverse,count):
        inv=torch.as_tensor(inverse,dtype=torch.int64,device=self.device);out=torch.empty(count,device=self.device)
        self.module.launch('link_pairs',count,[embeddings,inv,out,C.c_int(count)]);return out.cpu().numpy()

    def grid(self,users,items,position,time_row,width):
        packed=torch.as_tensor(np.stack([position,time_row]).astype(np.int64,copy=False),device=self.device);ur,tr=packed[0],packed[1]
        count=len(position)*width;out=torch.empty(count,device=self.device)
        self.module.launch('link_candidates',count,[users,items,ur,tr,out,C.c_int(width),C.c_int(count)])
        return out.cpu().numpy().reshape(len(position),width)

    def rank_counts(self,users,items,position,time_row,candidates,targets,target_scores):
        rows=len(position);width=len(candidates)
        bits=np.asarray(target_scores,dtype=np.float32).view(np.int32).astype(np.int64)
        values=np.r_[position,time_row,targets,bits,candidates].astype(np.int64,copy=False)
        meta=torch.as_tensor(values,device=self.device);counts=torch.zeros(rows+1,dtype=torch.int32,device=self.device)
        self.module.launch('count_candidates',rows*width,[users,items,meta,counts,C.c_int(width),C.c_int(rows)])
        out=counts.cpu().numpy()
        if out[-1]:raise ValueError('Non-finite fused candidate score')
        return out[:-1]
