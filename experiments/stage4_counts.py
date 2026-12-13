"""Reuse the exact canonical user FMA prefix, preserving every candidate score bit."""
import ctypes as C
from pathlib import Path
import numpy as np
import torch
from .cuda_runtime import CudaModule
from .data import sha256


class ExactCountAccelerator:
    def __init__(self,scorer):
        self.device=scorer.device;self.dim=scorer.model.dim
        source=Path(__file__).with_suffix('.cu');self.module=CudaModule(source.read_text(),self.dim,scorer.model.history_k)
        m=scorer.model
        for name,tensor in [('link_w',m.link[0].weight),('link_b',m.link[0].bias),
                            ('link_v',m.link[2].weight),('link_out',m.link[2].bias)]:
            self.module.constant(name,np.ascontiguousarray(tensor.detach().cpu().numpy().reshape(-1)))
        self.original=scorer.fused.rank_counts
        scorer.fused.rank_counts=self.rank_counts
        scorer.source_fingerprint=dict(scorer.source_fingerprint,stage4_counts=sha256(source),
                                      stage4_counts_bridge=sha256(Path(__file__)))
    def rank_counts(self,users,items,position,time_row,candidates,targets,target_scores):
        prefix=torch.empty_like(users)
        self.module.launch('user_prefix',len(users)*self.dim,[users,prefix,C.c_int(len(users))])
        rows=len(position);width=len(candidates)
        bits=np.asarray(target_scores,dtype=np.float32).view(np.int32).astype(np.int64)
        meta=torch.as_tensor(np.r_[position,time_row,targets,bits,candidates].astype(np.int64),device=self.device)
        counts=torch.zeros(rows+1,dtype=torch.int32,device=self.device)
        self.module.launch('count_candidates_prefix',rows*width,[users,prefix,items,meta,counts,C.c_int(width),C.c_int(rows)])
        out=counts.cpu().numpy()
        if out[-1]:raise ValueError('Non-finite accelerated candidate score')
        return out[:-1]


def enable(scorer):
    scorer.stage4_count_accelerator=ExactCountAccelerator(scorer)
    return scorer
