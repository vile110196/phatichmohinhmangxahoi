"""Freeze the scorer source and checkpoint lock before the first Test job."""
from pathlib import Path
from .data import sha256


def guard():
    from .stage4 import ROOT,OUT,read,write,now
    names=['evaluation.py','static_ranking.py','fast_topk.py','fast_topk.cu','tgn_scoring.py',
        'fused_tgn.py','fused_tgn_kernels.cu','cuda_runtime.py','stage4_counts.py','stage4_counts.cu',
        'stage4_encoder.py','stage4_softmax.py','stage4_worker.py','models.py','tgn.py','tgn_base.py']
    sources={name:sha256(ROOT/'experiments'/name) for name in names}
    expected={'test_lock_sha256':sha256(OUT/'test_lock.json'),'scoring_source_sha256':sources}
    path=OUT/'test_execution_lock.json'
    if path.exists():
        old=read(path)
        if any(old[k]!=v for k,v in expected.items()):raise ValueError('Scoring source or Test checkpoint lock changed during Test')
        return old
    # Every caller holds the global Stage 4 GPU lock; no competing first writer.
    result=dict(expected,locked_at_utc=now(),test_used_for_selection=False)
    write(result,path);return result
