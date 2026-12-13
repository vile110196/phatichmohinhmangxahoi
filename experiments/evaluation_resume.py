"""Reuse old fused shards only after a strict canonical-core/coefficient proof."""
import hashlib,json,os,shutil
from pathlib import Path
from .data import sha256

LEGACY_CORE='37c94197a2b17ce2197fac7c24ef3b59e66664af811d35dbf03b8c428a16f344'


def import_compatible_fused_shards(scorer,folder,split,signature,destination):
    if not hasattr(scorer,'fused'):return []
    source=Path(__file__).with_name('fused_tgn_kernels.cu').read_text()
    core=source[:source.index('extern "C" __global__ void count_candidates(')]
    guard=' #pragma unroll\n for(int m=0;m<D;m++)if(!isfinite(u[m])||!isfinite(item[m]))return __int_as_float(0x7fffffff);\n'
    core=core.replace(guard,'').rstrip()+'\n'
    if hashlib.sha256(core.encode()).hexdigest()!=LEGACY_CORE:return []
    current=json.loads((scorer.fused.folder/'manifest.json').read_text())
    manifests={sha256(p):json.loads(p.read_text()) for p in scorer.fused.folder.parent.glob('*/manifest.json')}
    proof=[];root=folder/(split+'_shards')
    for manifest in root.glob('*/manifest.json'):
        if manifest.parent==destination:continue
        previous=json.loads(manifest.read_text());dep=previous.get('scoring_dependencies') or {}
        if dep.get('kernel') not in (LEGACY_CORE,sha256(Path(__file__).with_name('fused_tgn_kernels.cu'))):continue
        fields=['model_sha256','fingerprint','split','seed','k','event_batch','events','torch','device','node_batch','pair_batch']
        if any(previous.get(k)!=signature.get(k) for k in fields):continue
        coefficients=manifests.get(dep.get('cache_manifest'))
        if not coefficients or coefficients['sha256']!=current['sha256']:continue
        dims=['key','dim','k','known_users','known_items','torch']
        if any(coefficients['signature'].get(k)!=current['signature'].get(k) for k in dims):continue
        imported=0
        for shard in manifest.parent.glob('*.parquet'):
            target=destination/shard.name
            if target.exists():continue
            try:os.link(shard,target)
            except OSError:shutil.copyfile(shard,target)
            imported+=1
        if imported:proof.append({'previous_signature':manifest.parent.name,'imported_shards':imported,
            'same_checkpoint_data_shape_device':True,'coefficient_files_byte_identical':True,
            'canonical_cuda_core_sha256':LEGACY_CORE,
            'change':'Finite-input guard, GPU rank counters and wider work batches; finite canonical score operations unchanged.'})
    if proof:(destination/'compatible_imports.json').write_text(json.dumps(proof,indent=2),encoding='utf-8')
    return proof
