"""Export only inference assets; no Train replay, optimizer, CSV or evaluation labels."""
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import gpu_bootstrap
import csv,shutil,zipfile
import numpy as np
import pyarrow.parquet as pq
import torch
from assignment.revision import ROOT,OUT,read,write,sha

def export():
    kit=ROOT/'outputs/portable_demo';assets=kit/'assets';assets.mkdir(parents=True,exist_ok=True)
    locks=read(ROOT/'outputs/stage04_experiments/test_lock.json')['artifacts'];provenance=[]
    for model in ['bpr-mf','lightgcn','tgn']:
        asset=next(a for a in locks if a['model']==model and a['seed']==20261118);folder=Path(asset['asset']).parent
        for source,h in asset['inference_assets_sha256'].items():assert sha(source)==h
        provenance.append({'model':model,'checkpoint_sha256':asset['sha256'],'source_inference_sha256':asset['inference_assets_sha256']})
        if model in ['bpr-mf','lightgcn']:
            for key in ['user','item']:shutil.copy2(folder/(key+'_embeddings.npy'),assets/(model+'_'+key+'s.npy'))
        else:
            cp=torch.load(folder/'last.pt',map_location='cpu',weights_only=True,mmap=True)
            torch.save({'model':{n:v.clone() for n,v in cp['model'].items()},'source_checkpoint_sha256':asset['sha256']},assets/'tgn_weights.pt');del cp
            shutil.copy2(folder/'frozen_memory.npy',assets/'tgn_memory.npy')
    for name in ['neighbors','timestamps','behaviors','mask']:shutil.copy2(ROOT/f'outputs/stage03_models_training/indices/latest_history_k5/{name}.npy',assets/f'tgn_{name}.npy')
    for kind in ['user','item']:
        table=pq.read_table(ROOT/f'outputs/03_id_mapping/{kind}_mapping_train.parquet',columns=[kind+'_id',kind+'_index']).to_pandas().sort_values(kind+'_index');np.save(assets/(kind+'_ids.npy'),table[kind+'_id'].to_numpy())
    pop=pq.read_table(ROOT/'outputs/03_id_mapping/train_popularity.parquet').to_pandas().sort_values('item_index');np.save(assets/'popularity_counts.npy',pop.train_interactions.to_numpy())
    h=ROOT/'outputs/05_sampling_leakage/train_temporal_index';source={k:np.load(h/(k+'.npy'),mmap_mode='r') for k in ['indptr','neighbors','timestamps','behaviors']};nu=987717
    arrays={k:np.lib.format.open_memmap(assets/f'history_{k}.npy',mode='w+',dtype=dt,shape=(nu,10)) for k,dt in [('items',np.int32),('times',np.int64),('behaviors',np.uint8),('mask',np.bool_)]}
    for start in range(0,nu,20000):
        end=min(start+20000,nu);node=np.arange(start,end);lo=source['indptr'][node];hi=source['indptr'][node+1];pos=hi[:,None]-np.arange(10,0,-1);mask=pos>=lo[:,None];safe=np.maximum(pos,0)
        arrays['items'][start:end]=np.where(mask,source['neighbors'][safe]-987991,0);arrays['times'][start:end]=np.where(mask,source['timestamps'][safe],0);arrays['behaviors'][start:end]=np.where(mask,source['behaviors'][safe],0);arrays['mask'][start:end]=mask
    for value in arrays.values():value.flush();value._mmap.close()
    write(assets/'metadata.json',{'train_users':987717,'train_items':3490684,'all_users':987991,'all_items':4161138,'source_seed':20261118,'scope':'Selected Stage 4 weights. Standard PyTorch/PyG portable inference; not unfinished normalized variant or canonical CUDA benchmark bits.','source_artifacts':provenance})
    with (ROOT/'outputs/stage04_experiments/metrics_summary.csv').open(encoding='utf-8', newline='') as stream:
        metrics = [row for row in csv.DictReader(stream) if row['split'] == 'test' and row['group'] == 'all']
    if len(metrics) != 4 or {row['model'] for row in metrics} != {'popularity', 'bpr-mf', 'lightgcn', 'tgn'}:
        raise ValueError('Complete notebook 12 before exporting portable inference metrics')
    write(assets/'metrics.json', metrics)
    app=kit/'demo';app.mkdir(exist_ok=True);shutil.copy2(ROOT/'demo/portable_server.py',app/'portable_server.py');shutil.copytree(ROOT/'demo/static',app/'static',dirs_exist_ok=True);(app/'__init__.py').write_text('')
    shutil.copy2(ROOT/'gpu_bootstrap.py',kit/'gpu_bootstrap.py')
    (kit/'requirements.txt').write_text('numpy==2.4.6\ntorch-geometric==2.8.1\n',encoding='utf8')
    (kit/'README.txt').write_text('DEMO TAOBAO ĐỘC LẬP\n\nGiải nén vào một thư mục; cần Python3.11 và khoảng1,5GB cho gói giải nén, cộng thêm dung lượng cho môi trường PyTorch. Không cần CSV gốc hoặc optimizer.\nWindows cần Microsoft Visual C++ Runtime phù hợp để nạp PyTorch. Tạo môi trường rồi cài PyTorch phù hợp CPU/GPU và requirements.txt. PyTorch2.10.0 là phiên bản đã chạy.\nLệnh CPU ví dụ:\n  python -m venv .venv\n  .venv/Scripts/python.exe -m pip install torch==2.10.0 --index-url https://download.pytorch.org/whl/cpu\n  .venv/Scripts/python.exe -m pip install -r requirements.txt\n  .venv/Scripts/python.exe -m demo.portable_server --assets assets --device cpu\nMở http://127.0.0.1:8766. Có thể dùng --device cuda với môi trườngCUDA phù hợp.\n\nĐây là bốn mô hình đã chọn seed20261118 đã nghiệm thu. TGN dùng memoryTrain, chấm tại thời điểm chọn. Không đổi nhãn thành mô hình PyG+LayerNorm của thí nghiệm đối chứng. Suy luận portable dùng toán tửPyTorch/PyG chuẩn, có thể khác vài bit với phép chấm CUDA đã khóa; chỉ số Test hiển thị là kết quả gốc.\nSHA256 mọi tệp tài sản nằm trong manifest.json. CPU có thể chậm khi chấm toàn bộ danh mụcTGN.\n',encoding='utf8')
    files={p.relative_to(kit).as_posix():sha(p) for p in kit.rglob('*') if p.is_file() and p.name!='manifest.json'};write(kit/'manifest.json',{'files':files,'scope':'Self-contained inference assets + source; environments not included.','bytes':sum((kit/p).stat().st_size for p in files)})
    target=ROOT/'outputs/Taobao_portable_demo.zip'
    with zipfile.ZipFile(target,'w',zipfile.ZIP_STORED) as z:
        for p in kit.rglob('*'):
            if p.is_file():z.write(p,p.relative_to(kit).as_posix())
    with zipfile.ZipFile(target) as z:assert z.testzip() is None
    write(OUT/'portable_export.json',{'status':'EXPORTED_NOT_YET_TESTED','zip':str(target.relative_to(ROOT)),'bytes':target.stat().st_size,'sha256':sha(target),'members':len(files)+1})
    print(target,flush=True)
if __name__=='__main__':export()
