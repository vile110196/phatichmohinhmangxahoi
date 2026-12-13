"""Portable real-weight inference: CPU or CUDA, standard PyTorch + PyG only.

No custom CUDA DLL kernels, raw CSV, full temporal arrays or optimizer required.
Uses the accepted seed18 baselines; it does not relabel unfinished new training.
"""
import gpu_bootstrap
from pathlib import Path
import json,argparse,time,threading
from http.server import ThreadingHTTPServer,SimpleHTTPRequestHandler
from urllib.parse import urlparse,parse_qs
from datetime import datetime,timezone,timedelta
import numpy as np
import torch
from torch import nn
from torch_geometric.nn import MessagePassing
TZ=timezone(timedelta(hours=8))
class SumMessages(MessagePassing):
    def __init__(self):super().__init__(aggr='add',node_dim=0);self.edges={}
    def forward(self,values):
        n,k,d=values.shape
        if n not in self.edges:self.edges[n]=torch.stack([torch.arange(n*k,device=values.device),torch.arange(n,device=values.device).repeat_interleave(k)])
        return self.propagate(self.edges[n],x=(values.reshape(-1,d),None),size=(n*k,n))
    def message(self,x_j):return x_j
def neural_model(d):
    m=nn.Module();m.message_mlp=nn.Sequential(nn.Linear(2*d+5,d),nn.Tanh(),nn.Linear(d,d));m.gru=nn.GRUCell(d,d);m.time_encoding=nn.Linear(1,d);m.behavior_embedding=nn.Embedding(4,4)
    m.query=nn.Linear(d,d);m.key=nn.Linear(2*d+4,d);m.value=nn.Linear(2*d+4,d);m.output=nn.Sequential(nn.Linear(2*d,d),nn.Tanh());m.link=nn.Sequential(nn.Linear(3*d,d),nn.ReLU(),nn.Linear(d,1));return m
class Engine:
    def __init__(self,assets,device='auto'):
        self.assets=Path(assets);self.meta=json.loads((self.assets/'metadata.json').read_text(encoding='utf8'));self.nu=self.meta['train_users'];self.ni=self.meta['train_items'];self.au=self.meta['all_users'];self.device=torch.device('cuda' if device=='auto' and torch.cuda.is_available() else 'cpu' if device=='auto' else device)
        torch.set_num_threads(4);torch.backends.cuda.matmul.allow_tf32=False
        self.raw_users=np.load(self.assets/'user_ids.npy',mmap_mode='r');self.user_order=np.argsort(self.raw_users);self.sorted_users=self.raw_users[self.user_order];self.raw_items=np.load(self.assets/'item_ids.npy',mmap_mode='r')
        self.pop=np.load(self.assets/'popularity_counts.npy',mmap_mode='r');self.pop_order=np.lexsort((np.arange(self.ni),-self.pop))[:20]
        self.history={k:np.load(self.assets/f'history_{k}.npy',mmap_mode='r') for k in ['items','times','behaviors','mask']};self.loaded=None;self.cache={};self.lock=threading.Lock();self.messages=SumMessages().to(self.device)
    def load(self,kind):
        if self.loaded==kind:return
        self.cache.clear();self.messages.edges.clear()
        if self.device.type=='cuda':torch.cuda.empty_cache()
        if kind in ['bpr-mf','lightgcn']:
            self.cache['users']=np.load(self.assets/f'{kind}_users.npy',mmap_mode='r');self.cache['items']=torch.as_tensor(np.array(np.load(self.assets/f'{kind}_items.npy',mmap_mode='r')),device=self.device)
        else:
            payload=torch.load(self.assets/'tgn_weights.pt',map_location='cpu',weights_only=True);m=neural_model(16).to(self.device);m.load_state_dict(payload['model']);m.eval();self.cache['model']=m
            for name in ['memory','neighbors','timestamps','behaviors','mask']:
                arr=np.load(self.assets/f'tgn_{name}.npy',mmap_mode='r');self.cache[name]=torch.as_tensor(np.array(arr),device=self.device)
        self.loaded=kind
    def encode(self,nodes,t):
        ids=torch.as_tensor(nodes,dtype=torch.int64,device=self.device);c=self.cache;m=c['model'];own=c['memory'][ids];mask=c['mask'][ids];neighbor=c['memory'][c['neighbors'][ids].long()]
        # np log1p in float64 -> float32 matches Train feature convention.
        delta=torch.where(mask,t-c['timestamps'][ids],0).cpu().numpy();dt=torch.as_tensor(np.log1p(delta).astype(np.float32),device=self.device)[...,None]
        te=torch.cos(m.time_encoding(dt));be=m.behavior_embedding(c['behaviors'][ids].long());features=torch.cat([neighbor,te,be],-1)
        logits=(m.query(own)[:,None,:]*m.key(features)).sum(-1)/4.;weights=torch.softmax(logits.masked_fill(~mask,-1e9),-1)*mask;weights/=weights.sum(-1,keepdim=True).clamp_min(1e-12)
        context=self.messages(weights[...,None]*m.value(features));return m.output(torch.cat([own,context],-1))
    @torch.inference_mode()
    def recommend(self,user,kind,t):
        if kind not in ['popularity','bpr-mf','lightgcn','tgn']:raise ValueError('Mô hình không hợp lệ')
        if not 1512057600<=t<=1512316799 or not 0<user<2**63:raise ValueError('Mã User hoặc thời điểm ngoài phạm vi')
        began=time.perf_counter()
        with self.lock:
            pos=int(np.searchsorted(self.sorted_users,user));warm=pos<len(self.sorted_users) and self.sorted_users[pos]==user;u=int(self.user_order[pos]) if warm else None;actual=kind if warm else 'popularity'
            if actual=='popularity':ids=self.pop_order;scores=self.pop[ids].astype(float)
            else:
                self.load(actual);ids=np.empty(0,np.int64);scores=np.empty(0,np.float32)
                if actual=='tgn':zu=self.encode(np.array([u]),t)
                else:zu=torch.as_tensor(np.array(self.cache['users'][u]),device=self.device)
                for start in range(0,self.ni,32768):
                    block=np.arange(start,min(start+32768,self.ni),dtype=np.int64)
                    if actual=='tgn':
                        zi=self.encode(self.au+block,t);a=zu.expand(len(zi),-1);values=self.cache['model'].link(torch.cat([a,zi,a*zi],-1)).squeeze(-1).cpu().numpy()
                    else:values=(self.cache['items'][start:start+len(block)]@zu).cpu().numpy()
                    assert np.isfinite(values).all();new_ids=np.r_[ids,block];new_scores=np.r_[scores,values];order=np.lexsort((new_ids,-new_scores))[:20];ids=new_ids[order];scores=new_scores[order]
            history=[]
            if warm:
                for j in np.flatnonzero(self.history['mask'][u]):
                    ts=int(self.history['times'][u,j]);assert ts<t
                    history.append({'item_id':int(self.raw_items[self.history['items'][u,j]]),'time':datetime.fromtimestamp(ts,TZ).isoformat(),'behavior':['pv','fav','cart','buy'][int(self.history['behaviors'][u,j])]})
            return {'requested_model':kind,'model':actual,'user_id':user,'warm_user':bool(warm),'timestamp':t,'time':datetime.fromtimestamp(t,TZ).isoformat(),'catalog_items':self.ni,'seed':20261118,'memory_cutoff':'2017-11-30 23:59:59 UTC+8','memory_unchanged':True if actual=='tgn' else None,'recommendations':[{'rank':j+1,'item_id':int(self.raw_items[i]),'item_index':int(i),'score':float(score)} for j,(i,score) in enumerate(zip(ids,scores))],'history':history,'seconds':time.perf_counter()-began}
def main():
    p=argparse.ArgumentParser();p.add_argument('--assets',default='assets');p.add_argument('--device',default='auto',choices=['auto','cpu','cuda']);p.add_argument('--port',type=int,default=8766);a=p.parse_args();engine=Engine(a.assets,a.device)
    web=Path(__file__).resolve().parent/'static'
    class Handler(SimpleHTTPRequestHandler):
        def __init__(self,*args,**kwargs):super().__init__(*args,directory=str(web),**kwargs)
        def do_GET(self):
            url=urlparse(self.path)
            try:
                if url.path=='/api/info':value={'default_user':int(engine.sorted_users[0]),'models':['popularity','bpr-mf','lightgcn','tgn'],'catalog':engine.ni,'device':str(engine.device)}
                elif url.path=='/api/metrics':value=json.loads((engine.assets/'metrics.json').read_text())
                elif url.path=='/api/recommend':
                    q=parse_qs(url.query);value=engine.recommend(int(q['user'][0]),q['model'][0],int(q['time'][0]))
                elif url.path.startswith('/api/'):raise ValueError('Đường dẫn không hợp lệ')
                else:return super().do_GET()
                status=200
            except (KeyError,ValueError) as e:value={'error':str(e)};status=400
            except Exception as e:
                import traceback;traceback.print_exc();value={'error':'Không đọc được mô hình hoặc tài sản demo.'};status=500
            raw=json.dumps(value,ensure_ascii=False).encode();self.send_response(status);self.send_header('Content-Type','application/json; charset=utf-8');self.end_headers();self.wfile.write(raw)
    print('PORTABLE_READY http://127.0.0.1:'+str(a.port),flush=True);ThreadingHTTPServer(('127.0.0.1',a.port),Handler).serve_forever()
if __name__=='__main__':main()
