"""Actual HTTP end-to-end tests of frozen-checkpoint inference, not mock results."""
from pathlib import Path
import hashlib,json,time,urllib.request,urllib.error
ROOT=Path(__file__).resolve().parents[1];OUT=ROOT/'outputs/assignment_revision'
def get(path):
    with urllib.request.urlopen('http://127.0.0.1:8766'+path,timeout=900) as r:return json.load(r)
user=get('/api/info')['default_user'];runs=[]
for model,t,u in [('popularity',1512187200,user),('bpr-mf',1512187200,user),('lightgcn',1512187200,user),('tgn',1512187200,user),('tgn',1512273600,user),('tgn',1512187200,999999999999)]:
    print(model,t,u,flush=True);r=get(f'/api/recommend?user={u}&model={model}&time={t}')
    assert len(r['recommendations'])==20 and len({i['item_id'] for i in r['recommendations']})==20
    assert r['catalog_items']==3490684
    assert all(x['time']<'2017-12-01' for x in r['history'])
    if u!=user:assert r['model']=='popularity' and not r['warm_user']
    if r['model']=='tgn':assert r['memory_unchanged'] is True
    runs.append(r)
    (OUT/'portable_examples.json').write_text(json.dumps(runs,ensure_ascii=False,indent=2),encoding='utf8')
assert runs[3]['timestamp']!=runs[4]['timestamp']
assert [(x['item_id'],x['score']) for x in runs[3]['recommendations']]!=[(x['item_id'],x['score']) for x in runs[4]['recommendations']]
for query in ['user=-1&model=tgn&time=1512187200','user=1&model=bad&time=1512187200','user=1&model=tgn&time=1512057599']:
    try:get('/api/recommend?'+query);raise AssertionError('Invalid request accepted')
    except urllib.error.HTTPError as e:assert e.code==400
(OUT/'portable_acceptance.json').write_text(json.dumps({'status':'PASS','cases':9,'real_full_catalog_queries':5,'cold_fallback_queries':1,'invalid_request_cases':3,'timestamp_sensitive_tgn':True,'no_evaluation_memory_update':True,'seed':20261118},indent=2))
print('PASS',flush=True)

