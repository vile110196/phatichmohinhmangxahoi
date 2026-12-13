"""Independent full-row checks of completed held-out evaluation artifacts."""
import csv,json,os
from pathlib import Path
import numpy as np
import pyarrow.parquet as pq
from .data import sha256


def audit_validation(data,kind,seed,split='validation'):
    folder=data.out/kind/str(seed);rp=folder/(split+'_evaluation_report.json')
    report=json.loads(rp.read_text(encoding='utf-8'));status=json.loads((folder/'training_status.json').read_text(encoding='utf-8'))
    assert report['status']=='PASS' and status['training_complete']
    assert report['fingerprint']==status['fingerprint']==data.fingerprint
    assert report['full_catalog'] and not report['sampling']
    assert (kind=='tgn')==report['event_timestamp_scoring']
    path=folder/(split+'_rank_certificates.parquet');assert sha256(path)==report['certificates_sha256']
    a=data.arrays[split];N=len(a['timestamp']);offset=data.split_info[split]['event_offset']
    assert N==report['events']==pq.read_metadata(path).num_rows
    totals={g:{'events':0,'hits':0,'ndcg_sum':0.} for g in ['all','warm','pv','fav','cart','buy']}
    routes=np.zeros(3,np.int64);position=0
    for batch in pq.ParquetFile(path).iter_batches(batch_size=250000):
        values=batch.to_pydict();B=batch.num_rows;end=position+B
        ids=np.asarray(values['event_id']);np.testing.assert_array_equal(ids,np.arange(offset+position,offset+end))
        u=np.asarray(a['user_index'][position:end]);i=np.asarray(a['item_index'][position:end]);b=np.asarray(a['behavior_id'][position:end])
        known=i<data.ni;warm=(u<data.nu)&known
        expected_route=np.where(known,1,0).astype(np.uint8)
        if kind!='popularity':expected_route[warm]=2
        route=np.asarray(values['route']);np.testing.assert_array_equal(route,expected_route)
        ranks=np.array([-1 if r is None else r for r in values['exact_rank']],np.int64)
        lower=np.asarray(values['rank_lower_bound']);examined=np.asarray(values['candidate_scores_computed'])
        hit=known&(ranks>0)&(ranks<=20);np.testing.assert_array_equal(values['hit_at_20'],hit)
        assert np.all(lower>=1) and np.all((ranks>0)|(lower>20))
        assert np.all((examined>=0)&(examined<=data.ni))
        assert not hit[~known].any() and np.all(ranks[~known]==data.ni+1)
        if kind=='tgn':assert np.all(examined[(route==2)&hit]==data.ni)
        expected_ndcg=np.zeros(B);expected_ndcg[hit]=1/np.log2(ranks[hit]+1)
        np.testing.assert_allclose(values['ndcg_at_20'],expected_ndcg,rtol=0,atol=1e-14)
        masks={'all':np.ones(B,bool),'warm':warm}
        masks.update({name:b==value for value,name in enumerate(['pv','fav','cart','buy'])})
        for name,mask in masks.items():
            totals[name]['events']+=int(mask.sum());totals[name]['hits']+=int(hit[mask].sum())
            totals[name]['ndcg_sum']+=float(expected_ndcg[mask].sum())
        routes+=np.bincount(route,minlength=3);position=end
    assert position==N
    for row in report['metrics']:
        actual=totals[row['group']];count=actual['events']
        assert row['events']==count and row['hits']==actual['hits']
        assert abs(row['ndcg_sum']-actual['ndcg_sum'])<1e-7
        assert abs(row['recall_at_20']-(actual['hits']/count if count else 0))<1e-14
        assert abs(row['ndcg_at_20']-(actual['ndcg_sum']/count if count else 0))<1e-13
    with open(folder/(split+'_metrics.csv'),newline='',encoding='utf-8') as stream:
        csv_rows=list(csv.DictReader(stream))
    assert len(csv_rows)==len(totals)
    for row in csv_rows:
        actual=totals[row['group']];assert int(row['events'])==actual['events'] and int(row['hits'])==actual['hits']
        assert abs(float(row['ndcg_sum'])-actual['ndcg_sum'])<1e-7
    result={'status':'PASS','model':kind,'split':split,'events_verified':N,
        'event_ids_contiguous_unique_exact_split':True,'cold_routing_and_denominator_verified':True,
        'all_row_metrics_recomputed':True,'report_csv_match':True,
        'route_counts':{'cold_target':int(routes[0]),'popularity':int(routes[1]),'neural':int(routes[2])},
        'tgn_possible_hits_exhaust_full_catalog_verified':kind=='tgn',
        'source_evaluation_report_sha256':sha256(rp),'fingerprint':data.fingerprint}
    output=folder/(split+'_acceptance_report.json');tmp=output.with_suffix('.json.tmp')
    tmp.write_text(json.dumps(result,indent=2),encoding='utf-8');os.replace(tmp,output)
    return result
