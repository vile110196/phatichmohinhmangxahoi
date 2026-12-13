"""Stage 4: bounded Validation selection, frozen multi-seed Test, real artifacts."""
from pathlib import Path
from datetime import datetime,timezone
import copy,json,os,subprocess,time,shutil,csv
import numpy as np
from .data import Dataset,sha256
from .atomic_io import replace

ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'outputs/stage04_experiments'
MODELS=['popularity','bpr-mf','lightgcn','tgn']
SEEDS=[20261118,20261119,20261120]


def read(path):return json.loads(Path(path).read_text(encoding='utf-8'))
def training_python():
    config=ROOT/'outputs/stage03_models_training/environment_configuration.json'
    settings=read(config) if config.is_file() else {}
    for candidate in (os.environ.get('TAOBAO_GPU_PYTHON'),settings.get('training_interpreter'),ROOT/'.venv-gpu/Scripts/python.exe'):
        if candidate and Path(candidate).is_file():
            return str(candidate)
    raise FileNotFoundError('Đặt TAOBAO_GPU_PYTHON trỏ tới Python dùng để huấn luyện ở notebook 11.')
def write(value,path):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    tmp=path.with_suffix(path.suffix+'.tmp');tmp.write_text(json.dumps(value,ensure_ascii=False,indent=2),encoding='utf-8');replace(tmp,path)
def now():return datetime.now(timezone.utc).isoformat()
def run_root(candidate):return OUT/'runs'/candidate
def data_for(candidate):
    data=Dataset(ROOT);data.out=run_root(candidate);data.out.mkdir(parents=True,exist_ok=True);return data


def initialize():
    OUT.mkdir(parents=True,exist_ok=True)
    gate=ROOT/'outputs/stage03_models_training/stage_completion_report.json';r=read(gate)
    if r['status']!='STAGE_COMPLETE' or r['passed_items']!=7:raise ValueError('Accept Stage 3 first')
    plan_path=OUT/'experiment_plan.json'
    if plan_path.exists():
        plan=read(plan_path)
        if plan['stage3_sha256']!=sha256(gate):raise ValueError('Stage 3 changed after Stage 4 registration')
        return plan
    for name,h in r['checkpoint_artifacts_sha256'].items():
        if sha256(gate.parent/name)!=h:raise ValueError('Stage 3 checkpoint/embedding mismatch: '+name)
    configs={k:copy.deepcopy(r['training'][k].get('config')) for k in MODELS}
    candidates={'baseline':{'models':MODELS,'config':configs},
        'mf-e2':{'models':['bpr-mf'],'config':{'bpr-mf':dict(configs['bpr-mf'],epochs=2)}},
        'light-eps12-e10':{'models':['lightgcn'],'config':{'lightgcn':dict(configs['lightgcn'],epochs=10,light_lr=.01,adam_eps=1e-12)}},
        'light-eps12-e30':{'models':['lightgcn'],'config':{'lightgcn':dict(configs['lightgcn'],epochs=30,light_lr=.01,adam_eps=1e-12)}}}
    plan={'registered_at_utc':now(),'stage3_sha256':sha256(gate),'stage3_path':str(gate),
        'seeds':SEEDS,'selection_seed':SEEDS[0],'models':MODELS,'candidates':candidates,
        'selection_criterion':['max Validation all-event NDCG@20','max Recall@20 on tie','lexicographic candidate ID'],
        'selection_uses_test':False,'test_events':27440028,'validation_events':10859436,
        'train_events':61795767,'catalog_items':3490684,'k':20,
        'protocol':{'unit':'event-level, single held-out target','behaviors':['pv','fav','cart','buy'],
            'repeat_recommendations':True,'candidates':'All Train items','cold_target':'Retain as miss in denominator',
            'cold_user':'Train popularity fallback','tgn':'Actual event timestamp; frozen completed Train memory',
            'sampled_evaluation':False,'test_only_after_selection_and_checkpoint_freeze':True},
        'scope_note':'TGN custom memory-attention variant; no claim of official-paper reproduction. Three seeds give descriptive mean/sample std, not a significance claim.'}
    write(plan,plan_path);return plan


def config_for(candidate,kind,seed):
    plan=initialize();entry=plan['candidates'][candidate]
    if kind not in entry['models']:raise ValueError('Model not registered in this candidate')
    config=copy.deepcopy(entry['config'][kind])
    if config is not None:config['seed']=int(seed)
    return config


def adopt_stage3():
    plan=initialize();source=ROOT/'outputs/stage03_models_training';destination=run_root('baseline')
    files=['training_status.json','training.jsonl','last.pt','user_embeddings.npy','item_embeddings.npy',
        'popularity_model.npz','validation_evaluation_report.json','validation_metrics.csv',
        'validation_acceptance_report.json','validation_rank_certificates.parquet',
        'frozen_memory.npy','frozen_memory_manifest.json','recommendations.npy','ranked_users.npy',
        'validation_certified_miss_users.npy','validation_screen_manifest.json','topk_cache_manifest.json']
    evidence={}
    for kind in MODELS:
        original=source/kind/str(SEEDS[0]);target=destination/kind/str(SEEDS[0]);target.mkdir(parents=True,exist_ok=True)
        receipt=target/'adopted_source.json'
        if receipt.exists():
            if read(receipt)['stage3_sha256']!=plan['stage3_sha256']:raise ValueError('Adoption source changed')
            evidence[kind]=read(receipt);continue
        hashes={}
        for name in files:
            if not (original/name).exists():continue
            shutil.copy2(original/name,target/name);hashes[name]=sha256(target/name)
        # Keep absolute provenance of the source shard namespace, not a dangling relative path.
        report=read(target/'validation_evaluation_report.json')
        if report.get('shards'):report['shards']=str(source/report['shards'])
        report['evaluation_reused_from']={'path':str(original/'validation_evaluation_report.json'),
            'sha256':sha256(original/'validation_evaluation_report.json'),'identical_model_and_data':True}
        write(report,target/'validation_evaluation_report.json')
        hashes['validation_evaluation_report.json']=sha256(target/'validation_evaluation_report.json')
        evidence[kind]={'source':str(original),'stage3_sha256':plan['stage3_sha256'],
            'copied_files_sha256':hashes,'adopted_at_utc':now()}
        write(evidence[kind],receipt)
    write(evidence,OUT/'stage3_adoption.json');return evidence


def job_state(candidate,kind,seed,action):
    return run_root(candidate)/kind/str(seed)/(action+'_stage4_state.json')


def run_job(candidate,kind,seed,action):
    import psutil
    if action=='test':assert_test_allowed(candidate,kind,seed)
    state_path=job_state(candidate,kind,seed,action)
    if state_path.exists():
        job=read(state_path)
        if job.get('running'):
            try:
                process=psutil.Process(job['pid'])
                if abs(process.create_time()-job['process_created'])<.01:
                    while process.is_running():
                        try:
                            if process.status()==psutil.STATUS_ZOMBIE:break
                        except psutil.NoSuchProcess:break
                        time.sleep(10)
            except psutil.NoSuchProcess:pass
    folder=run_root(candidate)/kind/str(seed);status=folder/'training_status.json'
    report=folder/(action+'_evaluation_report.json')
    if action=='train' and status.exists():
        value=read(status)
        if value.get('training_complete'):
            expected=config_for(candidate,kind,seed)
            if expected is not None and value.get('config')!=expected:raise ValueError('Completed config mismatch')
            return value
    if action in ('validation','test') and report.exists():
        value=read(report)
        if value.get('status')=='PASS':
            expected=initialize()[action+'_events']
            if value['events']!=expected or value['split']!=action:raise ValueError('Held-out split mismatch')
            return value
    log=ROOT/'.local'/f'stage04-{candidate}-{kind}-{seed}-{action}.log'
    with open(log,'a',encoding='utf-8') as stream:
        subprocess.run([training_python(),'-u','-m','experiments.stage4_worker',
            '--candidate',candidate,'--model',kind,'--seed',str(seed),'--action',action],cwd=ROOT,
            stdout=stream,stderr=subprocess.STDOUT,check=True)
    return read(status if action=='train' else report)


def tune():
    plan=initialize();rows=[]
    for candidate,spec in plan['candidates'].items():
        for kind in spec['models']:
            if candidate!='baseline':run_job(candidate,kind,SEEDS[0],'train')
            report=run_job(candidate,kind,SEEDS[0],'validation')
            metric=next(r for r in report['metrics'] if r['group']=='all')
            rows.append(dict(metric,candidate=candidate,config=config_for(candidate,kind,SEEDS[0])))
    import pandas as pd
    frame=pd.DataFrame(rows);frame.to_csv(OUT/'validation_candidates.csv',index=False)
    return rows


def lock_selection():
    plan=initialize();path=OUT/'selection_lock.json'
    if path.exists():
        lock=read(path)
        if lock['plan_sha256']!=sha256(OUT/'experiment_plan.json'):raise ValueError('Plan changed after locking')
        return lock
    selected={};evidence={}
    for kind in MODELS:
        options=[]
        for candidate,spec in plan['candidates'].items():
            if kind not in spec['models']:continue
            folder=run_root(candidate)/kind/str(SEEDS[0]);rp=folder/'validation_evaluation_report.json';report=read(rp)
            if report['status']!='PASS' or report['events']!=plan['validation_events']:raise ValueError('Complete Validation required')
            metric=next(r for r in report['metrics'] if r['group']=='all')
            options.append((candidate,metric,rp))
        winner=select_winner(options)
        selected[kind]=winner[0]
        evidence[kind]=[{'candidate':c,'validation':m,'report_sha256':sha256(p)} for c,m,p in options]
    lock={'locked_at_utc':now(),'plan_sha256':sha256(OUT/'experiment_plan.json'),
        'stage3_sha256':plan['stage3_sha256'],'selected':selected,'validation_evidence':evidence,
        'test_used_for_selection':False,'selection_seed':SEEDS[0],'seeds':SEEDS}
    write(lock,path);return lock


def select_winner(options):
    if not options:raise ValueError('No Validation candidates')
    return sorted(options,key=lambda x:(-x[1]['ndcg_at_20'],-x[1]['recall_at_20'],x[0]))[0]


def fit_replicates():
    lock=lock_selection()
    for seed in SEEDS[1:]:
        for kind in ['bpr-mf','lightgcn','tgn']:
            candidate=lock['selected'][kind]
            run_job(candidate,kind,seed,'train');run_job(candidate,kind,seed,'validation')
    return freeze_test()


def freeze_test():
    plan=initialize();selection=read(OUT/'selection_lock.json');path=OUT/'test_lock.json'
    if path.exists():
        lock=read(path)
        if lock['selection_sha256']!=sha256(OUT/'selection_lock.json'):raise ValueError('Selection changed after Test lock')
        return lock
    artifacts=[]
    for kind,candidate in selection['selected'].items():
        for seed in ([SEEDS[0]] if kind=='popularity' else SEEDS):
            folder=run_root(candidate)/kind/str(seed);status=read(folder/'training_status.json');report=read(folder/'validation_evaluation_report.json')
            if not status['training_complete'] or report['events']!=plan['validation_events'] or report['status']!='PASS':raise ValueError('Incomplete pre-Test run')
            asset=folder/('popularity_model.npz' if kind=='popularity' else 'last.pt')
            artifacts.append({'model':kind,'candidate':candidate,'seed':seed,'asset':str(asset),
                'sha256':sha256(asset),'validation_sha256':sha256(folder/'validation_evaluation_report.json'),
                'inference_assets_sha256':{str(p):sha256(p) for p in
                    ([folder/'user_embeddings.npy',folder/'item_embeddings.npy'] if kind in ('bpr-mf','lightgcn') else
                     [folder/'frozen_memory.npy'] if kind=='tgn' else [asset])}})
    lock={'frozen_at_utc':now(),'selection_sha256':sha256(OUT/'selection_lock.json'),
        'plan_sha256':sha256(OUT/'experiment_plan.json'),'artifacts':artifacts,
        'test_events':plan['test_events'],'test_has_not_informed_selection':True}
    write(lock,path);return lock


def assert_test_allowed(candidate,kind,seed):
    plan=initialize();lock=read(OUT/'test_lock.json')
    if lock['plan_sha256']!=sha256(OUT/'experiment_plan.json') or lock['selection_sha256']!=sha256(OUT/'selection_lock.json'):
        raise ValueError('Test lock no longer matches plan/selection')
    matches=[r for r in lock['artifacts'] if (r['candidate'],r['model'],r['seed'])==(candidate,kind,seed)]
    if len(matches)!=1 or sha256(matches[0]['asset'])!=matches[0]['sha256']:raise ValueError('Checkpoint is not frozen for Test')
    for path,h in matches[0]['inference_assets_sha256'].items():
        if sha256(path)!=h:raise ValueError('Frozen inference asset changed: '+path)
    return matches[0]


def evaluate_test():
    lock=freeze_test()
    for row in lock['artifacts']:run_job(row['candidate'],row['model'],row['seed'],'test')
    return lock


def with_cold_group(rows):
    """The disjoint complement of warm retains every cold event in the denominator."""
    rows=copy.deepcopy(rows);all_row=next(r for r in rows if r['group']=='all');warm=next(r for r in rows if r['group']=='warm')
    cold=dict(all_row,group='cold')
    for key in ['events','hits','ndcg_sum']:cold[key]=all_row[key]-warm[key]
    cold['recall_at_20']=cold['hits']/cold['events'] if cold['events'] else 0.
    cold['ndcg_at_20']=cold['ndcg_sum']/cold['events'] if cold['events'] else 0.
    rows.append(cold);return rows


def summarize():
    import pandas as pd
    from .acceptance import audit_validation
    lock=freeze_test();rows=[];audits=[];training=[]
    for artifact in lock['artifacts']:
        kind=artifact['model'];candidate=artifact['candidate'];seed=artifact['seed'];data=data_for(candidate)
        assert_test_allowed(candidate,kind,seed)
        folder=data.out/kind/str(seed);status=read(folder/'training_status.json')
        assert status['fingerprint']==data.fingerprint and status['training_complete']
        if kind in ('bpr-mf','lightgcn'):
            assert status['completed_epochs']==status['config']['epochs']
            assert status['examples_processed']==initialize()['train_events']*status['completed_epochs']
        elif kind=='tgn':
            from .stage4_validation import audit_causal_training
            audit_causal_training(data,seed)
        training.append(dict(model=kind,candidate=candidate,seed=seed,status=status))
        for split in ['validation','test']:
            report=read(folder/(split+'_evaluation_report.json'))
            if split=='validation' and sha256(folder/(split+'_evaluation_report.json'))!=artifact['validation_sha256']:
                raise ValueError('Validation report changed after freeze')
            audits.append(audit_validation(data,kind,seed,split))
            for actual in with_cold_group(report['metrics']):
                for reported_seed in (SEEDS if kind=='popularity' else [seed]):
                    rows.append(dict(actual,seed=reported_seed,actual_fit_seed=seed,candidate=candidate,
                        deterministic_result_reused=(kind=='popularity'),
                        checkpoint_sha256=artifact['sha256'],report_sha256=sha256(folder/(split+'_evaluation_report.json'))))
    frame=pd.DataFrame(rows);frame.to_csv(OUT/'metrics.csv',index=False)
    grouped=[]
    for (split,kind,group),part in frame.groupby(['split','model','group'],sort=False):
        if sorted(part.seed.tolist())!=SEEDS or part.events.nunique()!=1:raise ValueError('Incomplete comparable seeds')
        grouped.append({'split':split,'model':kind,'group':group,'events_per_seed':int(part.events.iloc[0]),
            'seeds':len(part),'independent_fits':1 if kind=='popularity' else len(part),
            'recall_at_20_mean':float(part.recall_at_20.mean()),'recall_at_20_std':float(part.recall_at_20.std(ddof=1)),
            'ndcg_at_20_mean':float(part.ndcg_at_20.mean()),'ndcg_at_20_std':float(part.ndcg_at_20.std(ddof=1))})
    pd.DataFrame(grouped).to_csv(OUT/'metrics_summary.csv',index=False)
    write({'audits':audits,'count':len(audits)},OUT/'full_row_audits.json')
    write(training,OUT/'training_summary.json')
    write(lock,OUT/'checkpoint_manifest.json')
    return grouped


def make_plots():
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    import pandas as pd
    figures=OUT/'figures';figures.mkdir(exist_ok=True);outputs=[]
    plt.rcParams.update({'font.size':10,'figure.dpi':120,'savefig.bbox':'tight'})
    def save(fig,name):
        for ext in ['png','pdf']:
            path=figures/(name+'.'+ext);fig.savefig(path);outputs.append(str(path))
        plt.close(fig)
    selection=read(OUT/'selection_lock.json')
    fig,axes=plt.subplots(1,3,figsize=(15,4))
    loss_rows=[]
    for ax,kind in zip(axes,['bpr-mf','lightgcn','tgn']):
        candidate=selection['selected'][kind]
        for seed in SEEDS:
            log=run_root(candidate)/kind/str(seed)/'training.jsonl'
            records=[json.loads(line) for line in log.read_text().splitlines() if line.strip()]
            if kind=='tgn':
                points={r['completed_groups']:r for r in records if 'window_loss' in r}
                points=[points[x] for x in sorted(points)]
                x=[r['train_events']/61795767 for r in points];y=[r['window_loss'] for r in points]
                ax.set_xlabel('Fraction of full chronological Train replay')
            else:
                points={r['epoch']:r for r in records if r.get('phase')=='epoch_complete'}
                points=[points[x] for x in sorted(points)]
                x=[r['epoch'] for r in points];y=[r['loss'] for r in points];ax.set_xlabel('Epoch (all Train rows)')
            ax.plot(x,y,label=str(seed),lw=1.2)
            loss_rows.extend(dict(model=kind,seed=seed,x=xv,loss=yv) for xv,yv in zip(x,y))
        ax.set_title(kind);ax.set_ylabel('Training objective' if kind!='tgn' else 'Window mean logistic loss')
        ax.grid(alpha=.25);ax.legend(fontsize=8)
    fig.suptitle('Actual training logs; objectives shown separately');fig.tight_layout();save(fig,'training_loss')
    pd.DataFrame(loss_rows).to_csv(OUT/'training_curves.csv',index=False)
    candidates=pd.read_csv(OUT/'validation_candidates.csv')
    fig,axes=plt.subplots(1,2,figsize=(11,4))
    for ax,kind in zip(axes,['bpr-mf','lightgcn']):
        part=candidates[candidates.model==kind]
        for _,row in part.iterrows():
            cfg=config_for(row.candidate,kind,SEEDS[0]);epoch=cfg['epochs']
            ax.scatter(epoch,row.ndcg_at_20,s=45)
            ax.annotate(row.candidate,(epoch,row.ndcg_at_20),textcoords='offset points',xytext=(3,6),fontsize=8)
        ax.set_title(kind);ax.set_xlabel('Completed epochs');ax.set_ylabel('Full Validation NDCG@20');ax.grid(alpha=.25)
        ax.margins(x=.25,y=.3)
    fig.suptitle('Measured Validation endpoints only (selection seed 20261118)');fig.tight_layout();save(fig,'validation_endpoints')
    summary=pd.read_csv(OUT/'metrics_summary.csv');part=summary[(summary.split=='test')&(summary.group=='all')].set_index('model').loc[MODELS]
    fig,axes=plt.subplots(1,2,figsize=(11,4));x=np.arange(len(MODELS))
    for ax,metric in zip(axes,['recall_at_20','ndcg_at_20']):
        ax.bar(x,part[metric+'_mean']*100,yerr=part[metric+'_std']*100,capsize=4,color=['#718096','#2b6cb0','#38a169','#d69e2e'])
        ax.set_xticks(x,MODELS);ax.set_ylabel(metric.replace('_',' ')+' (%)');ax.grid(axis='y',alpha=.25)
    fig.suptitle('Full Test: mean ± sample SD across 3 seeds; Popularity deterministic');fig.tight_layout();save(fig,'test_model_comparison')
    fig,axes=plt.subplots(1,2,figsize=(13,4))
    for ax,groups in zip(axes,[['pv','fav','cart','buy'],['warm','cold']]):
        for idx,kind in enumerate(MODELS):
            p=summary[(summary.split=='test')&(summary.model==kind)].set_index('group').loc[groups]
            pos=np.arange(len(groups))+(idx-1.5)*.19
            ax.bar(pos,p.ndcg_at_20_mean*100,width=.18,yerr=p.ndcg_at_20_std*100,capsize=2,label=kind)
        ax.set_xticks(np.arange(len(groups)),groups);ax.set_ylabel('Full Test NDCG@20 (%)');ax.grid(axis='y',alpha=.25)
    axes[0].legend(fontsize=8);fig.suptitle('Behavior and cold-start breakdown; all events retained');fig.tight_layout();save(fig,'test_groups')
    write({'files':outputs,'source_metrics_sha256':sha256(OUT/'metrics.csv')},OUT/'figure_manifest.json')
    return outputs


def accept():
    import zipfile
    import pandas as pd
    from .stage4_runtime_lock import guard
    runtime_lock=guard()
    from .stage4_exports import verify
    export_checks=verify()
    plan=initialize();lock=freeze_test();audits=read(OUT/'full_row_audits.json')['audits']
    frame=pd.read_csv(OUT/'metrics.csv');summary=pd.read_csv(OUT/'metrics_summary.csv')
    assert len(lock['artifacts'])==10 and len(audits)==20 and all(r['status']=='PASS' for r in audits)
    assert len(frame)==168 and len(summary)==56
    for split,n in [('validation',plan['validation_events']),('test',plan['test_events'])]:
        all_rows=frame[(frame.split==split)&(frame.group=='all')]
        assert len(all_rows)==12 and (all_rows.events==n).all() and all_rows.exact_full_catalog_metric.all()
    for artifact in lock['artifacts']:
        assert_test_allowed(artifact['candidate'],artifact['model'],artifact['seed'])
        if artifact['model']=='tgn':
            folder=run_root(artifact['candidate'])/'tgn'/str(artifact['seed'])
            causal=read(folder/'causal_memory_acceptance.json');assert causal['status']=='PASS'
            for split in ['validation','test']:
                report=read(folder/(split+'_evaluation_report.json'))
                assert report['event_timestamp_scoring'] and report['frozen_train_state'] and not report['sampling']
                assert report['model_artifact_sha256']==artifact['sha256']
    test_log=OUT/'unit_tests.log'
    with open(test_log,'w',encoding='utf-8') as stream:
        subprocess.run([training_python(),'-m','unittest','tests.test_experiments','tests.test_stage4','-v'],
                       cwd=ROOT,stdout=stream,stderr=subprocess.STDOUT,check=True)
    log=test_log.read_text();assert '\nOK\n' in log
    plots=read(OUT/'figure_manifest.json')['files'];assert len(plots)==8
    for p in plots:assert Path(p).stat().st_size>1000
    artifacts=['experiment_plan.json','selection_lock.json','test_lock.json','test_execution_lock.json','validation_candidates.csv','metrics.csv',
        'metrics_summary.csv','training_curves.csv','training_summary.json','full_row_audits.json','checkpoint_manifest.json',
        'figure_manifest.json','export_acceptance_report.json','unit_tests.log']+[str(Path(p).relative_to(OUT)) for p in plots]
    hashes={p:sha256(OUT/p) for p in artifacts}
    source_paths=list((ROOT/'experiments').glob('*.py'))+list((ROOT/'experiments').glob('*.cu'))+[ROOT/'tests/test_stage4.py']
    source_hashes={str(p.relative_to(ROOT)):sha256(p) for p in sorted(source_paths)}
    report={'status':'STAGE_COMPLETE','stage':4,'passed_items':7,'total_items':7,'completed_at_utc':now(),
        'acceptance_items':{'validation_only_configuration_selection':True,'full_train_three_seed_neural_runs':True,
            'same_full_test_all_four_models':True,'independent_full_row_metric_audits':True,
            'tgn_actual_timestamps_and_causal_train_memory':True,'real_curves_and_mean_sample_std':True,
            'frozen_checkpoints_tests_and_exported_artifacts':True},
        'seeds':SEEDS,'unique_evaluated_test_runs':10,'reported_model_seed_combinations':12,
        'popularity_note':'One deterministic fit and evaluation per split, explicitly reused for 3 reported seeds.',
        'train_events':plan['train_events'],'validation_events':plan['validation_events'],'test_events':plan['test_events'],
        'selected':read(OUT/'selection_lock.json')['selected'],'stage3_sha256':plan['stage3_sha256'],
        'artifacts_sha256':hashes,'source_sha256':source_hashes,
        'limitations':['Custom TGN variant, not official-paper reproduction.','Three seeds give descriptive statistics, not a significance claim.',
            'Inherited TGN seed 20261118 includes eager/fused-Adam backend transitions; new seeds use CUDA Graph throughout. Update parity was checked within float32 tolerance; whole optimization trajectories are not claimed bitwise identical. Backend histories are exported.',
            'Event-level metrics retain repeated items, all behaviors and cold targets; not directly comparable to purchase-only or sampled-negative protocols.',
            'TGN memory remains frozen after Train; temporal scores still change at each query timestamp.']}
    write(report,OUT/'stage_completion_report.json')
    alltest=summary[(summary.split=='test')&(summary.group=='all')]
    lines=['# Giai đoạn 4 đã nghiệm thu — 7/7','',f'Train: {plan["train_events"]:,}; Validation: {plan["validation_events"]:,}; Test: {plan["test_events"]:,}.',
        '', 'Ba seed: '+', '.join(map(str,SEEDS))+'. Popularity dùng một kết quả xác định từ Train, có ghi rõ việc dùng chung.',
        '', '| Mô hình | Recall@20 mean ± SD | NDCG@20 mean ± SD |','|---|---:|---:|']
    for _,r in alltest.iterrows():lines.append(f'| {r.model} | {r.recall_at_20_mean:.8f} ± {r.recall_at_20_std:.8f} | {r.ndcg_at_20_mean:.8f} ± {r.ndcg_at_20_std:.8f} |')
    lines+=['','TGN tính điểm theo từng timestamp; chỉ đóng băng memory cuối Train. Không lấy Test để chọn cấu hình.',
        '','Notebook: 12_Stage04_Experiments_Evaluation.ipynb. Mỗi cell có mô tả và hiện vật đối chiếu.',
        '','Các giới hạn: mô hình TGN tùy biến; 3 seed chỉ cung cấp thống kê mô tả; xem protocol trong experiment_plan.json.']
    (OUT/'STAGE04_COMPLETION.md').write_text('\n'.join(lines)+'\n',encoding='utf-8')
    with zipfile.ZipFile(OUT/'stage04_results_bundle.zip','w',zipfile.ZIP_DEFLATED) as archive:
        for name in artifacts+['stage_completion_report.json','STAGE04_COMPLETION.md']:archive.write(OUT/name,name)
    state_path=ROOT/'.local/current_stage_state.json';state=read(state_path)
    state.update(current_stage=4,stage4_complete=True,active_notebook='12_Stage04_Experiments_Evaluation.ipynb',
        next_gate='Stage 4 accepted. Stage 5 report/slides/demo may begin using actual results; report metadata pending.',updated_at=time.time())
    state['remaining_phases']['4']='COMPLETE: full three-seed experiments, full Test and independent acceptance.'
    write(state,state_path)
    return report
