import os,sys,json,time,subprocess,concurrent.futures
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent/'scripts'))
from common import *

spec=json.loads((RUN/'protocol.json').read_text())
jax=ROOT.parent/'adaptive_evidence_acquisition_20261009/vendor/robomme_policy_learning/.venv/bin/python'
sim=ROOT.parent/'robomme_benchmark/.venv/bin/python'
history=[]
def status(phase,**kwargs):write_json(RUN/'pipeline_status.json',dict(phase=phase,time=time.time(),history=history,**kwargs))
def job(exe,path,args,name,gpu='0',evaldir=None):
    env=dict(os.environ,CUDA_VISIBLE_DEVICES=str(gpu),OMP_NUM_THREADS='2',OPENBLAS_NUM_THREADS='1',MKL_NUM_THREADS='1',XLA_PYTHON_CLIENT_MEM_FRACTION='.75',
        PYTHONPATH=':'.join(map(str,[RUN/'scripts',ROOT/'scripts',ROOT/'scripts/harvestmem_v3',ROOT/'src',ROOT])))
    if evaldir:env['FULLSTOP_EVAL_DIR']=str(evaldir)
    with (RUN/'logs'/f'{name}.log').open('a') as log:
        result=subprocess.run([str(exe),'-u',str(path),*map(str,args)],cwd=VENDOR,env=env,stdout=log,stderr=subprocess.STDOUT)
    history.append(dict(name=name,exit=result.returncode));assert result.returncode==0,(name,result.returncode)
def evaluation(name,checkpoint,pairs,collection=False,whole=False):
    dest=RUN/'evals'/name
    if (dest/'summary.json').exists():return
    assert not dest.exists(),f'explicit recovery needed for partial evaluation {dest}'
    for sub in ('logs','cases','results'):(dest/sub).mkdir(parents=True,exist_ok=True)
    pairs=[dict(pair_id=i,**p) for i,p in enumerate(pairs)]
    write_json(dest/'protocol.json',dict(adapter=str(checkpoint),adapter_sha256=sha(checkpoint),base_hash=spec['base_hash'],pairs=pairs,seeds=sorted({p['noise_seed'] for p in pairs}),
        rest=spec['rest'],decision_spec=spec['decision_spec'],receipt_steps=2,workers=4,collection_only=collection,whole_episode=whole,memory_calibration=str(RUN/'memory/calibration.json')))
    status(name)
    job(jax,RUN/'scripts'/('full_eval_run.py' if whole else 'eval_run.py'),[],name,0,dest)
def parallel_script(script,name):
    with concurrent.futures.ThreadPoolExecutor(4) as pool:
        list(pool.map(lambda i:job(sim,RUN/'scripts'/script,['--worker',i],f'{name}_{i}',i),range(4)))
def pairs(rows,seeds,split):return [dict(row={**row,'branch_split':split},noise_seed=seed) for seed in seeds for row in rows]

try:
    status('waiting_for_teacher_collection')
    while not (RUN/'teacher_summary.json').exists():
        state=json.loads((RUN/'status.json').read_text())
        if state['phase']=='failed':raise RuntimeError(state)
        time.sleep(20)
    initial=Path(spec['initial_checkpoint']);final=RUN/'checkpoints/scale_6000.npz'
    evaluation('train_deviation_collection',initial,[dict(row={**p['row'],'branch_split':'train_collection'},noise_seed=p['noise_seed']) for p in spec['probes']],True)
    if not (RUN/'recovery_summary.json').exists():
        status('recovery_teachers');parallel_script('recover.py','recover')
        values=[json.loads(p.read_text()) for p in (RUN/'deviations').glob('*.json')]
        assert values and any(x['native_finish'] for x in values)
        write_json(RUN/'recovery_summary.json',dict(total=len(values),native40=sum(v['native_finish'] for v in values),Ns=sorted({v['row']['N'] for v in values}),selection='query16/32,actual position error>.04 or speed>.05,noheldout',rate='initial return .01rad/step;positivehold recovery .001rad/step'))
    if not (RUN/'memory/calibration.json').exists():
        status('memory_train_calibration');job(sim,RUN/'scripts/calibrate_memory.py',[],'memory_calibration',0)
    if not (RUN/'samples/audit.json').exists():
        status('prepare_training_bank');job(jax,RUN/'scripts/prepare.py',[],'prepare',0)
    if not (RUN/'results/scale_6000_training.json').exists():
        status('training_6000');write_json(RUN/'training_script_manifest.json',[dict(path=str(p),sha256=sha(p)) for p in sorted((RUN/'scripts').glob('*.py'))])
        job(jax,RUN/'scripts/train.py',[],'train_6000','0,1,2,3')
    assert sha(initial)==spec['initial_sha256']
    status('fresh_layout_prefixes')
    def fresh(entry):
        i=entry['index'];folder=RUN/'fresh'/f'layout_{i:02d}';folder.mkdir(exist_ok=True)
        if not (folder/'expert/result.json').exists():job(sim,ROOT/'scripts/harvestmem_v3/run_episode.py',['--task','count','--episode',entry['episode'],'--purpose','dev_expert','--layout-seed',entry['seed'],'--out',folder/'expert','--results-root',RUN/'fresh/expert_root'],f'fresh_expert_{i}',1+i%3)
        if not (folder/'capture.json').exists():job(sim,RUN/'scripts/fresh_capture.py',[i],f'fresh_capture_{i}',1+i%3)
    with concurrent.futures.ThreadPoolExecutor(3) as pool:list(pool.map(fresh,spec['fresh']))
    if not (RUN/'fresh/rows.json').exists():
        status('fresh_features');job(jax,RUN/'scripts/fresh_features.py',[],'fresh_features',0)
    rows=json.loads((RUN/'fresh/rows.json').read_text())['rows']
    if rows:
        evaluation('baseline_fresh',initial,pairs([r for r in rows if r['k']==r['N']-1],[7],'fresh_holdout'))
        evaluation('scale_regression',final,pairs(spec['regression'],[7,37],'regression'))
        evaluation('scale_fresh',final,pairs(rows,[7,37],'fresh_holdout'))
        status('same_side_readout');job(jax,RUN/'scripts/same_side.py',[],'same_side',0)
    chosen=[r for r in spec['fresh'] if r['within_N_index']==0]
    episodes=[]
    for source in ('oracle','memory'):
        for seed in (7,37):
            for r in chosen:
                episodes.append(dict(row={**r,'id':40000+r['index'],'branch_split':'full_task','fresh':True,'feature_root':str(RUN/'fresh'/f"layout_{r['index']:02d}"/'features')},noise_seed=seed,count_source=source))
    evaluation('full_task',final,episodes,whole=True)
    status('complete',no_extra_training=True,final_checkpoint=str(final),initial_unchanged=sha(initial)==spec['initial_sha256'])
except BaseException as e:
    status('failed',error=repr(e));raise
