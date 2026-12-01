import concurrent.futures,json,os,subprocess,sys,time,hashlib
from pathlib import Path
out=Path(__file__).resolve().parent;sys.path.insert(0,str(out/'scripts'))
from common import ROOT,VENDOR,RUN,write_json,sha
spec=json.loads((RUN/'protocol.json').read_text());jax=ROOT.parent/'adaptive_evidence_acquisition_20261009/vendor/robomme_policy_learning/.venv/bin/python';sim=ROOT.parent/'robomme_benchmark/.venv/bin/python'
history=[]
def status(phase,**kw):write_json(RUN/'post_status.json',dict(phase=phase,time=time.time(),history=history,**kw))
def job(exe,script,args,name,gpu,evaldir=None):
    env=dict(os.environ,CUDA_VISIBLE_DEVICES=str(gpu),OMP_NUM_THREADS='2',OPENBLAS_NUM_THREADS='1',MKL_NUM_THREADS='1',XLA_PYTHON_CLIENT_MEM_FRACTION='.75',
        PYTHONPATH=':'.join(map(str,[RUN/'scripts',ROOT/'scripts',ROOT/'src',ROOT])))
    if evaldir:env['FULLSTOP_EVAL_DIR']=str(evaldir)
    with (RUN/'logs'/f'{name}.log').open('w') as log:
        code=subprocess.run([str(exe),'-u',str(script),*map(str,args)],cwd=VENDOR,env=env,stdout=log,stderr=subprocess.STDOUT).returncode
    history.append(dict(name=name,exit=code));assert code==0,(name,code)
def evaluate(arm,split,rows,seeds,fresh=False):
    name=f'{arm}_400_{split}';dest=RUN/'evals'/name
    if (dest/'summary.json').exists():return
    assert not dest.exists()
    for sub in ['logs','cases','results']:(dest/sub).mkdir(parents=True,exist_ok=True)
    rows=[{**r,'branch_split':split} for r in rows]
    pairs=[dict(pair_id=i,row=r,noise_seed=s) for i,(s,r) in enumerate((s,r) for s in seeds for r in rows)]
    checkpoint=RUN/'checkpoints'/f'{arm}_400.npz'
    write_json(dest/'protocol.json',dict(adapter=str(checkpoint),adapter_sha256=sha(checkpoint),base_hash=spec['base_hash'],pairs=pairs,seeds=seeds,arm=arm,rest=spec['rest'],decision_spec=spec['decision_spec'],receipt_steps=2,workers=4,train_gate_pass_before_holdout=True))
    status(name,qualified=qualified)
    job(jax,RUN/('fresh_scripts' if fresh else 'scripts')/'eval_run.py',[],name,0,dest)
try:
    status('waiting_for_train_gate')
    while True:
        s=json.loads((RUN/'status.json').read_text())
        if s['phase']=='failed':raise RuntimeError(s)
        if s['phase']=='gate_complete':break
        time.sleep(30)
    qualified=json.loads((RUN/'train_pass.json').read_text())['qualified']
    manifest=[dict(path=str(p),sha256=sha(p)) for p in sorted((RUN/'fresh_scripts').glob('*.py'))]+[dict(path=str(Path(__file__)),sha256=sha(__file__))]
    write_json(RUN/'post_script_manifest.json',manifest)
    if qualified:
        for arm in qualified:evaluate(arm,'train_expanded',spec['train'],spec['expanded_seeds'])
        status('fresh_expert_prefixes',qualified=qualified)
        job(sim,RUN/'fresh_scripts/choose_layouts.py',[],'fresh_selection',1)
        selected=json.loads((RUN/'fresh/selection.json').read_text())['rows']
        def generate(entry):
            i=entry['index'];folder=RUN/'fresh'/f'layout_{i}';folder.mkdir(exist_ok=True)
            if not (folder/'expert/result.json').exists():
                job(sim,ROOT/'scripts/harvestmem_v3/run_episode.py',['--task','count','--episode',entry['episode'],'--purpose','dev_expert','--layout-seed',entry['seed'],'--out',folder/'expert','--results-root',RUN/'fresh/expert_root'],f'fresh_expert_{i}',1+i%3)
            if not (folder/'capture.json').exists():job(sim,RUN/'fresh_scripts/capture.py',[i],f'fresh_capture_{i}',1+i%3)
        with concurrent.futures.ThreadPoolExecutor(3) as pool:list(pool.map(generate,selected))
        job(jax,RUN/'fresh_scripts/features.py',[],'fresh_features',0)
        rows=json.loads((RUN/'fresh/rows.json').read_text())['rows']
        if rows:
            for arm in qualified:evaluate(arm,'fresh_holdout',rows,spec['fresh_holdout']['noise_seeds'],True)
        else:status('fresh_no_executable_anchors',qualified=qualified)
    assert all(sha(x['path'])==x['sha256'] for x in manifest)
    assert all(sha(x['path'])==x['sha256'] for x in json.loads((RUN/'script_manifest.json').read_text()))
    status('complete',qualified=qualified,no_extra_training=True)
except BaseException as e:status('failed',error=repr(e));raise
