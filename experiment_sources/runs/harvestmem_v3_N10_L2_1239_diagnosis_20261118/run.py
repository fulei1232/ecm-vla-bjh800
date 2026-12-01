import concurrent.futures,json,os,subprocess,time,traceback
from pathlib import Path
out=Path(__file__).resolve().parent;source=out.parent/'harvestmem_v3_N10_L2_907_quota_20261118'
sim='/media/fulei/fuleivla/robomme_benchmark/.venv/bin/python'
jax='/media/fulei/fuleivla/adaptive_evidence_acquisition_20261009/vendor/robomme_policy_learning/.venv/bin/python'
def status(phase,**kw):(out/'status.json').write_text(json.dumps(dict(phase=phase,time=time.time(),**kw)))
def job(args):
    exe,gpu,name,file,*rest=args
    env=dict(os.environ,PYTHONPATH=str(source/'scripts'),CUDA_VISIBLE_DEVICES=str(gpu),XLA_PYTHON_CLIENT_MEM_FRACTION='.65',OMP_NUM_THREADS='2')
    with (out/f'{name}.log').open('w') as f:
        code=subprocess.run([exe,'-u',str(out/file),*rest],env=env,cwd='/media/fulei/fuleivla/acm_vla/vendor/robomme_policy_learning',stdout=f,stderr=subprocess.STDOUT).returncode
    assert code==0,(name,code)
def batch(items):
    with concurrent.futures.ThreadPoolExecutor(4) as pool:list(pool.map(job,items))
try:
    if not (out/'protocol.json').exists():subprocess.run(['python3',str(out/'register.py')],check=True)
    p=json.loads((out/'protocol.json').read_text());cases=p['cases']
    status('capture');batch([(sim,i%4,'capture_'+c['id'],'branch.py',c['id']) for i,c in enumerate(cases) if not (out/c['id']/'capture.json').exists()])
    status('prediction');batch([(jax,g,'predict_'+a,'predict.py',a) for a,g in [('control',0),('rebalanced',3)] if not (out/f'prediction_{a}.json').exists()])
    records={a:json.loads((out/f'prediction_{a}.json').read_text()) for a in ('control','rebalanced')};predictions={}
    for c in cases:
        if c['offset']%16:continue
        a,b=[records[k][c['id']] for k in ('control','rebalanced')]
        assert a['view_sha']==b['view_sha'] and a['input_sha']==b['input_sha'] and a['noise_sha']==b['noise_sha']
        reproduction=records[c['arm']][c['id']]['reproduction_max_abs']
        assert reproduction is not None and reproduction>=0
        # Keep recomputed comparisons separate from exact archived-action causal tests.
        predictions[c['id']]=dict(view_sha=a['view_sha'],input_sha=a['input_sha'],noise_sha=a['noise_sha'],reproduction_max_abs=reproduction,reproduced_within_1e_5=reproduction<1e-5,commands={arm:records[arm][c['id']]['commands'] for arm in records})
    (out/'predictions.json').write_text(json.dumps(predictions))
    status('branches');batch([(sim,i%4,'branch_'+c['id'],'branch.py',c['id'],'compare') for i,c in enumerate(cases) if not (out/c['id']/'branches.json').exists()])
    status('complete',no_training=True,holdout_diagnostic_only=True)
except BaseException:
    status('error',error=traceback.format_exc());raise
