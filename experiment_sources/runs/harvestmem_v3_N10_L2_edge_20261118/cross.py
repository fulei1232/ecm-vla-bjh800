from pathlib import Path
import json,subprocess,os,concurrent.futures
out=Path(__file__).resolve().parent;p=json.loads((out/'protocol.json').read_text());src=Path(p['l2'])
jax='/media/fulei/fuleivla/adaptive_evidence_acquisition_20261009/vendor/robomme_policy_learning/.venv/bin/python'
sim='/media/fulei/fuleivla/robomme_benchmark/.venv/bin/python'
def job(args):
    exe,gpu,name,file,*rest=args
    env=dict(os.environ,PYTHONPATH=str(src/'scripts'),CUDA_VISIBLE_DEVICES=str(gpu),XLA_PYTHON_CLIENT_MEM_FRACTION='.60',OMP_NUM_THREADS='2')
    with (out/f'{name}.log').open('w') as f:
        return subprocess.run([exe,'-u',str(out/file),*rest],env=env,cwd='/media/fulei/fuleivla/acm_vla/vendor/robomme_policy_learning',stdout=f,stderr=subprocess.STDOUT).returncode
def batch(items):
    with concurrent.futures.ThreadPoolExecutor(4) as pool:return list(pool.map(job,items))
codes=batch([(jax,g,arm,'predict.py',arm) for g,arm in [(0,'l1'),(3,'l2')]])
assert codes==[0,0],codes
records=[json.loads((out/f'prediction_{arm}.json').read_text()) for arm in ('l1','l2')]
summary={}
cases=[c for c in p['cases'] if c['cross']]
for c in cases:
    key=c['id'];a,b=(r[key] for r in records);assert a['view_sha']==b['view_sha']
    summary[key]=dict(view_sha=a['view_sha'],commands={'l1':a['commands'],'l2':b['commands']},
        reproduction_max_arm_rad=(a if c['arm']=='l1' else b)['reproduction_max_arm_rad'])
(out/'cross_predictions.json').write_text(json.dumps(summary))
codes=batch([(sim,i,'cross_'+c['id'],'branch.py',c['id'],'cross') for i,c in enumerate(cases)])
(out/'cross_status.json').write_text(json.dumps(codes));assert codes==[0]*len(cases)
