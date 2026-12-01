import subprocess,time
from common import *
spec=json.loads((RUN/'protocol.json').read_text())
JAX=ROOT.parent/'adaptive_evidence_acquisition_20261009/vendor/robomme_policy_learning/.venv/bin/python'
assert json.loads((RUN/'status.json').read_text())['phase'] in ('data_complete','resume_after_infrastructure_fix')
write_json(RUN/'script_manifest.json',[dict(path=str(p),sha256=sha(p)) for p in sorted((RUN/'scripts').glob('*.py'))])
child=None;history=[]
def job(script,args,name,gpu,evaldir=None):
    global child
    env=os.environ.copy();env.update(CUDA_VISIBLE_DEVICES=gpu,OMP_NUM_THREADS='2',XLA_PYTHON_CLIENT_MEM_FRACTION='.75')
    if evaldir:env['FULLSTOP_EVAL_DIR']=str(evaldir)
    with (RUN/'logs'/f'{name}.log').open('w') as f:
        child=subprocess.Popen([str(JAX),'-u',str(RUN/'scripts'/script),*map(str,args)],cwd=VENDOR,env=env,stdout=f,stderr=subprocess.STDOUT)
        write_json(RUN/'status.json',dict(phase=name,pid=child.pid,time=time.time()))
        result=child.wait();history.append(dict(name=name,exit=result));assert result==0,(name,result)
def evaluate(arm,total,split,expanded=False):
    name=f'{arm}_{total}_{split}'+('_expanded' if expanded else '_gate');dest=RUN/'evals'/name;assert not dest.exists()
    if split=='holdout':assert json.loads((RUN/'train_pass.json').read_text())['passed']
    for sub in ['logs','cases','results']:(dest/sub).mkdir(parents=True,exist_ok=True)
    rows=[{**r,'branch_split':split} for r in spec[split] if not expanded or r['k']==9]
    seeds=spec['expanded_seeds'][2:] if expanded else spec['seeds']
    pairs=[dict(pair_id=i,row=r,noise_seed=s) for i,(s,r) in enumerate((s,r) for s in seeds for r in rows)]
    checkpoint=RUN/'checkpoints'/f'{arm}_{total}.npz'
    write_json(dest/'protocol.json',dict(adapter=str(checkpoint),adapter_sha256=sha(checkpoint),base_hash=spec['base_hash'],pairs=pairs,seeds=seeds,
        decision_spec=spec['decision_spec'],receipt_steps=2,workers=4,train_gate_pass_before_holdout=split!='holdout' or json.loads((RUN/'train_pass.json').read_text())['passed']))
    job('eval_run.py',[],name,'0',dest)
    return json.loads((dest/'summary.json').read_text())
try:
    selected=None
    for stage in spec['stages']:
        total=stage['total']
        for arm in spec['arms']:
            completed=RUN/'results'/f'{arm}_{total}_training.json'
            if completed.exists():
                prior=json.loads(completed.read_text());assert sha(RUN/'checkpoints'/f'{arm}_{total}.npz')==prior['checkpoint_sha256']
                history.append(dict(name=f'train_{arm}_{total}',exit=0,reused_after_infrastructure_fix=True))
            else:job('train.py',['--arm',arm,'--total',total],f'train_{arm}_{total}','0,1,2,3')
        metrics={arm:evaluate(arm,total,'train') for arm in spec['arms']}
        if metrics['full_coverage']['passed']:
            expanded=evaluate('full_coverage',total,'train',True)
            if expanded['passed']:
                selected=total;write_json(RUN/'train_pass.json',dict(passed=True,arm='full_coverage',total=total,time=time.time()));break
    if selected is not None:
        evaluate('full_coverage',selected,'holdout');evaluate('full_coverage',selected,'holdout',True)
    assert all(sha(x['path'])==x['sha256'] for x in json.loads((RUN/'script_manifest.json').read_text()))
    write_json(RUN/'status.json',dict(phase='complete',chosen_total=selected,history=history,time=time.time()))
except BaseException as e:
    write_json(RUN/'status.json',dict(phase='failed',error=repr(e),history=history,time=time.time()));raise
finally:
    if child and child.poll() is None:child.terminate()
