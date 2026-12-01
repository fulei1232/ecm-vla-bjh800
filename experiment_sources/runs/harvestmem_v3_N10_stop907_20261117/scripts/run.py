"""Sequential train gate; holdout is never used to choose a diagnostic arm."""
import subprocess
import time
from common import *

JAX=ROOT.parent/'adaptive_evidence_acquisition_20261009/vendor/robomme_policy_learning/.venv/bin/python'
SIM=ROOT.parent/'robomme_benchmark/.venv/bin/python'
spec=json.loads((RUN/'protocol.json').read_text())
write_json(RUN/'script_manifest.json',[{'path':str(p),'sha256':sha(p)} for p in sorted((RUN/'scripts').glob('*.py'))])
env=os.environ.copy();env['OMP_NUM_THREADS']='2';env['XLA_PYTHON_CLIENT_MEM_FRACTION']='.75'
history=[]
def run(script,args=(),sim=False):
    name=script.replace('.py','')+'_'+'_'.join(str(x) for x in args if not str(x).startswith('--'))
    path=RUN/'logs'/f'{name}.log';assert not path.exists(),path
    settings=env.copy();settings['CUDA_VISIBLE_DEVICES']='1' if sim else '0,1,2,3'
    command=[str(SIM if sim else JAX),'-u',str(RUN/'scripts'/script),*map(str,args)]
    with path.open('w') as f:
        proc=subprocess.Popen(command,cwd=VENDOR,env=settings,stdout=f,stderr=subprocess.STDOUT)
        write_json(RUN/'status.json',dict(phase=name,pid=proc.pid,started=time.time(),history=history))
        code=proc.wait()
    history.append(dict(phase=name,exit_code=code,log=str(path)))
    if code:raise RuntimeError(f'{name} failed: {path}')
def evaluate(variant):
    children=[]
    for shard in range(4):
        settings=env.copy();settings['CUDA_VISIBLE_DEVICES']=str(1+shard%3)
        path=RUN/'logs'/f'{variant}_execution_{shard}.log';assert not path.exists()
        f=path.open('w')
        proc=subprocess.Popen([str(SIM),'-u',str(RUN/'scripts/evaluate.py'),'--variant',variant,'--shard',str(shard)],cwd=VENDOR,env=settings,stdout=f,stderr=subprocess.STDOUT)
        children.append((proc,f))
    write_json(RUN/'status.json',dict(phase=variant+'_execution',pids=[p.pid for p,_ in children],started=time.time(),history=history))
    codes=[]
    for proc,f in children:codes.append(proc.wait());f.close()
    assert all(c==0 for c in codes),(variant,codes)
    run('summarize.py',['--variant',variant])
def make_holdout_teachers():
    children=[]
    for shard in range(4):
        settings=env.copy();settings['CUDA_VISIBLE_DEVICES']=str(1+shard%3)
        path=RUN/'logs'/f'teachers_holdout_{shard}.log';assert not path.exists()
        f=path.open('w')
        proc=subprocess.Popen([str(SIM),'-u',str(RUN/'scripts/teachers.py'),'--split','holdout','--shard',str(shard),'--shards','4'],cwd=VENDOR,env=settings,stdout=f,stderr=subprocess.STDOUT)
        children.append((proc,f))
    write_json(RUN/'status.json',dict(phase='teachers_holdout',pids=[p.pid for p,_ in children],history=history))
    codes=[]
    for proc,f in children:codes.append(proc.wait());f.close()
    assert all(c==0 for c in codes),codes

try:
    teachers=[json.loads((RUN/'teachers'/f"event_{r['id']:04d}.json").read_text()) for r in spec['train']]
    assert all(t['all_correct'] and t['exact_anchor'] for t in teachers)
    write_json(RUN/'teacher_train_audit.json',dict(pairs=len(teachers),examples=2*len(teachers),all_correct=True,exact_anchors=True))
    chosen=None
    for arm in spec['stages']:
        run('train.py',['--stage',arm['name']])
        if arm['name']=='paired400':evaluate('zero_train')
        evaluate(arm['name']+'_train')
        metrics=json.loads((RUN/'results'/f"{arm['name']}_train_metrics.json").read_text())
        if metrics['passed']:chosen=arm;break
    if chosen:
        make_holdout_teachers()
        run('predict_holdout.py')
        evaluate(chosen['name']+'_holdout')
    write_json(RUN/'status.json',dict(phase='complete',chosen=chosen,history=history,completed=time.time()))
except BaseException as error:
    write_json(RUN/'status.json',dict(phase='failed',error=repr(error),history=history,time=time.time()))
    raise
