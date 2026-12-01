import subprocess,time
from common import *
JAX=ROOT.parent/'adaptive_evidence_acquisition_20261009/vendor/robomme_policy_learning/.venv/bin/python'
SIM=ROOT.parent/'robomme_benchmark/.venv/bin/python'
children=[];handles=[]
def launch(script,args,gpu,sim=False):
    f=(RUN/'logs'/f'{script}_{gpu}.log').open('w');handles.append(f)
    env=os.environ.copy();env.update(CUDA_VISIBLE_DEVICES=gpu,OMP_NUM_THREADS='2',XLA_PYTHON_CLIENT_MEM_FRACTION='.70')
    p=subprocess.Popen([str(SIM if sim else JAX),'-u',str(RUN/'scripts'/script),*map(str,args)],cwd=VENDOR,env=env,stdout=f,stderr=subprocess.STDOUT);children.append(p);return p
try:
    workers=[launch('teachers.py',['--worker',i],str(i),True) for i in range(4)]
    write_json(RUN/'status.json',dict(phase='teachers',pids=[p.pid for p in workers],time=time.time()))
    assert all(p.wait()==0 for p in workers),'teacher infrastructure failure'
    proc=launch('prepare.py',[],'0');write_json(RUN/'status.json',dict(phase='prepare',pid=proc.pid,time=time.time()))
    assert proc.wait()==0,'preparation infrastructure failure'
    write_json(RUN/'status.json',dict(phase='data_complete',time=time.time()))
except BaseException as e:
    write_json(RUN/'status.json',dict(phase='data_failed',error=repr(e),time=time.time()));raise
finally:
    for p in children:
        if p.poll() is None:p.terminate()
    for f in handles:f.close()
