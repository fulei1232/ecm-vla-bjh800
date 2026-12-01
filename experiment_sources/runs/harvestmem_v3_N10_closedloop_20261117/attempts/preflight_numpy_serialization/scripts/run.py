"""Freeze protocol, verify one complete pair, then execute the remaining pairs."""
import subprocess,time
from multiprocessing.connection import Client
from common import *
spec=json.loads((RUN/'protocol.json').read_text())
JAX=ROOT.parent/'adaptive_evidence_acquisition_20261009/vendor/robomme_policy_learning/.venv/bin/python'
SIM=ROOT.parent/'robomme_benchmark/.venv/bin/python'
children=[];handles=[];server=None
def launch(script,args=(),gpu='0',sim=False,name=None):
    name=name or script.removesuffix('.py')
    f=(RUN/'logs'/f'{name}.log').open('w');handles.append(f)
    env=os.environ.copy();env.update(CUDA_VISIBLE_DEVICES=gpu,OMP_NUM_THREADS='2',XLA_PYTHON_CLIENT_MEM_FRACTION='.70')
    p=subprocess.Popen([str(SIM if sim else JAX),'-u',str(RUN/'scripts'/script),*map(str,args)],cwd=VENDOR,env=env,stdout=f,stderr=subprocess.STDOUT)
    children.append(p);return p
def finish_server():
    if server is not None and server.poll() is None and (RUN/'rpc.sock').exists():
        with Client(str(RUN/'rpc.sock'),family='AF_UNIX',authkey=b'n10-frozen-closedloop') as c:
            c.send(dict(op='finish'));reply=c.recv();assert reply['ok'],reply
        assert server.wait(timeout=90)==0
try:
    write_json(RUN/'preflight_script_manifest.json',[dict(path=str(p),sha256=sha(p)) for p in sorted((RUN/'scripts').glob('*.py'))])
    server=launch('serve.py')
    write_json(RUN/'status.json',dict(phase='server_start',server_pid=server.pid,started=time.time()))
    while not (RUN/'server_ready.json').exists():
        assert server.poll() is None,'server exited before ready';time.sleep(2)
    smoke=launch('rollout.py',['--worker',0,'--only-pair',2],gpu='1',sim=True,name='preflight_pair2')
    write_json(RUN/'status.json',dict(phase='preflight_pair2',server_pid=server.pid,worker_pid=smoke.pid))
    assert smoke.wait()==0,'paired infrastructure preflight failed'
    # Behavior failures are retained, not grounds to change a frozen protocol/model.
    manifest=[dict(path=str(p),sha256=sha(p)) for p in sorted((RUN/'scripts').glob('*.py'))]
    assert manifest==json.loads((RUN/'preflight_script_manifest.json').read_text())
    write_json(RUN/'script_manifest.json',manifest)
    workers=[launch('rollout.py',['--worker',i],gpu=str(1+i%3),sim=True,name=f'worker_{i}') for i in range(spec['workers'])]
    write_json(RUN/'status.json',dict(phase='closedloop',server_pid=server.pid,workers=[p.pid for p in workers],started=time.time()))
    while any(p.poll() is None for p in workers):
        assert all(p.poll() in (None,0) for p in workers),'worker failed'
        assert server.poll() is None,'server exited during evaluation';time.sleep(3)
    assert all(p.returncode==0 for p in workers)
    assert len(list((RUN/'results').glob('pair_*.json')))==60
    finish_server()
    write_json(RUN/'status.json',dict(phase='complete',completed=time.time()))
except BaseException as e:
    write_json(RUN/'status.json',dict(phase='failed',error=repr(e),time=time.time()))
    raise
finally:
    for p in children:
        if p is not server and p.poll() is None:p.terminate()
    for p in children:
        if p is not server and p.poll() is None:
            try:p.wait(timeout=20)
            except subprocess.TimeoutExpired:p.kill();p.wait()
    finish_server()
    for f in handles:f.close()
