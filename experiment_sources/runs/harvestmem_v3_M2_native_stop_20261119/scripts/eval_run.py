import argparse,subprocess,time
from multiprocessing.connection import Client
from common import *
spec=json.loads((RUN/'protocol.json').read_text())
JAX=ROOT.parent/'adaptive_evidence_acquisition_20261009/vendor/robomme_policy_learning/.venv/bin/python'
SIM=ROOT.parent/'robomme_benchmark/.venv/bin/python'
children=[];handles=[];server=None
def launch(script,args,gpu,sim=False,name=None):
    f=(RUN/'logs'/f'{name or script}.log').open('w');handles.append(f)
    env=os.environ.copy();env.update(CUDA_VISIBLE_DEVICES=gpu,OMP_NUM_THREADS='2',XLA_PYTHON_CLIENT_MEM_FRACTION='.70')
    p=subprocess.Popen([str(SIM if sim else JAX),'-u',str(EXPERIMENT/'scripts'/script),*map(str,args)],cwd=VENDOR,env=env,stdout=f,stderr=subprocess.STDOUT);children.append(p);return p
def finish():
    if server and server.poll() is None and SOCKET.exists():
        with Client(str(SOCKET),family='AF_UNIX',authkey=b'n10-frozen-closedloop') as c:
            c.send(dict(op='finish'));reply=c.recv();assert reply['ok'],reply
        assert server.wait(timeout=90)==0
try:
    server=launch('serve.py',[],'0');write_json(RUN/'status.json',dict(phase='server_start',pid=server.pid,time=time.time()))
    while not (RUN/'server_ready.json').exists():
        assert server.poll() is None;time.sleep(2)
    workers=[launch('rollout.py',['--worker',i],str(1+i%3),True,f'worker{i}') for i in range(4)]
    write_json(RUN/'status.json',dict(phase='evaluate',server=server.pid,workers=[p.pid for p in workers],time=time.time()))
    while any(p.poll() is None for p in workers):
        assert all(p.poll() in (None,0) for p in workers) and server.poll() is None;time.sleep(2)
    assert all(p.returncode==0 for p in workers)
    results=[json.loads(p.read_text()) for p in sorted((RUN/'results').glob('pair_*.json'))]
    assert len(results)==len(spec['pairs']) and all(p['exact_anchor'] for p in results)
    perseed=[]
    if not spec.get('collection_only'):
        for seed in spec['seeds']:
            selected=[p for p in results if p['stop_result']['noise_seed']==seed]
            perseed.append(dict(seed=seed,pairs=len(selected),boundary=sum(p['continue_result']['first_signal']=='continue' and p['stop_result']['first_signal']=='stop' for p in selected),
                stop=sum(p['stop_result']['strict_success'] for p in selected),next_pick=sum(p['continue_result']['strict_success'] for p in selected if p['continue_result']['physical_k']==p['continue_result']['N']-1),
                next_pick_total=sum(p['continue_result']['physical_k']==p['continue_result']['N']-1 for p in selected),strict_pairs=sum(p['strict_success'] for p in selected)))
    finish();summary=dict(per_seed=perseed,pairs=results,adapter_sha256=spec['adapter_sha256'],time=time.time(),collection_only=spec.get('collection_only',False))
    write_json(RUN/'summary.json',summary);write_json(RUN/'status.json',dict(phase='complete',time=time.time()))
    print('EVALUATION',json.dumps(perseed),flush=True)
except BaseException as e:
    write_json(RUN/'status.json',dict(phase='failed',error=repr(e),time=time.time()));raise
finally:
    for p in children:
        if p is not server and p.poll() is None:p.terminate()
    for p in children:
        if p is not server and p.poll() is None:
            try:p.wait(timeout=20)
            except subprocess.TimeoutExpired:p.kill();p.wait()
    finish()
    for f in handles:f.close()
