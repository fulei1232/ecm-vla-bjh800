"""Finite target-route experiment with a single predeclared marker fallback."""
import concurrent.futures
import os
from pathlib import Path
import subprocess
import sys
import time
import traceback
sys.path.insert(0,str(Path(__file__).resolve().parent/'scripts'))
from common import *

spec = json.loads((RUN/'protocol.json').read_text())
children = []
history = []


def status(phase, **extra):
    write_json(RUN/'pipeline_status.json',dict(phase=phase,pid=os.getpid(),time=time.time(),history=history,**extra))


def launch(script,name,args=(),gpu='0',sim=False):
    env = dict(os.environ,CUDA_VISIBLE_DEVICES=str(gpu),OMP_NUM_THREADS='2',OPENBLAS_NUM_THREADS='1',
        MKL_NUM_THREADS='1',XLA_PYTHON_CLIENT_MEM_FRACTION='.75',
        PYTHONPATH=':'.join(map(str,[RUN/'scripts',ROOT/'scripts',ROOT/'scripts/harvestmem_v3',ROOT/'src',ROOT])))
    with (RUN/'logs'/f'{name}.log').open('a') as f:
        p = subprocess.Popen([str(SIM if sim else JAX),'-u',str(RUN/'scripts'/script),*map(str,args)],
            cwd=VENDOR,env=env,stdout=f,stderr=subprocess.STDOUT)
    children.append(p)
    write_json(RUN/'logs'/f'{name}_process.json',dict(pid=p.pid,start=time.time(),args=args))
    return p


def wait(p,name):
    code = p.wait()
    history.append(dict(name=name,exit=code))
    if code:
        raise RuntimeError(f'{name} exited {code}; see logs/{name}.log')


def job(script,name,args=(),gpu='0',sim=False):
    wait(launch(script,name,args,gpu,sim),name)


def workers(script,name,args=()):
    processes = [launch(script,f'{name}_{i}',[*args,'--worker',i,'--workers',4],str(1+i%3),True) for i in range(4)]
    while any(p.poll() is None for p in processes):
        if any(p.poll() not in (None,0) for p in processes):
            raise RuntimeError(f'{name} worker failed; see worker logs')
        time.sleep(2)
    for i,p in enumerate(processes):
        wait(p,f'{name}_{i}')


def evaluate(mode):
    from report import check_one,check_two
    dest = RUN/'evals'/mode
    if (dest/'check2.json').exists():
        return json.loads((dest/'check1.json').read_text()), json.loads((dest/'check2.json').read_text())
    dest.mkdir(parents=True,exist_ok=True)
    ready = dest/'server_ready.json'
    ready.unlink(missing_ok=True)
    server = launch('serve.py',f'{mode}_server',['--mode',mode,'--dest',mode])
    try:
        started = time.monotonic()
        while not ready.exists():
            if server.poll() is not None or time.monotonic()-started>1200:
                raise RuntimeError('Model server failed to start')
            time.sleep(2)
        status(f'{mode}_check1')
        workers('evaluate.py',f'{mode}_probe',['--mode',mode,'--stage','probe','--dest',mode])
        first = check_one(mode)
        # Inconclusive early motion is never presented as a target-grounding failure.
        second = None
        if first['passed']:
            status(f'{mode}_check2',check1=first['rate'])
            workers('evaluate.py',f'{mode}_closed',['--mode',mode,'--stage','closed','--dest',mode])
            second = check_two(mode)
        return first,second
    finally:
        if server.poll() is None and socket_path(mode).exists():
            rpc(mode,op='finish')
            server.wait(timeout=180)


try:
    from report import final_report
    status('self_check')
    job('self_check.py','self_check',sim=True)
    write_json(RUN/'script_manifest.json',[dict(path=str(p),sha256=sha(p)) for p in
        [Path(__file__),*sorted((RUN/'scripts').glob('*.py'))]])
    status('teacher_collection',planned=len(spec['training']))
    workers('collect.py','collect')
    teachers = [json.loads((RUN/'teachers'/f"case_{r['id']:05d}.json").read_text()) for r in spec['training']]
    coverage = []
    for layout,n in enumerate(spec['slots']):
        for number in range(1,n+1):
            rows = [r for r in teachers if r['row']['layout']==layout and r['row']['number']==number]
            coverage.append(dict(layout=layout,number=number,attempts=len(rows),usable=sum(r['usable'] for r in rows),
                failures=[dict(id=r['row']['id'],reason=r['teacher_failure']) for r in rows if not r['usable']]))
    write_json(RUN/'teacher_summary.json',dict(total=len(teachers),usable=sum(r['usable'] for r in teachers),per_slot=coverage))
    # shortcut: 50 scheduled demonstrations, no success-conditioned replacement; sparse cells require a data fix before a route verdict.
    if any(r['usable']<40 for r in coverage):
        raise RuntimeError('Fewer than 40 usable teachers in a fruit slot; do not conclude VLA failure from missing coverage')
    status('teacher_first16')
    workers('collect.py','teacher_probe',['--probe'])
    for mode in ('number','marker'):
        if not (RUN/'samples'/f'{mode}.json').exists():
            status(f'{mode}_preparing')
            job('prepare.py',f'{mode}_prepare',['--mode',mode])
        if not (RUN/'checkpoints'/f'{mode}.json').exists():
            status(f'{mode}_training',updates=spec['updates'])
            job('train.py',f'{mode}_train',['--mode',mode],gpu='0,1,2,3')
        if mode=='marker':
            a,b=[json.loads((RUN/'checkpoints'/f'{m}.json').read_text()) for m in ('number','marker')]
            assert a['order_sha256']==b['order_sha256'] and a['updates']==b['updates']==spec['updates']
        first,second = evaluate(mode)
        if mode=='number' and first['verdict']=='fail':
            status('switching_to_marker',number_check1=first['rate'])
            continue
        result = final_report(mode,first,second)
        status('complete',route=result['route'],mode=mode)
        break
except BaseException as exc:
    status('failed',error=repr(exc),traceback=traceback.format_exc())
    raise
finally:
    for p in children:
        if p.poll() is None:
            p.terminate()
    for p in children:
        if p.poll() is None:
            try:
                p.wait(timeout=20)
            except subprocess.TimeoutExpired:
                p.kill()
                p.wait()
