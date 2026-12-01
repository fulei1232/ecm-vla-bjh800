"""Four matched diagnostic workers; restore the original occupier on every exit."""
import datetime
import json
import os
from pathlib import Path
import signal
import subprocess
import time

ROOT=Path('/media/fulei/fuleivla')
RUN=ROOT/'ecm_vla/runs/harvestmem_v3_S2_count_pipeline_20261116'
TRAIN=ROOT/'adaptive_evidence_acquisition_20261009/vendor/robomme_policy_learning'
SERVE=ROOT/'acm_vla/vendor/robomme_policy_learning'
FIT=ROOT/'ecm_vla/runs/harvestmem_v3_S2_count_single_balanced_20261116/ckpt/mme_vla_suite/k0_count_balanced/399'
BASE=ROOT/'acm_vla/vendor/robomme_policy_learning/runs/harvestmem_v3_S2_20261111/k0/ckpt/mme_vla_suite/k0/11999'
children=[];logs=[]
state={'started_utc':datetime.datetime.now(datetime.timezone.utc).isoformat()}


def occupiers():
    found=[]
    for p in Path('/proc').glob('[0-9]*/cmdline'):
        try:
            if b'/workspace/gpu_occupy.py' in p.read_bytes().split(b'\0'):found.append(int(p.parent.name))
        except (FileNotFoundError,PermissionError):pass
    return found


def interrupted(signum,frame):raise KeyboardInterrupt(f'signal {signum}')


for s in (signal.SIGTERM,signal.SIGINT):signal.signal(s,interrupted)
try:
    memory=[int(x) for x in subprocess.check_output(['nvidia-smi','--query-gpu=memory.used','--format=csv,noheader,nounits'],text=True).splitlines()]
    pids=occupiers()
    assert len(memory)==4 and max(memory)<1024 and len(pids)==1,(memory,pids)
    state['paused_occupier_pids']=pids
    for pid in pids:os.kill(pid,signal.SIGTERM)
    deadline=time.monotonic()+30
    while any(Path(f'/proc/{p}').exists() for p in pids):
        if time.monotonic()>deadline:raise TimeoutError('occupier failed to exit')
        time.sleep(.25)
    jobs=[('baseline_float32',BASE,'float32',TRAIN),('fit_float32',FIT,'float32',TRAIN),
          ('fit_bfloat16',FIT,'bfloat16',TRAIN),('serve_bfloat16',FIT,'bfloat16',SERVE)]
    for gpu,(label,ckpt,dtype,repo) in enumerate(jobs):
        env={**os.environ,'CUDA_VISIBLE_DEVICES':str(gpu),'XLA_PYTHON_CLIENT_PREALLOCATE':'false',
             'OPENPI_DATA_HOME':str(ROOT/'acm_vla/cache/openpi'),'OMP_NUM_THREADS':'2','OPENBLAS_NUM_THREADS':'2',
             'PYTHONDONTWRITEBYTECODE':'1','PYTHONPATH':f'{repo}/src:{repo}/packages/openpi-client/src:{ROOT}/ecm_vla/src:{ROOT}/ecm_vla/scripts'}
        log=(RUN/'logs'/f'{label}.log').open('w');logs.append(log)
        proc=subprocess.Popen([str(TRAIN/'.venv/bin/python'),'-u',str(RUN/'probe.py'),'--label',label,
            '--checkpoint',str(ckpt),'--dtype',dtype],cwd=repo,env=env,stdin=subprocess.DEVNULL,
            stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
        children.append(proc)
    state['worker_pids']=[p.pid for p in children]
    (RUN/'state.json').write_text(json.dumps(state,indent=2))
    state['returncodes']=[p.wait() for p in children]
    assert all(rc==0 for rc in state['returncodes']),state['returncodes']
    state['completed']=True
except BaseException as exc:
    state['error']=repr(exc)
    raise
finally:
    for p in children:
        if p.poll() is None:
            os.killpg(p.pid,signal.SIGTERM)
            try:p.wait(timeout=15)
            except subprocess.TimeoutExpired:os.killpg(p.pid,signal.SIGKILL);p.wait()
    for f in logs:f.close()
    if state.get('paused_occupier_pids'):
        existing=occupiers()
        if not existing:
            with (RUN/'logs/restored_occupy.log').open('w') as log:
                p=subprocess.Popen(['/root/SpatialMemoryVLA/.venv/bin/python','-u','/workspace/gpu_occupy.py'],
                    stdout=log,stderr=subprocess.STDOUT,stdin=subprocess.DEVNULL,start_new_session=True)
            existing=[p.pid]
        state['restored_occupier_pids']=existing
    state['ended_utc']=datetime.datetime.now(datetime.timezone.utc).isoformat()
    (RUN/'state.json').write_text(json.dumps(state,indent=2))
    print(json.dumps(state),flush=True)
