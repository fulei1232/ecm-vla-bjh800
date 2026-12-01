"""Run the bounded fit and validation; always restore the pre-existing A100 occupier."""
import datetime
import json
import os
from pathlib import Path
import signal
import subprocess
import time

ROOT=Path('/media/fulei/fuleivla/ecm_vla')
RUN=ROOT/'runs/harvestmem_v3_S2_count_stop_20261116'
POLICY=ROOT.parent/'adaptive_evidence_acquisition_20261009/vendor/robomme_policy_learning'
PY=str(POLICY/'.venv/bin/python')
child=None


def stop_process(proc):
    if proc is not None and proc.poll() is None:
        os.killpg(proc.pid,signal.SIGTERM)
        try:proc.wait(timeout=15)
        except subprocess.TimeoutExpired:
            os.killpg(proc.pid,signal.SIGKILL);proc.wait()


def interrupted(signum, frame):
    raise KeyboardInterrupt(f'signal {signum}')


for sig in (signal.SIGTERM,signal.SIGINT):signal.signal(sig,interrupted)
(RUN/'logs').mkdir(exist_ok=True)
state={'started_utc':datetime.datetime.now(datetime.timezone.utc).isoformat(),'training_returncode':None,'validation_returncode':None}
try:
    gpu_names=subprocess.check_output(['nvidia-smi','--query-gpu=name','--format=csv,noheader'],text=True).splitlines()
    assert len(gpu_names)==4 and all('A100' in name for name in gpu_names),gpu_names
    apps=subprocess.check_output(['nvidia-smi','--query-compute-apps=pid','--format=csv,noheader,nounits'],text=True).splitlines()
    # NVML reports host PIDs; /proc here uses the container PID namespace.
    host_pids=sorted({int(p.strip()) for p in apps if p.strip().isdigit()})
    pids=[]
    for p in Path('/proc').glob('[0-9]*/cmdline'):
        try:
            if b'/workspace/gpu_occupy.py' in p.read_bytes().split(b'\0'):pids.append(int(p.parent.name))
        except (FileNotFoundError,PermissionError):pass
    memory=[int(x.strip()) for x in subprocess.check_output(['nvidia-smi','--query-gpu=memory.used','--format=csv,noheader,nounits'],text=True).splitlines()]
    assert len(pids)==1 and len(host_pids)==1 and max(memory)<1024, (pids,host_pids,memory)
    state['nvml_host_pids']=host_pids
    state['paused_occupier_pids']=pids
    for pid in pids:os.kill(pid,signal.SIGTERM)
    deadline=time.monotonic()+30
    while any(Path(f'/proc/{p}').exists() for p in pids):
        if time.monotonic()>deadline:raise TimeoutError('occupier did not exit')
        time.sleep(.25)
    env={**os.environ,'CUDA_VISIBLE_DEVICES':'0,1,2,3','XLA_PYTHON_CLIENT_MEM_FRACTION':'0.90',
         'OPENPI_DATA_HOME':str(ROOT.parent/'acm_vla/cache/openpi'),'WANDB_MODE':'disabled',
         'PYTHONDONTWRITEBYTECODE':'1','OMP_NUM_THREADS':'2','OPENBLAS_NUM_THREADS':'2',
         'PYTHONPATH':f'{POLICY}/src:{POLICY}/packages/openpi-client/src:{ROOT}/src:{ROOT}/scripts'}
    with (RUN/'logs/before.log').open('w') as log:
        child=subprocess.Popen(['python3','-u',str(RUN/'validate.py'),'--stage','before'],stdout=log,stderr=subprocess.STDOUT,
                               stdin=subprocess.DEVNULL,start_new_session=True)
        state['before_pid']=child.pid
        (RUN/'fit_state.json').write_text(json.dumps(state,indent=2))
        state['before_returncode']=child.wait(timeout=2400)
    if state['before_returncode']:raise RuntimeError('before validation failed')
    with (RUN/'logs/train.log').open('w') as log:
        child=subprocess.Popen([PY,'-u',str(ROOT/'scripts/finetune_event_keyframes.py'),'--spec',str(RUN/'spec.json')],
            cwd=POLICY,env=env,stdout=log,stderr=subprocess.STDOUT,stdin=subprocess.DEVNULL,start_new_session=True)
        state['training_pid']=child.pid
        (RUN/'fit_state.json').write_text(json.dumps(state,indent=2))
        state['training_returncode']=child.wait(timeout=3600)
    if state['training_returncode']:raise RuntimeError('training failed; inspect train.log')
    with (RUN/'logs/validation.log').open('w') as log:
        child=subprocess.Popen(['python3','-u',str(RUN/'validate.py'),'--stage','after'],stdout=log,stderr=subprocess.STDOUT,
            stdin=subprocess.DEVNULL,start_new_session=True)
        state['validation_pid']=child.pid
        (RUN/'fit_state.json').write_text(json.dumps(state,indent=2))
        state['validation_returncode']=child.wait(timeout=3600)
    if state['validation_returncode']:raise RuntimeError('validation failed; inspect validation.log')
    state['completed']=True
except BaseException as exc:
    state['error']=repr(exc)
    raise
finally:
    stop_process(child)
    # Only restart the occupier if this run actually paused it.
    if state.get('paused_occupier_pids'):
        existing=[]
        for p in Path('/proc').glob('[0-9]*/cmdline'):
            try:
                if b'/workspace/gpu_occupy.py' in p.read_bytes().split(b'\0'):existing.append(int(p.parent.name))
            except (FileNotFoundError,PermissionError):pass
        if not existing:
            with (RUN/'logs/restored_occupy.log').open('w') as log:
                proc=subprocess.Popen(['/root/SpatialMemoryVLA/.venv/bin/python','-u','/workspace/gpu_occupy.py'],
                    stdout=log,stderr=subprocess.STDOUT,stdin=subprocess.DEVNULL,start_new_session=True)
                existing=[proc.pid]
        state['restored_occupier_pids']=existing
    state['ended_utc']=datetime.datetime.now(datetime.timezone.utc).isoformat()
    (RUN/'fit_state.json').write_text(json.dumps(state,indent=2))
    print(json.dumps(state),flush=True)
