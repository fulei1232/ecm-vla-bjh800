"""Bounded read-only diagnostics; restore the existing GPU occupier in all exit paths."""
import datetime,json,os,signal,subprocess,time
from concurrent.futures import ThreadPoolExecutor,as_completed
from pathlib import Path
from contextlib import ExitStack

R=Path(__file__).resolve().parent;ROOT=R.parents[1]
OLD=ROOT/'runs/harvestmem_v3_S2_count_semantic_20261116'
POLICY=ROOT.parent/'acm_vla/vendor/robomme_policy_learning'
PY=str(ROOT.parent/'adaptive_evidence_acquisition_20261009/vendor/robomme_policy_learning/.venv/bin/python')
SIM=str(ROOT.parent/'robomme_benchmark/.venv/bin/python')
OCC=['/root/SpatialMemoryVLA/.venv/bin/python','-u','/workspace/gpu_occupy.py']
state={'started_utc':datetime.datetime.now(datetime.timezone.utc).isoformat(),'training_allowed':False,'completed':False}
children=[];partial=[];paused=[]
(R/'logs').mkdir(exist_ok=True,parents=True)
env={**os.environ,'XLA_PYTHON_CLIENT_PREALLOCATE':'false','OPENPI_DATA_HOME':str(ROOT.parent/'acm_vla/cache/openpi'),
     'PYTHONDONTWRITEBYTECODE':'1','OMP_NUM_THREADS':'2','OPENBLAS_NUM_THREADS':'2',
     'VK_ICD_FILENAMES':'/etc/vulkan/icd.d/nvidia_icd.json',
     'PYTHONPATH':f'{R}:{OLD}:{POLICY}/src:{POLICY}/examples/robomme:{POLICY}/packages/openpi-client/src:{ROOT}:{ROOT}/src:{ROOT}/scripts:{ROOT}/scripts/harvestmem_v3'}
env.pop('XLA_PYTHON_CLIENT_MEM_FRACTION',None)

def occupiers():
    result=[]
    for p in Path('/proc').glob('[0-9]*/cmdline'):
        try:
            if b'/workspace/gpu_occupy.py' in p.read_bytes().split(b'\0'):result.append(int(p.parent.name))
        except (OSError,ProcessLookupError):pass
    return result

def kill(p):
    if p.poll() is None:
        os.killpg(p.pid,signal.SIGTERM)
        try:p.wait(timeout=15)
        except subprocess.TimeoutExpired:os.killpg(p.pid,signal.SIGKILL);p.wait()

def reserve(gpu):
    f=(R/f'logs/partial_occupancy_{gpu}.log').open('a')
    p=subprocess.Popen(OCC,env={**os.environ,'CUDA_VISIBLE_DEVICES':str(gpu)},stdout=f,stderr=subprocess.STDOUT,start_new_session=True)
    partial.append(p);f.close()

def job(binary,script,arg,gpu):
    with (R/f'logs/{script}_{arg}.log').open('w') as f:
        p=subprocess.Popen([binary,'-u',str(R/f'{script}.py'),arg],cwd=POLICY,env={**env,'CUDA_VISIBLE_DEVICES':str(gpu)},
                           stdin=subprocess.DEVNULL,stdout=f,stderr=subprocess.STDOUT,start_new_session=True)
        children.append(p)
        try:code=p.wait(timeout=1800)
        except BaseException:kill(p);raise
        if code:raise RuntimeError(f'{script}/{arg} exited {code}; see logs')
        return gpu

def interrupted(sig,frame):raise KeyboardInterrupt(f'signal {sig}')
for sig in [signal.SIGTERM,signal.SIGINT]:signal.signal(sig,interrupted)

try:
    apps=subprocess.check_output(['nvidia-smi','--query-compute-apps=pid','--format=csv,noheader,nounits'],text=True).splitlines()
    memory=[int(x.strip()) for x in subprocess.check_output(['nvidia-smi','--query-gpu=memory.used','--format=csv,noheader,nounits'],text=True).splitlines()]
    existing=occupiers();assert len(existing)==1 and len(set(apps))==1 and len(memory)==4 and max(memory)<1024,(existing,apps,memory)
    paused=existing
    for pid in paused:os.kill(pid,signal.SIGTERM)
    deadline=time.monotonic()+30
    while any(Path(f'/proc/{p}').exists() for p in paused):
        assert time.monotonic()<deadline,'occupier did not exit'
        time.sleep(.25)
    state.update(stage='replay_recorded_actions',paused_occupier_pids=paused)
    (R/'diagnosis_state.json').write_text(json.dumps(state,indent=2))
    with ThreadPoolExecutor(max_workers=4) as pool:
        futures=[pool.submit(job,SIM,'replay_records',case,gpu) for gpu,case in enumerate(['early37','approach87','reference87','success7'])]
        for f in as_completed(futures):f.result()
    reserve(3)
    state['stage']='fixed_weight_factor_probes';(R/'diagnosis_state.json').write_text(json.dumps(state,indent=2))
    with ThreadPoolExecutor(max_workers=3) as pool:
        futures=[pool.submit(job,PY,'probe_factors',arm,gpu) for gpu,arm in enumerate(['frozen','control','count_aux'])]
        for f in as_completed(futures):reserve(f.result())
    state.update(completed=True,stage='completed')
except BaseException as exc:
    state['error']=repr(exc);raise
finally:
    for p in children+partial:kill(p)
    if paused:
        existing=occupiers()
        if not existing:
            with (R/'logs/restored_occupancy.log').open('a') as f:
                p=subprocess.Popen(OCC,stdin=subprocess.DEVNULL,stdout=f,stderr=subprocess.STDOUT,start_new_session=True)
                existing=[p.pid]
        state['restored_occupier_pids']=existing
    state['ended_utc']=datetime.datetime.now(datetime.timezone.utc).isoformat()
    (R/'diagnosis_state.json').write_text(json.dumps(state,indent=2));print(json.dumps(state),flush=True)
