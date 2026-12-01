"""Bounded subprocess jobs; restore the exact pre-existing occupancy service on every exit."""
import argparse,datetime,json,os,signal,subprocess,time
from pathlib import Path
R=Path('/media/fulei/fuleivla/ecm_vla');RUN=R/'runs/harvestmem_v3_S2_count_semantic_20261116'
TRAIN=R.parent/'adaptive_evidence_acquisition_20261009/vendor/robomme_policy_learning'
SERVE=R.parent/'acm_vla/vendor/robomme_policy_learning'
PY=str(TRAIN/'.venv/bin/python')
child=None

def now():return datetime.datetime.now(datetime.timezone.utc).isoformat()
def occupants():
 found=[]
 for p in Path('/proc').glob('[0-9]*/cmdline'):
  try:
   if b'/workspace/gpu_occupy.py' in p.read_bytes().split(b'\0'):found.append(int(p.parent.name))
  except (FileNotFoundError,PermissionError):pass
 return found

def stop(proc):
 if proc is not None and proc.poll() is None:
  os.killpg(proc.pid,signal.SIGTERM)
  try:proc.wait(timeout=20)
  except subprocess.TimeoutExpired:os.killpg(proc.pid,signal.SIGKILL);proc.wait()

def interrupted(signum,frame):raise KeyboardInterrupt(f'signal {signum}')

def main():
 global child
 p=argparse.ArgumentParser();p.add_argument('--stage',choices=['train','offline'],required=True);a=p.parse_args()
 for sig in (signal.SIGINT,signal.SIGTERM):signal.signal(sig,interrupted)
 logs=RUN/'logs';logs.mkdir(exist_ok=True);state={'stage':a.stage,'started':now(),'jobs':[]}
 statepath=RUN/f'{a.stage}_state.json'
 def save():statepath.write_text(json.dumps(state,indent=2))
 try:
  assert json.loads((RUN/'preflight.json').read_text())['count_aux']['label_input_isolation_passed']
  names=subprocess.check_output(['nvidia-smi','--query-gpu=name','--format=csv,noheader'],text=True).splitlines()
  assert len(names)==4 and all('A100' in n for n in names),names
  ids=occupants();host=set(subprocess.check_output(['nvidia-smi','--query-compute-apps=pid','--format=csv,noheader,nounits'],text=True).splitlines())
  mem=[int(x) for x in subprocess.check_output(['nvidia-smi','--query-gpu=memory.used','--format=csv,noheader,nounits'],text=True).splitlines()]
  assert len(ids)==1 and len(host)==1 and max(mem)<1024,(ids,host,mem)
  state['paused_occupier_pids']=ids;state['nvml_host_pids']=list(host);save()
  for pid in ids:os.kill(pid,signal.SIGTERM)
  deadline=time.monotonic()+30
  while any(Path(f'/proc/{pid}').exists() for pid in ids):
   if time.monotonic()>deadline:raise TimeoutError('occupier exit timeout')
   time.sleep(.2)
  env={**os.environ,'OPENPI_DATA_HOME':str(R.parent/'acm_vla/cache/openpi'),'WANDB_MODE':'disabled','PYTHONDONTWRITEBYTECODE':'1','OMP_NUM_THREADS':'2','OPENBLAS_NUM_THREADS':'2'}
  env.pop('JAX_PLATFORMS',None)
  if a.stage=='train':
   env.update(CUDA_VISIBLE_DEVICES='0,1,2,3',XLA_PYTHON_CLIENT_MEM_FRACTION='0.90',PYTHONPATH=f'{RUN}:{TRAIN}/src:{TRAIN}/packages/openpi-client/src:{R}/src:{R}/scripts')
   commands=[(arm,[PY,'-u',str(RUN/'train_entry.py'),'--spec',str(RUN/f'{arm}.json')],TRAIN,10800) for arm in ['control','count_aux']]
  else:
   env.pop('XLA_PYTHON_CLIENT_MEM_FRACTION',None)
   env.update(CUDA_VISIBLE_DEVICES='0',XLA_PYTHON_CLIENT_PREALLOCATE='false',PYTHONPATH=f'{RUN}:{SERVE}/src:{SERVE}/packages/openpi-client/src:{R}/src:{R}/scripts')
   commands=[('offline',[PY,'-u',str(RUN/'offline_evaluate.py')],SERVE,14400)]
  for name,command,cwd,timeout in commands:
   if a.stage=='train' and (RUN/f'ckpt/mme_vla_suite/{name}/399/_CHECKPOINT_METADATA').exists():
    state['jobs'].append({'name':name,'already_complete':True});continue
   record={'name':name,'command':command,'started':now()};state['jobs'].append(record);save()
   logpath=logs/f'{name}_{int(time.time())}.log';record['log']=str(logpath)
   with logpath.open('w') as log:
    child=subprocess.Popen(command,cwd=cwd,env=env,stdout=log,stderr=subprocess.STDOUT,stdin=subprocess.DEVNULL,start_new_session=True)
    record['pid']=child.pid;save();record['returncode']=child.wait(timeout=timeout)
   record['ended']=now();save()
   if record['returncode']!=0:raise RuntimeError(f'{name} failed, see {logpath}')
  state['completed']=True
 except BaseException as exc:
  state['error']=repr(exc);raise
 finally:
  stop(child)
  if state.get('paused_occupier_pids'):
   ids=occupants()
   if not ids:
    with (logs/f'occupy_after_{a.stage}.log').open('a') as log:
     proc=subprocess.Popen(['/root/SpatialMemoryVLA/.venv/bin/python','-u','/workspace/gpu_occupy.py'],stdout=log,stderr=subprocess.STDOUT,stdin=subprocess.DEVNULL,start_new_session=True);ids=[proc.pid]
   state['restored_occupier_pids']=ids
  state['ended']=now();save();print(json.dumps(state),flush=True)
if __name__=='__main__':main()
