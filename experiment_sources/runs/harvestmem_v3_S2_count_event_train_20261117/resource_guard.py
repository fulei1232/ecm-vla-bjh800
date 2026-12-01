"""Only experiment-owned processes are stopped; always restore existing four-GPU occupancy."""
import argparse,datetime,json,os,signal,subprocess,time
from pathlib import Path
from settings import *
child=None
def occupants():
 ids=[]
 for p in Path('/proc').glob('[0-9]*/cmdline'):
  try:
   if b'/workspace/gpu_occupy.py' in p.read_bytes().split(b'\0'):ids.append(int(p.parent.name))
  except OSError:pass
 return ids
def stop(p):
 if p is not None and p.poll() is None:
  os.killpg(p.pid,signal.SIGTERM)
  try:p.wait(timeout=20)
  except subprocess.TimeoutExpired:os.killpg(p.pid,signal.SIGKILL);p.wait()
def main():
 global child
 p=argparse.ArgumentParser();p.add_argument('stage',choices=['prepare','train_event','evaluate_event','closed_event']);a=p.parse_args()
 def interrupted(sig,frame):raise KeyboardInterrupt(f'signal{sig}')
 for sig in [signal.SIGTERM,signal.SIGINT]:signal.signal(sig,interrupted)
 state={'stage':a.stage,'started_utc':datetime.datetime.now(datetime.timezone.utc).isoformat(),'completed':False}
 path=R/f'{a.stage}_state.json';(R/'logs').mkdir(parents=True,exist_ok=True)
 def save():path.write_text(json.dumps(state,indent=2))
 try:
  if a.stage=='closed_event':assert json.loads((R/'offline_gate.json').read_text())['passed']
  deadline=time.monotonic()+30
  while True:
   ids=occupants();host=set(subprocess.check_output(['nvidia-smi','--query-compute-apps=pid','--format=csv,noheader,nounits'],text=True).splitlines())
   if len(ids)==1 and len(host)==1:break
   if time.monotonic()>deadline:break
   time.sleep(1)
  memory=[int(x) for x in subprocess.check_output(['nvidia-smi','--query-gpu=memory.used','--format=csv,noheader,nounits'],text=True).splitlines()]
  assert len(ids)==1 and len(host)==1 and len(memory)==4 and max(memory)<1024,(ids,host,memory)
  state.update(paused_occupier_pids=ids,nvml_host_pids=list(host));save()
  for pid in ids:os.kill(pid,signal.SIGTERM)
  deadline=time.monotonic()+30
  while any(Path(f'/proc/{pid}').exists() for pid in ids):
   assert time.monotonic()<deadline,'occupier did not exit'
   time.sleep(.2)
  env=environment();env['CUDA_VISIBLE_DEVICES']='0,1,2,3'
  command=[PY,'-u',str(R/f'{a.stage}.py')]
  if a.stage.startswith('train_'):command=[PY,'-m','torch.distributed.run','--standalone','--nnodes=1','--nproc_per_node=4',str(R/f'{a.stage}.py')]
  state['command']=command;save()
  with (R/f'logs/{a.stage}.log').open('w') as log:
   child=subprocess.Popen(command,cwd=POLICY,env=env,stdout=log,stderr=subprocess.STDOUT,stdin=subprocess.DEVNULL,start_new_session=True)
   state['pid']=child.pid;save();state['returncode']=child.wait(timeout=14400)
  assert state['returncode']==0,f'{a.stage} failed; see log'
  state['completed']=True
 except BaseException as exc:state['error']=repr(exc);raise
 finally:
  stop(child)
  if state.get('paused_occupier_pids'):
   ids=occupants()
   if not ids:
    with (R/f'logs/occupy_after_{a.stage}.log').open('a') as log:
     p=subprocess.Popen(OCC,stdout=log,stderr=subprocess.STDOUT,stdin=subprocess.DEVNULL,start_new_session=True);ids=[p.pid]
   state['restored_occupier_pids']=ids
  state['ended_utc']=datetime.datetime.now(datetime.timezone.utc).isoformat();save();print(json.dumps(state),flush=True)
if __name__=='__main__':main()
