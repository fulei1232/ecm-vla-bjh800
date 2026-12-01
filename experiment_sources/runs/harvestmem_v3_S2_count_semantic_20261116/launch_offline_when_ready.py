"""One-shot continuation of the authorized bounded experiment; no scheduling or retraining."""
import datetime,hashlib,json,os,subprocess,sys,time
from pathlib import Path
R=Path(__file__).resolve().parent
deadline=time.monotonic()+7200
while True:
 state=json.loads((R/'train_state.json').read_text())
 if state.get('error'):raise RuntimeError(f'training failed; offline not launched: {state["error"]}')
 if state.get('completed') and state.get('restored_occupier_pids'):
  memory=[int(x) for x in subprocess.check_output(['nvidia-smi','--query-gpu=memory.used','--format=csv,noheader,nounits'],text=True).splitlines()]
  apps=set(subprocess.check_output(['nvidia-smi','--query-compute-apps=pid','--format=csv,noheader,nounits'],text=True).splitlines())
  if len(memory)==4 and all(400<x<1024 for x in memory) and len(apps)==1:break
 if time.monotonic()>deadline:raise TimeoutError('training/occupier readiness timeout; no offline launched')
 time.sleep(2)
paths=set(json.loads((R/'source_hashes_before.json').read_text()))
paths.update(str(p) for p in R.glob('*.py'))
paths.add(str(R/'protocol_pair_metric_clarification.json'))
(R/'source_hashes_before_offline.json').write_text(json.dumps({p:hashlib.sha256(Path(p).read_bytes()).hexdigest() for p in sorted(paths)},indent=2))
(R/'offline_launch_state.json').write_text(json.dumps({'pid':os.getpid(),'started_utc':datetime.datetime.now(datetime.timezone.utc).isoformat(),'training_completed':True,'full_occupancy_verified_before_offline':memory},indent=2))
print('Both 400-update trainings complete; full occupancy verified. Starting offline guard.',flush=True)
os.execv(sys.executable,[sys.executable,'-u',str(R/'gpu_guard.py'),'--stage','offline'])
