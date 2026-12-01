import hashlib,json,os,subprocess
from concurrent.futures import ThreadPoolExecutor,as_completed
from contextlib import ExitStack,contextmanager
from settings import *

@contextmanager
def occupy_unused(devices):
 with (R/'logs/partial_occupancy.log').open('a') as log:
  p=subprocess.Popen(OCC,env={**os.environ,'CUDA_VISIBLE_DEVICES':devices},stdout=log,stderr=subprocess.STDOUT)
  try:yield
  finally:
   if p.poll() is None:
    p.terminate()
    try:p.wait(timeout=15)
    except subprocess.TimeoutExpired:p.kill();p.wait()

def lane(gpu,stage):
 jobs=[(SIM,'replay_existing.py',name) for i,name in enumerate(REPLAYS) if i%4==gpu] if stage=='replay' else [(PY,'cache_features.py',str(gpu))]
 for binary,script,arg in jobs:
  dest=R/'data'/arg
  if stage=='replay' and (dest/'metadata.json').exists():continue
  with (R/f'logs/{script}_{arg}.log').open('w') as log:
   subprocess.run([binary,'-u',str(R/script),arg],cwd=POLICY,env={**environment(),'CUDA_VISIBLE_DEVICES':str(gpu)},stdout=log,stderr=subprocess.STDOUT,timeout=3600,check=True)
 return gpu

def main():
 (R/'logs').mkdir(parents=True,exist_ok=True)
 for stage in ['replay','features']:
  with ExitStack() as reservations,ThreadPoolExecutor(max_workers=4) as pool:
   fs=[pool.submit(lane,gpu,stage) for gpu in range(4)]
   for i,f in enumerate(as_completed(fs)):
    gpu=f.result()
    if i<3:reservations.enter_context(occupy_unused(str(gpu)))
 norms=[json.loads((R/f'normalization_lane{i}.json').read_text()) for i in range(4)];assert all(x==norms[0] for x in norms)
 (R/'normalization.json').write_text(json.dumps(norms[0],indent=2))
 # Reuse all previous trajectory caches read-only; only four additional old records were replayed.
 base_meta=json.loads((BASE/'dataset_manifest.json').read_text())
 for item in base_meta:
  dst=R/'data'/item['name']
  if not dst.exists():dst.symlink_to(BASE/'data'/item['name'],target_is_directory=True)
 meta=base_meta+[json.loads((R/'data'/name/'metadata.json').read_text()) for name in EPISODES]
 assert all(x['count_label_mismatches']==0 for x in meta)
 (R/'dataset_manifest.json').write_text(json.dumps(meta,indent=2))
 hashes=json.loads((OLD/'source_hashes_before_closed_loop.json').read_text());assert all(hashlib.sha256(Path(p).read_bytes()).hexdigest()==h for p,h in hashes.items())
 audits=[json.loads((R/f'feature_lane{i}_audit.json').read_text()) for i in range(4)]
 assert len({x['actor_parameter_hash'] for x in audits})==1
 assert audits[0]['actor_parameter_hash']==json.loads((BASE/'preflight.json').read_text())['actor_parameter_hash']
 assert norms[0]==json.loads((BASE/'normalization.json').read_text())
 (R/'preflight.json').write_text(json.dumps({'passed':True,'frozen_actor':str(FROZEN),'actor_parameter_hash':audits[0]['actor_parameter_hash'],
  'protected_original_files_unchanged':len(hashes),'splits':{s:[x['name'] for x in meta if x['split']==s] for s in ['train','validation','test']},
  'supervision_inputs':'Frozen observed visual features and joint/gripper state only; no oracle counts, phase, labels or actions as inputs.'},indent=2))
 print('preparation_complete',len(meta),sum(x['frames'] for x in meta),flush=True)
if __name__=='__main__':main()
