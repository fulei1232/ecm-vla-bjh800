"""Finish fixed-precision evaluation and retain all trials, including failed diagnostics."""
import json,shutil,subprocess,time,zipfile,sys
from settings import *

def main():
 if '--package-only' not in sys.argv:
  deadline=time.monotonic()+1200
  while True:
   state=json.loads((R/'closed_count_state.json').read_text())
   if 'ended_utc' in state:break
   assert time.monotonic()<deadline,'closed loop did not finish'
   time.sleep(2)
  assert state['completed'],state
  archive=R/'diagnostic_offline_before_precision_fix';archive.mkdir(exist_ok=False)
  paths=[*R.glob('count_validation_step*.json'),*R.glob('count_test_step*.json'),R/'count_offline_gate.json',R/'selected_count.json',R/'evaluate_count_state.json',R/'logs/evaluate_count.log',R/'evaluate_count_guard.log']
  for p in paths:shutil.copy2(p,archive/p.name)
  with (R/'evaluate_count_guard.log').open('w') as log:subprocess.run(['python3','-u',str(R/'resource_guard.py'),'evaluate_count'],stdout=log,stderr=subprocess.STDOUT,check=True)
 protocol=json.loads((R/'count_training_protocol.json').read_text());protocol['online_count_inference']='Independent CPU process, FP32/TF32 disabled; actor CUDA runtime unchanged. This does not change four-A100 training.';(R/'count_training_protocol.json').write_text(json.dumps(protocol,indent=2))
 shutil.copy2(OLD/'source_hashes_before_closed_loop.json',R/'protected_original_files.json')
 for script in ['finalize.py','render_results.py','write_report.py']:subprocess.run(['python3',str(R/script)],cwd=R,check=True)
 target=R/'isolated_count_records.zip';files=[]
 for p in R.rglob('*'):
  if not p.is_file() or p==target:continue
  rel=p.relative_to(R)
  if '__pycache__' in rel.parts or 'mpl_cache' in rel.parts:continue
  if rel.parts[0]=='data' and p.name in ['raw.npz','features.npy']:continue
  if p.suffix not in ['.py','.json','.jsonl','.log','.txt','.pt','.png','.mp4','.npy','.syntax_attempt']:continue
  files.append(p)
 with zipfile.ZipFile(target,'w',compression=zipfile.ZIP_DEFLATED,compresslevel=6) as z:
  for p in sorted(files):z.write(p,p.relative_to(R))
 manifest={'completed':True,'files':len(files),'archive_bytes':target.stat().st_size,'stage_gate':json.loads((R/'count_stage_gate.json').read_text())}
 (R/'deliverables_ready.json').write_text(json.dumps(manifest,indent=2));print(json.dumps(manifest),flush=True)
if __name__=='__main__':main()
