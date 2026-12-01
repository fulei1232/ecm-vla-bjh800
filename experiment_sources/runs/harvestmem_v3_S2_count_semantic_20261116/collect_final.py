"""Snapshot completed experiment records; checkpoints and source datasets stay intact on the server."""
import datetime,hashlib,json,re,zipfile
from pathlib import Path
R=Path(__file__).resolve().parent

def read(name):return json.loads((R/name).read_text())
def main():
 train=read('train_state.json');gate=read('offline_gate.json');assert train['completed']
 curves={};checkpoints={}
 for arm in ['control','count_aux']:
  job=next(x for x in train['jobs'] if x['name']==arm);assert job['returncode']==0
  curves[arm]=[]
  for step,values in re.findall(r'Step (\d+): ([^\r\n]+)',Path(job['log']).read_text()):
   row={'logged_step_index':int(step)}
   row.update({k:float(v) for k,v in (part.split('=') for part in values.split(', '))});curves[arm].append(row)
  dirs=R/f'ckpt/mme_vla_suite/{arm}';checkpoints[arm]=[str(dirs/str(i)) for i in [100,200,300,399]]
  assert all(Path(x).is_dir() for x in checkpoints[arm])
 (R/'training_curves.json').write_text(json.dumps(curves,indent=2))
 hashes=read('source_hashes_before_closed_loop.json');changes=[]
 for file,old in hashes.items():
  now=hashlib.sha256(Path(file).read_bytes()).hexdigest()
  if now!=old:changes.append({'path':file,'before':old,'after':now})
 # A later diagnostic correction must be recorded and reviewed, never silently declared unchanged.
 integrity={'changes_since_closed_loop_input_freeze':changes,'unchanged':not changes,'verified_files':len(hashes)}
 result={'created_utc':datetime.datetime.now(datetime.timezone.utc).isoformat(),'run_directory':str(R),'train_state':train,
  'offline_state':read('offline_state.json'),'closed_loop_state':read('closed_loop_state.json'),'closed_loop_results':read('closed_loop_results.json'),'closed_loop_failure_analysis':read('closed_loop_failure_analysis.json'),'resource_restoration':read('resource_restoration.json'),'label_and_pair_audit':read('label_pair_audit.json'),
  'source_integrity':integrity,'checkpoints_retained':checkpoints,'training_curves':curves,
  'offline_gate':gate,'selection':read('offline/selection.json'),'preflight':read('preflight.json'),
  'action_alignment':read('action_chunk_alignment_audit.json'),'feature_cache':read('heldout_feature_audit.json'),
  'packing_audit_summary':{k:v for k,v in read('packing_audit.json').items() if k not in ['cases','coverage']},
  'normalization_audit':read('normalization_audit.json'),'native_execution':{'chunk':4,'joint_alpha':.5,'denoise_steps':10,'action_noise':'per_episode','dtype':'native_bfloat16','absolute_joint':True},
  'scope':'N=2, three training layouts, no scene/end-rule changes, no collection. Train-layout diagnostics are not held-out results.'}
 (R/'experiment_results.json').write_text(json.dumps(result,ensure_ascii=False,indent=2))
 (R/'ARCHIVE_README.txt').write_text('This archive retains scripts, configurations, audits, all training/offline/closed-loop logs, all 36 episode videos and traces, and the human-readable report. Large checkpoint weights, original H5 demonstrations and feature caches remain intact on bja100-4; their locations and source hashes are recorded in experiment_results.json and the audits. No failed episode was excluded.\nActions in actions.jsonl are before the unchanged native joint guard. See closed_loop_failure_analysis.json for reconstructed guard effects.\n')
 files=set(R.glob('*.py'))|set(R.glob('*.json'))|set(R.glob('*.log'))|set(R.glob('*.txt'))|set(R.glob('*.png'))|set((R/'logs').glob('*.log'))|set((R/'offline').glob('*.json'))
 files.update(p for p in (R/'closed_loop').rglob('*') if p.is_file() and p.suffix in ['.json','.jsonl','.log','.txt','.png','.mp4'])
 for p in (R/'episodes').iterdir():
  for name in ['metadata.json','gt.json','states.npy','counts.npy','static.npy']:files.add(p/name)
 for p in (R/'ckpt/mme_vla_suite').iterdir():files.update(p.glob('*.json'));files.update(p.glob('*.txt'))
 with zipfile.ZipFile(R/'experiment_records.zip','w',compression=zipfile.ZIP_DEFLATED,compresslevel=6) as z:
  for f in sorted(files):
   if f.is_file():z.write(f,f.relative_to(R))
 with zipfile.ZipFile(R/'experiment_records.zip') as z:assert z.testzip() is None
 print(json.dumps({'files':len(files),'archive_bytes':(R/'experiment_records.zip').stat().st_size,'offline_passed':gate['offline_passed'],'source_integrity':integrity}),flush=True)
if __name__=='__main__':main()
