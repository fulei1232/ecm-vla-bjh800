from pathlib import Path
import json,pickle,numpy as np
r=Path(__file__).resolve().parent
src=r.parent.parent/'data/harvestmem_v3_dataset_20261110'
n=0;maximum=0.;trace_missing={}
for ep in [0,11,20,100,111,120]:
 m=json.loads((r/f'episodes/{ep}/metadata.json').read_text());a=np.load(r/f'episodes/{ep}/raw.npz')['actions']
 for t in range(30,len(a)):
  source_id=m['first_source_sample']+t-30
  with (src/f'data/{source_id}.pkl').open('rb') as f:d=pickle.load(f)
  expected=a[np.minimum(np.arange(t,t+20),len(a)-1)]
  error=float(abs(d['actions']-expected).max());maximum=max(maximum,error)
  assert error<1e-6,(ep,t,error);n+=1
for ep in [0,11,20,100,111,120,214,221,232]:
 m=json.loads((r/f'episodes/{ep}/metadata.json').read_text());steps={json.loads(x)['step'] for x in (Path(m['source'])/'trace.jsonl').read_text().splitlines()}
 trace_missing[ep]=[t for t in range(m['frames']) if t not in steps]
report={'verified_twenty_action_chunks':n,'maximum_raw_action_difference':maximum,'trace_missing_gt_timesteps':trace_missing}
(r/'action_chunk_alignment_audit.json').write_text(json.dumps(report,indent=2));print(json.dumps(report))
