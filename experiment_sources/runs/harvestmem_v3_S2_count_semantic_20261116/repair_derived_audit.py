"""Correct diagnostic-only staging fields; active training tensors/source samples do not change."""
import json,hashlib
from pathlib import Path
import numpy as np
R=Path(__file__).resolve().parent
p=R/'label_pair_audit.json';report=json.loads(p.read_text());before=hashlib.sha256(p.read_bytes()).hexdigest()
for item in report['episodes']:
 d=R/f'episodes/{item["episode"]}';c=np.load(d/'counts.npy');entries=(np.flatnonzero(np.diff(c)>0)+1).tolist()
 assert len(entries)==2 and all(c[t]==i+1 for i,t in enumerate(entries))
 item['entry_steps']=entries
 mp=d/'metadata.json';m=json.loads(mp.read_text());m['entry_steps']=entries;mp.write_text(json.dumps(m,indent=2))
 arrays=dict(np.load(d/'raw.npz'));arrays['state']=np.load(d/'states.npy')
 np.savez_compressed(d/'raw.corrected.npz',**arrays);(d/'raw.corrected.npz').replace(d/'raw.npz')
p.write_text(json.dumps(report,indent=2))
(R/'derived_audit_correction.json').write_text(json.dumps({'reason':'Correct displayed entry index from pre-transition frame to actual entry frame. Store original first-finger position in raw staging state rather than binary flag. Training already uses verified original PKLs and states.npy; no training tensor changed.','label_pair_audit_before_sha256':before,'label_pair_audit_after_sha256':hashlib.sha256(p.read_bytes()).hexdigest(),'active_count_labels_unchanged':True,'active_training_input_state_unchanged':True},indent=2))
print('diagnostic-only staging corrections complete',flush=True)
