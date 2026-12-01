"""Read-only comparison of every selected training row with its source replay."""
import json
import pickle
from pathlib import Path
import sys
import numpy as np

ROOT=Path('/media/fulei/fuleivla/ecm_vla')
RUN=ROOT/'runs/harvestmem_v3_S2_count_single_balanced_20261116'
sys.path.insert(0,str(ROOT/'scripts/harvestmem_v3'))
from open_loop import _load_replay

manifest=json.loads((RUN/'dataset/meta/build.json').read_text())
replays={e:_load_replay(ROOT/'results/harvestmem_v3_S1/replays'/split/'count'/f'ep{e}_attempt0')
         for e,split in ((0,'train_clean'),(100,'train_dart'))}
errors={'image':0.,'wrist_image':0.,'state':0.,'actions':0.}
prompt_mismatches=[]
for idx,row in manifest['source_rows'].items():
    sample=pickle.loads((ROOT/f'data/harvestmem_v3_dataset_20261110/data/{idx}.pkl').read_bytes())
    replay=replays[row['global_episode']];t=row['timestep']
    frame=replay['frames'][t]
    expected={'image':frame['front'],'wrist_image':frame['wrist'],'state':frame['state'],
              'actions':np.stack([replay['actions'][k] for k in range(t,t+20) if k in replay['actions']])}
    for key,value in expected.items():
        actual=sample[key][:len(value)] if key=='actions' else sample[key]
        errors[key]=max(errors[key],float(np.max(np.abs(actual.astype(float)-value.astype(float)))))
    if sample['prompt']!=replay['instruction'].lower():prompt_mismatches.append(idx)
result={'rows_checked':len(manifest['source_rows']),'max_abs_error':errors,
        'prompt_mismatches':prompt_mismatches,'comparison':'All real future actions, excluding end padding',
        'passed':not prompt_mismatches and errors['image']==errors['wrist_image']==errors['state']==0 and errors['actions']<1e-6}
(RUN/'label_audit.json').write_text(json.dumps(result,indent=2))
print(json.dumps(result))
assert result['passed']
