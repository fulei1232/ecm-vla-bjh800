from common import *
from fruit_picking.task_v2_spec import TaskV2Spec,task_layout
import numpy as np
assert json.loads((RUN/'train_pass.json').read_text())['qualified']
spec=json.loads((RUN/'protocol.json').read_text())['fresh_holdout'];seen={r['layout_sha256'] for r in json.loads((M0/'layout_split.json').read_text())['rows']}
native=dataclasses.replace(TaskV2Spec(version='v2'),budget=2800,count_n_max=10,start_delay_max=0,early_start_failure=False)
rows=[];seed=spec['candidate_seed_start']
while len(rows)<spec['layouts']:
    layout=task_layout('count',seed,'v2',native)
    fingerprint=hashlib.sha256(json.dumps(layout.fruits,sort_keys=True,default=lambda x:np.asarray(x).tolist()).encode()).hexdigest()
    if layout.n_pick==10 and fingerprint not in seen:
        rows.append(dict(index=len(rows),episode=6000+len(rows),seed=seed,layout_sha256=fingerprint,N=10));seen.add(fingerprint)
    seed+=1
write_json(RUN/'fresh/selection.json',dict(rows=rows,rule=spec,selected_before_any_model_outcome=True))
print('FRESH_SELECTED',rows,flush=True)
