import shutil,time
from common import *
assert not (RUN/'protocol.json').exists()
old=json.loads((PARENT/'protocol.json').read_text())
for d in ['teachers','scripts','logs','results','checkpoints','diagnostics']:(RUN/d).mkdir(exist_ok=True)
for row in old['train']:
    name=f"event_{row['id']:04d}.json"
    shutil.copy2(PARENT/'teachers'/name,RUN/'teachers'/name)
spec={**old,'created_unix':time.time(),
    'authorization':'User asks stepwise diagnosis of remaining stop failure, fixes without relaxed thresholds, holdout only after both seeds8/8',
    'parent_run':str(PARENT),'initial_checkpoint':str(PARENT/'checkpoints/lr400_step0400.npz'),
    'stages':[dict(name='weighted400',steps=400,peak_lr=1e-4,position='adarms')],
    'loss':'per-example normalized weighted original flow loss: first8 executable dimensions only; stop joint5 weight8; first16 steps weight1, final4 weight0.25',
    'trainable':'original69024 count_condition params only; warm start lr400; K0 and original observation contract unchanged',
    'acceptance':'both seeds7and37 must each flip all8 anchors; classifier/window/thresholds unchanged; no oracle substitutions',
    'diagnostics_only':['joint substitution fixed windows','same weights,10/20/40 denoising steps on event907; not acceptance'],
    'optimizer':{**old['optimizer'],'peak_lr':1e-4,'end_lr':1e-5},
    'stage_rule':'train-only correction; final400weights then full8anchors2seeds; holdout only after both8/8; no holdout tuning'}
write_json(RUN/'protocol.json',spec)
for name in ['protected.json','checkpoint_stats_before.json']:shutil.copy2(PARENT/name,RUN/name)
assert spec['decision_spec']==old['decision_spec'] and spec['train']==old['train'] and spec['holdout']==old['holdout']
print('REGISTERED',sha(RUN/'protocol.json'),flush=True)
