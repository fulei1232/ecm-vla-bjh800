from common import *
import shutil
parent=json.loads((LAST/'protocol.json').read_text())
base=LAST/'checkpoints/full_coverage_1600.npz'
prior=json.loads((LAST/'evals/full_coverage_1600_train_gate/summary.json').read_text())
cases=[dict(pair=p['pair_id'],event=p['k10']['event_id'],seed=p['k10']['noise_seed']) for p in prior['pairs'] if not p['k10']['strict_success']]
assert len(cases)==4 and sha(base)==prior['adapter_sha256']
assert not (RUN/'protocol.json').exists()
for name in ['logs','results','checkpoints','samples','evals','teachers']:(RUN/name).mkdir(exist_ok=True)
spec=dict(train=parent['train'],holdout=parent['holdout'],base_hash=parent['base_hash'],decision_spec=parent['decision_spec'],
          initial_checkpoint=str(base),initial_sha256=sha(base),arms=['control','initial','recovery'],stages=[dict(total=400,updates=400)],seeds=[7,37],
          peak_lr=1e-4,batch=16,seed=42,cases=cases,source_offsets=[16,32,64],
          treatment='Each anchor contributes one continue and one stop per update. Each target anchor uses 200 ordinary expert windows plus 200 arm-specific windows; control cycles full trajectory, initial repeats offset0, recovery cycles observed policy deviations with expert supervision. Other anchors identical.',
          gate='Each arm independently qualifies at both seeds8/8 strict pairs, then same frozen arm evaluated on all12 branch holdout anchors at both seeds. No tuning on holdout.')
write_json(RUN/'protocol.json',spec)
shutil.copyfile(LAST/'protected.json',RUN/'protected.json')
