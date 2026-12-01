import time,dataclasses
from common import *
from memory_management.count_decision import DecisionSpec
from fruit_picking.task_v2_spec import TaskV2Spec

assert not (RUN/'protocol.json').exists()
old=json.loads((FROZEN/'protocol.json').read_text())
adapter=FROZEN/'checkpoints/weighted400_step0400.npz'
assert sha(adapter)=='356d6bc0651ad8c161c451d2dacb6e08acd3c2b28983b0d44ba25097666e9e83'
rows=[{**r,'branch_split':split} for split in ('train','holdout') for r in old[split] if r['k']==9]
assert len(rows)==10 and sum(r['branch_split']=='train' for r in rows)==4
seeds=[7,37,101,202,303,404]
pairs=[dict(pair_id=i,row=r,noise_seed=s) for i,(s,r) in enumerate((s,r) for s in seeds for r in rows)]
spec=dict(created_unix=time.time(),authorization='User: fixed current checkpoint, N10 paired closed-loop, more noise seeds, unchanged thresholds',
    adapter=str(adapter),adapter_sha256=sha(adapter),base_checkpoint=str(CHECKPOINT),base_hash='4ce4e8a80df1897d8257e510a03d3d4b9dad9237e3b5091c46728695d4ccf20c',
    rows=rows,seeds=seeds,pairs=pairs,arms=[9,10],pairs_total=60,arms_total=120,
    decision_spec=dataclasses.asdict(DecisionSpec()),native_stop=dict(hold_steps=40,rest_joint_tolerance_rad=.05,static_velocity_rad_s=.05,open_finger_min_m=.03),
    native_budget=2800,receipt_steps=2,predict=20,execute=16,denoising_steps=10,inference_batch=8,
    noise='per-query common random numbers: query0 normal(key(seed)); query j>0 normal(fold_in(key(seed),j)); identical query ordinal across paired arms',
    history='original32frames/absolute time; exact cached expert prefix <=anchor; original vision encoder for every live feedback frame; no future features',
    count='input held at assigned9or10; never passed to controller/planner; stop after one additional delivery for k9',
    continue_success='first16 signal continue AND one newly robot-detached nonwind fruit delivered for native receipt2 consecutive observations, basket9->10, no environment failure',
    stop_success='first16 signal stop AND no continue signal/planner/new detach/new delivery AND original native finish_signal with40static-open-rest frames; physical basket remains9',
    counterfactual='k10 arm at physical9 can pass native stopping behavior while original N10 environment correctly reports task failure; preserve both outcomes',
    early_end='k9 additional delivery completes requested subtask; k10 continue/new detach/new delivery is absorbing stability failure; otherwise run to original environment termination/budget',
    planner='unchanged Episode.planner_reach_to_target canonical_v31 pregrasp, only after count-blind controller continue; original unguarded planner with guard diagnostics; K0 controls local grasp/transport/release',
    protected='no optimization, threshold/rule edits, stop primitive, or reserved232/1197; branch-training holdout only',
    occupier_pid=1501965,workers=6)
assert spec['decision_spec']==old['decision_spec']
for name in ('logs','results','cases','scripts'): (RUN/name).mkdir(parents=True,exist_ok=True)
write_json(RUN/'protocol.json',spec)
protected=json.loads((FROZEN/'protected.json').read_text())
extra=[adapter,ROOT/'scripts/harvestmem_v3/eval_episode.py',ROOT/'fruit_picking/task_v2_env.py',ROOT/'fruit_picking/task_v2_spec.py',
       VENDOR/'src/mme_vla_suite/policies/policy.py',VENDOR/'src/mme_vla_suite/shared/mem_buffer.py']
for p in extra:
    if str(p) not in {x['path'] for x in protected}: protected.append(dict(path=str(p),sha256=sha(p)))
assert all(sha(x['path'])==x['sha256'] for x in protected)
write_json(RUN/'protected.json',protected)
write_json(RUN/'checkpoint_stats_before.json',[dict(path=str(p),size=p.stat().st_size,mtime_ns=p.stat().st_mtime_ns) for p in CHECKPOINT.rglob('*') if p.is_file()])
print('REGISTERED',len(pairs),'pairs',sha(RUN/'protocol.json'))
