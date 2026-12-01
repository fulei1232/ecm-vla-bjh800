from common import *
from collections import Counter
from fruit_picking.task_v2_spec import TaskV2Spec,task_layout
import numpy as np

assert not RUN.exists() or not (RUN/'protocol.json').exists()
initial=BASELINE/'checkpoints/control_400.npz'
assert sha(initial)=='c6c709b862c959cf5191b3df1d6cad84d1794d258273f1fea5ec60bfb4864a4f'
old=json.loads((BASELINE/'protocol.json').read_text())
events=[r for r in event_rows() if r['split']=='train']
train=[r for r in events if r['k'] in (r['N']-1,r['N'])]
assert len(train)==320 and len({r['layout_sha256'] for r in train})==80
assert all(r['N'] in range(2,11) and r['id']!=1239 for r in train)
probes=[]
for n in range(2,11):
    candidates=[r for r in train if r['N']==n and r['k']==n-1]
    chosen=[]
    for r in candidates:
        if r['layout_sha256'] not in {x['layout_sha256'] for x in chosen}:chosen.append(r)
        if len(chosen)==2:break
    assert len(chosen)==2
    for r in chosen:
        for seed in (7,37):probes.append(dict(row=r,noise_seed=seed))
seen={r['layout_sha256'] for r in json.loads((M0/'layout_split.json').read_text())['rows']}
seen.update(r['layout_sha256'] for r in json.loads((BASELINE/'fresh/selection.json').read_text())['rows'])
native=dataclasses.replace(TaskV2Spec(version='v2'),budget=2800,count_n_max=10,start_delay_max=0,early_start_failure=False)
fresh=[];counts=Counter();seed=6200000
while len(fresh)<18:
    layout=task_layout('count',seed,'v2',native)
    fingerprint=hashlib.sha256(json.dumps(layout.fruits,sort_keys=True,default=lambda x:np.asarray(x).tolist()).encode()).hexdigest()
    n=int(layout.n_pick)
    if n in range(2,11) and counts[n]<2 and fingerprint not in seen:
        fresh.append(dict(index=len(fresh),episode=7000+len(fresh),seed=seed,N=n,layout_sha256=fingerprint,within_N_index=counts[n]));counts[n]+=1;seen.add(fingerprint)
    seed+=1
spec=dict(initial_checkpoint=str(initial),initial_sha256=sha(initial),base_hash=old['base_hash'],rest=old['rest'],decision_spec=old['decision_spec'],
    updates=6000,batch=16,seed=42,peak_lr=1e-4,warmup_steps=100,train=train,native_continue=[r for r in events if r['k']<r['N']],
    Ns=list(range(2,11)),train_layouts=80,train_episodes=160,probes=probes,regression=old['train'],fresh=fresh,
    sampling='Each batch:8continue/8stop. Each class has1 legacy replay slot. Other7continue:4 paired boundary anchors +3 native same-side release anchors. Other7stop:5 full-return/hold +2 actual-deviation recovery. All broad pools balanced by N then layout then query. No907-specific quota. Continue k sampled0..N-1; stop k sampledN..10; legacy k unchanged.',
    loss='Original action loss: first16 weight1,last4 weight.25;8real action dimensions;J5 weight8 for every stop label, not just k10. No slowJ1 override.',
    supervision='320 boundary anchors across80train layouts/160expert episodes. Continue20-step expert and complete return+native40 stop. Recovery from36 baseline stop rollouts across18train anchors,2perN and seeds7/37; query16/32 if actually reached and outside position/static region. No heldout trajectories for training.',
    evaluation='One fixed final6000 checkpoint, no heldout selection or retraining. Necessary original8-anchor regression seeds7/37; fresh18layouts2perN,physicalN-1/N anchors,seeds7/37 (72pairs if allanchors available). Initial checkpoint on matched18pair subset physicalN-1/seed7. Report fractions, no100%gate.',
    autonomous_memory='After mixedN readout evaluation, integrate causal proprioceptive receipt memory: executed gripper commands, measured finger gaps,TCP and fixed basket calibration only. Train-only calibration with true-carry and empty-release examples. NoN,GTbasket,fruit state or oracle phase to memory. Reset0,write once per confirmed release with carrying evidence. No count correction fromGT. Native scoring unchanged.',
    full_task_evaluation='First fresh layout perN (9layouts), seeds7/37, matched oracle-count and autonomous-count runs fromreset (36episodes). Same trained checkpoint, planner and native rules; no expert action fallback or retries. GTused only in oracle baseline and separate scoring/audit.',
    exclusions=[1239,232,1197],level='L2',no_total_success_requirement=True)
for name in ('logs','results','checkpoints','samples','teachers','evals','fresh','memory','deviations'):(RUN/name).mkdir(parents=True,exist_ok=True)
write_json(RUN/'protocol.json',spec)
write_json(RUN/'fresh/selection.json',dict(rows=fresh,selected_before_model_outcomes=True))
write_json(RUN/'status.json',dict(phase='registered'))
print('REGISTERED',len(train),'anchors',Counter(r['N'] for r in train),'fresh',[(r['N'],r['seed']) for r in fresh])
