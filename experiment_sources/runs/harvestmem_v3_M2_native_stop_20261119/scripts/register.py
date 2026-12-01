from common import *
from collections import Counter
from fruit_picking.task_v2_spec import TaskV2Spec,task_layout
import numpy as np

OLD=ROOT/'runs/harvestmem_v3_M2_scale_20261118'
old=json.loads((OLD/'protocol.json').read_text())
initial=OLD/'checkpoints/scale_6000.npz'
assert sha(initial)=='41efb07ff76ae3f63257927900d40a2534783ed5b92f05ed03b02bd5904a50af'
assert not (RUN/'protocol.json').exists()
train=[dict(row={**p['row'],'branch_split':'train_native_collection'},noise_seed=p['noise_seed'],count_source='oracle') for p in old['probes']]
assert len(train)==36 and len({p['row']['layout_sha256'] for p in train})==18
seen={r['layout_sha256'] for r in json.loads((M0/'layout_split.json').read_text())['rows']}
seen.update(r['layout_sha256'] for r in old['fresh'])
seen.update(r['layout_sha256'] for r in json.loads((BASELINE/'fresh/selection.json').read_text())['rows'])
native=dataclasses.replace(TaskV2Spec(version='v2'),budget=2800,count_n_max=10,start_delay_max=0,early_start_failure=False)
fresh=[];counts=Counter();seed=6300000
while len(fresh)<9:
    layout=task_layout('count',seed,'v2',native)
    fingerprint=hashlib.sha256(json.dumps(layout.fruits,sort_keys=True,default=lambda x:np.asarray(x).tolist()).encode()).hexdigest()
    n=int(layout.n_pick)
    if n in range(2,11) and not counts[n] and fingerprint not in seen:
        fresh.append(dict(index=len(fresh),episode=8000+len(fresh),id=50000+len(fresh),seed=seed,N=n,layout_sha256=fingerprint,split='fresh_holdout',branch_split='native_independent_holdout'))
        counts[n]+=1;seen.add(fingerprint)
    seed+=1
spec=dict(initial_checkpoint=str(initial),initial_sha256=sha(initial),old_run=str(OLD),base_hash=old['base_hash'],rest=old['rest'],decision_spec=old['decision_spec'],
    updates=2000,batch=16,seed=42,peak_lr=1e-4,warmup_steps=100,collection=train,fresh=fresh,regression=old['regression'],
    purpose='Same initial scale6000 checkpoint, equal 2000 updates each. Only stop data coverage differs. No model architecture/controller/threshold changes.',
    collection_policy='36 full rollouts on18 existing training layouts,N2..10,seeds7/37. Stop observation ends160steps after terminal-count release or native termination. At most4 actual decision states per rollout:first release,32/128step queries,edge or64step query. No sampling from diagnostic/evaluation layouts.',
    sampling='Original8continue/8stop. Control keeps original sampler. Coverage replaces4of8stop slots with actual full-trajectory recovery at the SAME N and count input; retains legacy replay and3other original stop slots. Missing-N collection coverage falls back to original sample and is reported. Continue indices and count inputs exactly matched across arms.',
    supervision='From each captured actual state: existing guarded .01rad/step return, .001rad/step if already holding; then native40. Keep model causal visual history up to intervention and expert history thereafter. Invalid teachers reported, not replaced.',
    evaluation='Fixed final checkpoint each arm. Same unseen9layouts,N2..10,seeds7/37,oracle/memory:36full native episodes per arm. Old8anchor regression×2seeds plus prior16physicalN-1 boundary cases/seed7, without success gates. No extra optimization after results.',
    model='Uniform32-frame memory plus original L2 projection adaptation; unchanged action loss, memory writer and planner.',no_total_success_requirement=True)
for sub in ('logs','results','teachers','evals','memory','samples','arms/control','arms/coverage'):(RUN/sub).mkdir(parents=True,exist_ok=True)
(RUN/'memory/calibration.json').symlink_to(OLD/'memory/calibration.json')
write_json(RUN/'protocol.json',spec)
for name in ('control','coverage'):
    arm=RUN/'arms'/name
    for sub in ('logs','results','samples','checkpoints'):(arm/sub).mkdir(exist_ok=True)
    write_json(arm/'protocol.json',dict(spec,arm=name))
    if name=='control':
        for file in ('bank.pkl','audit.json'):(arm/'samples'/file).symlink_to(OLD/'samples'/file)
write_json(RUN/'status.json',dict(phase='registered',training_layouts=18,new_holdout_layouts=9))
print('REGISTERED',[(r['N'],r['seed']) for r in fresh],flush=True)
