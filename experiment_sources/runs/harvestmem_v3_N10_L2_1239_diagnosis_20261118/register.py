import hashlib,json
from pathlib import Path
out=Path(__file__).resolve().parent
source=out.parent/'harvestmem_v3_N10_L2_907_quota_20261118'
def read(p):return json.loads(p.read_text())
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
expected={'control':'78eb7c760d8bc2f20892ac00f1a7ca8287a48f26b8a32a4fab7e597d26bd7888','rebalanced':'3273149a3db8a50cec09d72347de300582b6b80d76d77f953bce3fb9a536ebad'}
weights={a:dict(path=str(source/'checkpoints'/f'{a}_400.npz'),sha256=sha(source/'checkpoints'/f'{a}_400.npz')) for a in expected}
assert {a:w['sha256'] for a,w in weights.items()}==expected
cases=[]
spec=[('control',7,0),('control',37,0),('control',7,16),('control',7,29),('control',7,32),('rebalanced',7,10),('rebalanced',7,16),('rebalanced',7,32),('control',37,16),('rebalanced',37,16),('rebalanced',37,32)]
for arm,seed,offset in spec:
    root=source/'evals'/f'{arm}_400_holdout_gate';summary=read(root/'summary.json')
    assert summary['adapter_sha256']==weights[arm]['sha256']
    pair=next(p for p in summary['pairs'] if (p['k10']['event_id'],p['k10']['noise_seed'])==(1239,seed))
    folder=root/'cases'/f"pair_{pair['pair_id']:03d}_k10"
    name=f'{arm}_1239_{seed}_{offset}';(out/name).mkdir(exist_ok=True)
    cases.append(dict(id=name,arm=arm,seed=seed,offset=offset,source=str(folder),sha256=sha(folder/'steps.jsonl')))
p=read(source/'protocol.json')
assert next(r for r in p['holdout'] if r['id']==1239)['split']=='holdout'
protocol=dict(source=str(source),weights=weights,rest=p['rest'],cases=cases,
    mode='Frozen held-out diagnosis only. No optimizer, no training bank or quota changes.',
    fork='Identical physical state, camera history, count10 and noise key per paired query. Nonaligned forks retain the preceding query chunk; no extra model query.',
    expert='Measured joint hold when eligible; rest interpolation at 0.01 or 0.001 rad per step. Full expert runs to native40. Single-joint substitutions are causal diagnostics, never model acceptance.',
    gate='Native40; each joint position and speed <=0.05; fingers>=0.03; green and ungrasped. Strict first16 and k9 actual delivery unchanged.',
    future_data='1239 is now inspected development evidence. If used for training or tuning, exclude its layout/episode from independent final holdout and report a fresh untouched holdout.')
(out/'protocol.json').write_text(json.dumps(protocol,indent=2))
print('REGISTERED',weights,flush=True)
