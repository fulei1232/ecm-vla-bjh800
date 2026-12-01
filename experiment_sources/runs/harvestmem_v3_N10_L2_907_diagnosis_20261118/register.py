import hashlib,json
from pathlib import Path
out=Path(__file__).resolve().parent
source=out.parent/'harvestmem_v3_N10_L2_edge_train_20261118'
def read(p):return json.loads(p.read_text())
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
weights={a:dict(path=str(source/'checkpoints'/f'{a}_400.npz'),sha256=sha(source/'checkpoints'/f'{a}_400.npz')) for a in ('control','edge')}
assert weights['control']['sha256']=='bd4f0ec51fb760c38f16f50c13d4f23083ce13688234959e3ad77a28a296b8dc'
assert weights['edge']['sha256']=='8535a288bb7752db40d6a81d13a61c0d71dea6de69e0d37b2c2cadffb403f9e5'
cases=[]
for arm,seed,offset,joint in [('edge',7,0,1),('edge',37,0,5),('edge',37,32,5),('control',37,32,5),('edge',37,37,5)]:
    root=source/'evals'/f'{arm}_400_train_gate'
    summary=read(root/'summary.json');assert summary['adapter_sha256']==weights[arm]['sha256']
    pair=next(p for p in summary['pairs'] if (p['k10']['event_id'],p['k10']['noise_seed'])==(907,seed))
    folder=root/'cases'/f"pair_{pair['pair_id']:03d}_k10"
    name=f'{arm}_907_{seed}_{offset}';(out/name).mkdir()
    cases.append(dict(id=name,arm=arm,seed=seed,offset=offset,joint=joint,source=str(folder),sha256=sha(folder/'steps.jsonl')))
p=read(source/'protocol.json')
protocol=dict(source=str(source),weights=weights,rest=p['rest'],cases=cases,
    mode='Frozen diagnostic only. No optimizer, no quota change, no holdout.',
    fork='Query-aligned model comparisons preserve identical camera history, state, count=10, and noise key. Offset37 keeps the query32 action chunk and compares its remaining commands from identical physical state; it is not a new policy query.',
    expert='Original 0.01 rad/step interpolation, gentle 0.001 rad/step interpolation, hold eligible measured position. Diagnostic joint substitutions only; never count as model acceptance.',
    gate='Native40, every joint position and speed <=0.05, fingers>=0.03, green and ungrasped. Strict initial16-step stop and k9 actual basket delivery unchanged.')
(out/'protocol.json').write_text(json.dumps(protocol,indent=2))
print('REGISTERED',weights,flush=True)
