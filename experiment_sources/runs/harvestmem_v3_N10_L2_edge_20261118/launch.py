import concurrent.futures, hashlib, json, os, subprocess
from pathlib import Path
out=Path(__file__).resolve().parent
l2=out.parent/'harvestmem_v3_N10_L2_20261118'
l1=out.parent/'harvestmem_v3_N10_joint_feedback_20261118'
proto=json.loads((l2/'protocol.json').read_text())
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
weights={name:sha(root/'checkpoints'/file) for name,root,file in [('l2',l2,'l2_400.npz'),('l1',l1,'control_400.npz')]}
assert weights=={'l2':'f4ade75d4d604a87c80c3eba0d723f728827eb745f3ac16b1b92673866212e9b','l1':proto['control_checkpoint_sha256']}
# First do the query-aligned 917/7 forks so both frozen policies can use their causal histories.
tests=[
('l2',917,7,32,[1],True),('l1',917,7,32,[1],True),('l2',917,7,48,[6],True),('l1',917,7,48,[6],True),
('l2',917,37,74,[3],False),('l2',917,37,64,[3],False),('l2',917,7,42,[1],False),('l2',917,7,49,[6],False),
('l2',907,7,67,[6],False),('l2',907,7,42,[1],False),('l2',918,7,11,[1],False),('l2',918,7,16,[1,2],False)]
protocol=dict(l2=str(l2),l1=str(l1),weights=weights,rest=proto['rest'],cases=[],gate='native 40, max seven joint position and speed 0.05, both fingers 0.03, ungrasped, green. All forks diagnostic only; no train, no holdout.',
    coverage='For descriptive coverage only: all joints within their native position and velocity band, with max absolute position in [0.04,0.05] or max absolute speed in [0.04,0.05]. Also count accumulated native streak and signed J3/J6.',
    interventions='Original archived model within current query; full expert per original 0.01 rad interpolation; maintain measured position for culprit joints only or all 7; replace culprit only with full expert interpolation. Single-joint branches end at next query. Recompute single-step expert on each model pre-state.')
for arm,event,seed,offset,joints,cross in tests:
    base=l2 if arm=='l2' else l1;prefix='l2' if arm=='l2' else 'control';ev=base/'evals'/f'{prefix}_400_train_gate'
    summary=json.loads((ev/'summary.json').read_text());assert summary['adapter_sha256']==weights[arm]
    match=next(p for p in summary['pairs'] if (p['k10']['event_id'],p['k10']['noise_seed'])==(event,seed))
    folder=ev/'cases'/f"pair_{match['pair_id']:03d}_k10"
    protocol['cases'].append(dict(id=f'{arm}_{event}_{seed}_{offset}',source=str(folder),sha=sha(folder/'steps.jsonl'),event=event,seed=seed,offset=offset,joints=joints,cross=cross,arm=arm))
(out/'protocol.json').write_text(json.dumps(protocol,indent=2))
sim='/media/fulei/fuleivla/robomme_benchmark/.venv/bin/python'
def run(i_case):
    i,c=i_case
    dest=out/c['id'];dest.mkdir()
    env=dict(os.environ,PYTHONPATH=str(l2/'scripts'),CUDA_VISIBLE_DEVICES=str(i%4),OMP_NUM_THREADS='2')
    with (dest/'sim.log').open('w') as f:
        return subprocess.run([sim,'-u',str(out/'branch.py'),c['id']],env=env,stdout=f,stderr=subprocess.STDOUT).returncode
with concurrent.futures.ThreadPoolExecutor(4) as pool:
    codes=list(pool.map(run,enumerate(protocol['cases'])))
(out/'sim_status.json').write_text(json.dumps(codes))
assert all(x==0 for x in codes)
