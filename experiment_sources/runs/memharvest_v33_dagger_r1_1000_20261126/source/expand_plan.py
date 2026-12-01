"""Preserve the 50-example pilot and stratify a larger, spatially diverse round."""
from collections import Counter
import itertools
import json
from pathlib import Path
import numpy as np
from collect_dagger import REPO, COLL, dump, distance_bin

root=REPO/'runs/memharvest_v33_dagger_r1_1000_20261126'
pilot=REPO/'runs/memharvest_v33_dagger_r1_20261126'
root.mkdir(exist_ok=True)
(root/'episodes').mkdir(exist_ok=True)
validated=json.loads((pilot/'validation.json').read_text())
assert validated['episodes']['S']==50 and validated['status']=='COMPLETED'
scenes=json.loads((COLL/'scenes.json').read_text())['scenes']
pairs=[(s,f) for s in scenes for f in s['slots'] if f['present']]
heldout=np.array([c['center_m'] for c in json.loads((REPO/'runs/memharvest_v33_pi05_20261124/harness-generalization-20261126/plan.json').read_text())])
old=np.array([p['position_m'] for p in json.loads((COLL/'fixed-trajectories.json').read_text())['item_paths'].values()])
jobs=[]
counts=dict(accepted=0,distance_bins={},scenes={},targets={})
grid={}

def grid_key(p):
    return tuple(np.floor(p/.006).astype(int))

def add(p):
    grid.setdefault(grid_key(np.array(p)),[]).append(np.array(p))

for marker in sorted(pilot.glob('episodes/*/accepted.json')):
    case=json.loads((marker.parent/'case.json').read_text())
    case.pop('setting',None)
    jobs.append(case)
    (root/'episodes'/case['id']).symlink_to(marker.parent,target_is_directory=True)
    counts['accepted']+=1
    for key,value in [('distance_bins',distance_bin(case)),('scenes',case['scene']),('targets',case['target'])]:
        counts[key][value]=counts[key].get(value,0)+1
    add(case['center_m'])
rng=np.random.default_rng(202611261000)
ripeness={0:'青',1:'半熟',2:'熟红'}
neighbors=list(itertools.product((-1,0,1),repeat=3))
for i in range(12000):
    if i%len(pairs)==0:
        order=rng.permutation(len(pairs))
    scene,slot=pairs[order[i%len(pairs)]]
    bin_id=int(rng.choice(3,p=[.35,.45,.20]))
    low,high=((.020,.050),(.050,.100),(.100,.150))[bin_id]
    diameter=int(rng.choice([50,54,58,62]))
    for _ in range(5000):
        direction=rng.normal(size=3)
        # Sample both depth directions, with more frontal examples to preserve visibility.
        if rng.random()<.6:
            direction[1]=-abs(direction[1])
        delta=direction/np.linalg.norm(direction)*rng.uniform(low,high)
        center=np.array(slot['center_m'])+delta
        if np.min(np.linalg.norm(heldout-center,axis=1))<.020 or np.min(np.linalg.norm(old-center,axis=1))<.018:
            continue
        if any(np.linalg.norm(center-np.array(s['center_m']))<(diameter+s['diameter_mm'])/2000+.012
               for s in scene['slots'] if s['present'] and s['id']!=slot['id']):
            continue
        key=grid_key(center)
        if any(np.linalg.norm(p-center)<.006 for d in neighbors for p in grid.get(tuple(a+b for a,b in zip(key,d)),[])):
            continue
        break
    else:
        raise RuntimeError(f'No diverse position for candidate {i}')
    color=int(rng.integers(3))
    case=dict(id=f'D{i+1000:05d}',scene=scene['id'],target=slot['id'],seed=8270000+i,
              center_m=center.tolist(),delta_m=delta.tolist(),shift_mm=float(np.linalg.norm(delta)*1000),
              heldout_distance_mm=float(np.min(np.linalg.norm(heldout-center,axis=1))*1000),
              max_learner_steps=int(rng.choice([50,80,120,180])),
              initial_arm_delta_rad=rng.uniform(-.025,.025,7).tolist(),
              target_appearance=dict(diameter_mm=diameter,ripeness_score=color,color=ripeness[color]))
    jobs.append(case)
    add(center)
dump(root/'plan.json',jobs)
dump(root/'counts.json',counts)
protocol=json.loads((pilot/'protocol.json').read_text())
protocol.update(accepted_goal=1000,pilot_preserved=50,distance_bin_quotas={'20-50':350,'50-100':450,'100-150':200},
                max_per_scene=120,large_max_per_scene=150,max_per_target=150,candidate_count=len(jobs),
                target_diameter_mm=[50,54,58,62],target_colors=list(ripeness.values()),
                initial_arm_jitter_rad=.025,min_new_candidate_position_separation_m=.006,
                directions='full 3D with frontal preference; physics/perception QA before acceptance',
                workers=12,policy_gpus=[0,6],render_gpu=5,
                intervention='stall, off-target closing, or 5/8/12/18 s budget; live continuous handoff')
dump(root/'protocol.json',protocol)
assert sum(protocol['distance_bin_quotas'].values())==1000 and len(jobs)==12050
print(json.dumps({'candidates':len(jobs),'inherited':counts,'quota':protocol['distance_bin_quotas']}),flush=True)
