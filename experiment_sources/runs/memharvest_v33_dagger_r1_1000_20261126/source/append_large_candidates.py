"""Extend an exhausted candidate pool without changing accepted data or quotas."""
import itertools
import json
from pathlib import Path
import numpy as np

repo = Path('/media/fulei/fuleivla/ecm_vla')
root = repo / 'runs/memharvest_v33_dagger_r1_1000_20261126'
coll = repo / 'runs/memharvest_v33_collection_v2_20261124'
plan = json.loads((root / 'plan.json').read_text())
assert len(plan) == 12050, 'This extension is intentionally applied once.'
counts = json.loads((root / 'counts.json').read_text())
protocol = json.loads((root / 'protocol.json').read_text())
scenes = json.loads((coll / 'scenes.json').read_text())['scenes']
pairs = [(s, f) for s in scenes for f in s['slots']
         if f['present'] and counts['targets'].get(f['id'], 0) < protocol['max_per_target']
         and counts['scenes'].get(s['id'], 0) < protocol['large_max_per_scene']]
heldout = np.array([c['center_m'] for c in json.loads((repo / 'runs/memharvest_v33_pi05_20261124/harness-generalization-20261126/plan.json').read_text())])
old = np.array([p['position_m'] for p in json.loads((coll / 'fixed-trajectories.json').read_text())['item_paths'].values()])
grid = {}
def add(p):
    grid.setdefault(tuple(np.floor(p / .006).astype(int)), []).append(p)
for case in plan:
    add(np.array(case['center_m']))
neighbors = list(itertools.product((-1, 0, 1), repeat=3))
rng = np.random.default_rng(202611261001)
colors = {0: '青', 1: '半熟', 2: '熟红'}
extra = []
for i in range(600):
    if i % len(pairs) == 0:
        order = rng.permutation(len(pairs))
    scene, slot = pairs[order[i % len(pairs)]]
    diameter = int(rng.choice([50, 54, 58, 62]))
    for _ in range(10000):
        direction = rng.normal(size=3)
        if rng.random() < .6:
            direction[1] = -abs(direction[1])
        delta = direction / np.linalg.norm(direction) * rng.uniform(.100, .150)
        center = np.array(slot['center_m']) + delta
        if np.min(np.linalg.norm(heldout - center, axis=1)) < .020 or np.min(np.linalg.norm(old - center, axis=1)) < .018:
            continue
        if any(np.linalg.norm(center - np.array(s['center_m'])) < (diameter + s['diameter_mm']) / 2000 + .012
               for s in scene['slots'] if s['present'] and s['id'] != slot['id']):
            continue
        key = tuple(np.floor(center / .006).astype(int))
        if any(np.linalg.norm(p - center) < .006 for d in neighbors
               for p in grid.get(tuple(a + b for a, b in zip(key, d)), [])):
            continue
        break
    else:
        raise RuntimeError(f'No distinct position for candidate {i}')
    color = int(rng.integers(3))
    case = dict(id=f'D{i + 20000:05d}', scene=scene['id'], target=slot['id'], seed=8370000 + i,
                center_m=center.tolist(), delta_m=delta.tolist(), shift_mm=float(np.linalg.norm(delta) * 1000),
                heldout_distance_mm=float(np.min(np.linalg.norm(heldout - center, axis=1)) * 1000),
                max_learner_steps=int(rng.choice([50, 80, 120, 180])),
                initial_arm_delta_rad=rng.uniform(-.025, .025, 7).tolist(),
                target_appearance=dict(diameter_mm=diameter, ripeness_score=color, color=colors[color]))
    extra.append(case)
    add(center)
assert len({c['id'] for c in plan + extra}) == len(plan) + len(extra)
(root / 'plan-before-extension.json').write_bytes((root / 'plan.json').read_bytes())
(root / 'plan.pending').write_text(json.dumps(plan + extra, ensure_ascii=False, indent=2) + '\n')
(root / 'plan.pending').replace(root / 'plan.json')
protocol['candidate_count'] = len(plan) + len(extra)
protocol['candidate_extension'] = dict(count=len(extra), seed=202611261001, reason='Fill remaining large-displacement quota with new positions', accepted_before=counts['accepted'])
(root / 'protocol.json').write_text(json.dumps(protocol, ensure_ascii=False, indent=2) + '\n')
print(json.dumps({'added': len(extra), 'candidates': len(plan) + len(extra), 'eligible_pairs': len(pairs)}))
