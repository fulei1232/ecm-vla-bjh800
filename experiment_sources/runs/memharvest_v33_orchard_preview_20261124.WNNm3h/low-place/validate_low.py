import argparse
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np

import demo
from collection_pilot import MANIFEST, OPEN_M, scene_model
from formal_collection import simulate

parser = argparse.ArgumentParser()
for name in ('repo','orchard','run','preview'):
    parser.add_argument(name, type=Path)
parser.add_argument('--scene', nargs='+')
parser.add_argument('--target')
args = parser.parse_args()

frozen = json.loads((args.run / 'fixed-trajectories.json').read_text())
poses = {name: np.array(q) for name,q in frozen['poses'].items()}
settings = json.loads((args.run/'scenes.json').read_text())['scenes']
all_apples = list(MANIFEST['apples'])
apples = {a['id']:a for a in all_apples}
params = SimpleNamespace(orchard=args.orchard, eg2=args.repo / 'fruit_picking/assets/rm75b_eg2/rm75b_eg2.urdf')
demo.JAW_OPEN = OPEN_M
meta = json.loads((args.repo / 'data/memharvest_v33_collection_v1_20261124/S0011.json').read_text())
records = []
for setting in settings:
    if setting['id'] not in (args.scene or [meta['scene']]):
        continue
    model, active = scene_model(params, setting, apples, textures=args.run/'maturity-preview', wrist_housing=True)
    MANIFEST['apples'] = [a for a in all_apples if a['id'] in active]
    pads = [model.geom(f'pad_{side}').id for side in ('left','right')]
    model.geom_friction[pads] *= .90 if args.scene else meta['pad_friction_scale']
    for target in active if args.scene else [meta['target']]:
        if args.target and target != args.target:
            continue
        rng = np.random.default_rng(meta['seed'])
        try:
            outcome, qpos, low = simulate(model, frozen, poses, target, 'S', rng)
        except RuntimeError as exc:
            outcome = dict(success=False, target=target, error=str(exc))
        outcome.update(scene=setting['id'], diameter_mm=active[target]['diameter_mm'])
        print(json.dumps(outcome), flush=True)
        records.append(outcome)
        if args.scene is None and outcome['success']:
            with np.load((args.repo / 'data/memharvest_v33_collection_v1_20261124/S0011.npz'), allow_pickle=False) as old:
                prefix = 110
                assert all(np.array_equal(old[field][:prefix], low[field][:prefix]) for field in ('time_s','state','action'))
            np.savez(args.preview/'low-trace.npz', qpos=qpos, **low)
if args.scene:
    with (args.preview / f"low-placement-{'-'.join(args.scene)}.json").open('w') as handle:
        json.dump(records, handle)
else:
    with (args.preview/'low-placement-S0011.json').open('w') as handle:
        json.dump(records[0], handle, indent=2)
raise SystemExit(0 if all(record['success'] for record in records) else 1)
