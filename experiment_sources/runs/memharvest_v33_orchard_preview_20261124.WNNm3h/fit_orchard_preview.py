import itertools
import json
import sys
from pathlib import Path
from types import SimpleNamespace

import mujoco as mj
import numpy as np
from collection_pilot import MANIFEST, scene_model
from scan import BASKET, HALF, HEIGHT

repo, run, orchard, output = map(Path, sys.argv[1:])
pilot = repo / 'runs/memharvest_v33_collection_pilot_20261124'
args = SimpleNamespace(orchard=orchard, eg2=repo / 'fruit_picking/assets/rm75b_eg2/rm75b_eg2.urdf')
apples = {a['id']: a for a in MANIFEST['apples']}
settings = json.loads((run / 'scenes.json').read_text())['scenes']
groups = {}
for setting in settings:
    paths = [p for p in (pilot/'trials'/setting['id']).glob('*-nominal.json') if p.stem.split('-')[0] not in groups]
    if not paths:
        continue
    model, _ = scene_model(args, setting, apples, wrist_housing=True)
    data = mj.MjData(model)
    wrist = model.camera('wrist_rgb').id
    bodies = [model.body(name).id for name in ('base_link', *(f'link_{i}' for i in range(1,8)),
              'omnipicker_proxy', 'finger_left', 'finger_right')]
    for path in paths:
        row = json.loads(path.read_text())
        collected = []
        with np.load(pilot / row['trajectory_file']) as trace:
            fruit = model.body(row['target']).id
            for qpos in trace['qpos']:
                data.qpos[:] = qpos
                mj.mj_kinematics(model, data)
                mj.mj_comPos(model, data)
                mj.mj_camlight(model, data)
                collected.extend([data.cam_xpos[wrist].copy(), data.xpos[fruit].copy()])
                collected.extend(data.xpos[bodies].copy())
        groups[row['target']] = np.array(collected)
assert len(groups) == 9
basket = BASKET + np.array(list(itertools.product(
    (-HALF[0] - .016, HALF[0] + .016), (-HALF[1] - .016, HALF[1] + .016), (0, HEIGHT))))
points = np.concatenate([*groups.values(), basket])
pick_centers = np.array([f['center_m'] for f in settings[2]['slots'] if f['present']])

def frustum(eye, target, fov):
    forward = np.array(target) - eye
    forward /= np.linalg.norm(forward)
    right = np.cross(forward, (0, 0, 1))
    right /= np.linalg.norm(right)
    ray = (points - eye) @ np.vstack([right, -np.cross(right, forward), forward]).T
    if ray[:, 2].min() <= 0:
        return None
    f = 240 / np.tan(np.deg2rad(fov / 2))
    uv = ray[:, :2] / ray[:, 2:] * f + [319.5, 239.5]
    lo, hi = uv.min(axis=0), uv.max(axis=0)
    margin = min(lo[0], lo[1], 639 - hi[0], 479 - hi[1])
    size = f * .061 / np.median((pick_centers - eye) @ forward)
    return dict(eye=eye, aim=target, fov=fov, size_px=round(size, 1), margin_px=round(margin, 1))

current = frustum((-.40,-1.54,.93), (0,-.37,.71), 52)
choices = []
for x,y,z,h,fov in itertools.product((-.92,-.82,-.70,-.58,-.48,.51,.63),
        (-1.04,-1.13,-1.24,-1.37),(.86,.93,1.01,1.09,1.17),
        (.65,.70,.75,.80,.85), (45,48,50,52,55,58,61,64)):
    p = frustum((x,y,z), (0,-.39,h), fov)
    if p and p['margin_px'] >= 24:
        choices.append(p)
order = lambda p: (p['size_px'], p['margin_px'])
options = [current]
for lower, upper in [(-.71,0),(-1,-.71),(0,1)]:
    options.append(max((p for p in choices if lower <= p['eye'][0] < upper), key=order))
(output/'camera-options.json').write_text(json.dumps(options, indent=2))
print(options)
