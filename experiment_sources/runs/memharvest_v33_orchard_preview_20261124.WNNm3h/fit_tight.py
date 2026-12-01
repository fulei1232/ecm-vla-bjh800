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
    bodies = [model.body(name).id for name in ('omnipicker_proxy', 'finger_left', 'finger_right')]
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


# Include the new lowering motion alongside the fixed pick-and-carry sweep.
setting = next(s for s in settings if s['id'] == 'L1-C')
model, _ = scene_model(args, setting, apples, wrist_housing=True)
data = mj.MjData(model)
wrist = model.camera('wrist_rgb').id
low = []
with np.load(output/'low-place/low-trace.npz') as trace:
    for qpos in trace['qpos'][120:]:
        data.qpos[:] = qpos
        mj.mj_kinematics(model, data)
        mj.mj_comPos(model, data)
        mj.mj_camlight(model, data)
        low.extend(data.xpos[[model.body(n).id for n in ('Apple_001','omnipicker_proxy','finger_left','finger_right')]].copy())
        low.append(data.cam_xpos[wrist].copy())
all_points = np.concatenate([*groups.values(), basket, low])
one_demo = np.concatenate([groups['Apple_001'], basket, low])
current = frustum((-.92,-1.04,.86), (0,-.39,.75), 52)
choices = []
for cover in (all_points,one_demo):
    points = cover
    pool = []
    for x,y,z,h,fov in itertools.product((-.99,-.88,-.76,-.65,-.53,-.42),
            (-.72,-.82,-.92,-1.02,-1.12),(.83,.91,.99,1.07,1.15,1.22),(.64,.69,.74,.79,.84),
            (39,43,46,49,52,55,58,61,64)):
        p = frustum((x,y,z), (0,-.35,h), fov)
        if p and p['margin_px'] >= 18:
            pool.append(p)
    order = lambda p: (p['size_px'], p['margin_px'])
    for lo, hi in [(-1.1,-.77),(-.77,-.54),(-.54,0)]:
        viable = [p for p in pool if lo <= p['eye'][0] < hi]
        if viable:
            choices.append(max(viable, key=order))
(output/'camera-tight-options.json').write_text(json.dumps([current,*choices],indent=2))
print([current,*choices], flush=True)
