import itertools
import json
import sys
from pathlib import Path
from types import SimpleNamespace

import mujoco as mj
import numpy as np
from collection_pilot import MANIFEST, scene_model
from formal_collection import camera_matrix, intrinsics
from render_orchard import set_view
from scan import BASKET, HALF, HEIGHT

repo, run, orchard, output = map(Path, sys.argv[1:])
pilot = repo / 'runs/memharvest_v33_collection_pilot_20261124'
args = SimpleNamespace(orchard=orchard, eg2=repo / 'fruit_picking/assets/rm75b_eg2/rm75b_eg2.urdf')
apples = {a['id']: a for a in MANIFEST['apples']}
settings = json.loads((run / 'scenes.json').read_text())['scenes']
option = json.loads((output/'camera-tight-options.json').read_text())[3]
basket = BASKET + np.array(list(itertools.product(
    (-HALF[0] - .016, HALF[0] + .016), (-HALF[1] - .016, HALF[1] + .016), (0, HEIGHT))))
checks = []
for setting in settings:
    model, _ = scene_model(args, setting, apples, wrist_housing=True)
    data = mj.MjData(model)
    view = model.camera('environment_rgbd').id
    wrist = model.camera('wrist_rgb').id
    set_view(model, view, option)
    mj.mj_forward(model,data)
    extr = camera_matrix(data, view)
    intr = np.array(intrinsics(model, view, 640, 480))

    def project(world):
        cam = world @ extr[:3,:3].T + extr[:3,3]
        uv = (cam @ intr.T)[...,:2] / cam[...,2:]
        return (cam[...,2] > 0) & np.all((uv >= 0) & (uv < [640,480]), axis=-1), uv

    bins, _ = project(basket)
    for path in sorted((pilot/'trials'/setting['id']).glob('*-nominal.json')):
        row=json.loads(path.read_text())
        target=model.body(row['target']).id
        checked=[]
        with np.load(pilot / row['trajectory_file']) as trace:
            close=int(np.flatnonzero(trace['action'][:,7] < .55)[0])
            for qpos in trace['qpos']:
                data.qpos[:]=qpos
                mj.mj_kinematics(model,data)
                mj.mj_comPos(model,data)
                mj.mj_camlight(model,data)
                flags, uv=project(np.stack((data.cam_xpos[wrist],data.xpos[target])))
                checked.append(flags)
        ok=np.asarray(checked)
        checks.append(dict(scene=setting['id'],target=row['target'],basket=bool(bins.all()),
                           frames=len(ok),wrist_out=int((~ok[:,0]).sum()),fruit_out=int((~ok[:,1]).sum()),
                           grasp_triplet=ok[[max(0,close-12),close-5,close+3]].all().item()))
(output/'fixed-tight-coverage.json').write_text(json.dumps(checks,indent=2))
for key in ('basket','grasp_triplet'):
    print(key,sum(v[key] for v in checks),'/',len(checks))
for key in ('wrist_out','fruit_out'):
    print(key,'by-target-range', {t:[min(r[key] for r in checks if r['target']==t),max(r[key] for r in checks if r['target']==t)] for t in sorted({r['target'] for r in checks})})
