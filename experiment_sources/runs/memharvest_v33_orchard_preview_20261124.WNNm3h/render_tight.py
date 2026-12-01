import argparse
import json
from pathlib import Path
from types import SimpleNamespace

import mujoco as mj
import numpy as np

from collection_pilot import MANIFEST, scene_model
from render_orchard import add_orchard, set_view
from formal_collection import render, camera_matrix, intrinsics

parser = argparse.ArgumentParser()
for name in ('repo','orchard','run','preview'):
    parser.add_argument(name, type=Path)
parser.add_argument('--camera', type=int)
args = parser.parse_args()
preview = args.preview
placement = json.loads((preview/'low-place/controlled-checks/low-placement-S0011.json').read_text())
assert placement['success']
setting = next(s for s in json.loads((args.run/'scenes.json').read_text())['scenes'] if s['id'] == 'L1-C')
params = SimpleNamespace(orchard=args.orchard, eg2=args.repo/'fruit_picking/assets/rm75b_eg2/rm75b_eg2.urdf')
model, _ = scene_model(params, setting, {a['id']:a for a in MANIFEST['apples']}, textures=args.run/'maturity-preview',
                       wrist_housing=True, edit_spec=lambda spec: add_orchard(spec, preview/'orchard-ground.png'))
views = model.camera('environment_rgbd').id, model.camera('wrist_rgb').id
options = json.loads((preview/'camera-tight-options.json').read_text())
data = mj.MjData(model)
with np.load(preview/'low-place/controlled-checks/low-trace.npz', allow_pickle=False) as trace:
    with mj.Renderer(model, height=480, width=640) as env:
        if args.camera is None:
            indices = [44, 61, 123, 157, 187]
            pictures = []
            for option in options:
                set_view(model, views[0], option)
                for qpos in trace['qpos'][indices]:
                    data.qpos[:] = qpos
                    mj.mj_kinematics(model, data)
                    mj.mj_comPos(model, data)
                    mj.mj_camlight(model, data)
                    env.update_scene(data, camera=views[0])
                    pictures.append(env.render())
            np.savez_compressed(preview/'tight-grid.npz', images=np.array(pictures).reshape(len(options),len(indices),480,640,3), time_s=trace['time_s'][indices])
        else:
            set_view(model, views[0], options[args.camera])
            with mj.Renderer(model, height=256, width=256) as wrist:
                images = render(model, data, env, wrist, views, trace['qpos'])
            np.savez(preview/'tight-frames.npz', **images, time_s=trace['time_s'],release_time_s=placement['release_time_s'])
            print('Rendered', len(trace['time_s']), 'synchronized frames', flush=True)
