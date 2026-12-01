import json
import sys
from pathlib import Path
from types import SimpleNamespace

import mujoco as mj
import numpy as np

from collection_pilot import MANIFEST, scene_model
from render_orchard import add_orchard, set_view
from formal_collection import render

repo, orchard, run, preview = map(Path,sys.argv[1:])
placement = json.loads((preview/'low-place/low-placement-S0011.json').read_text())
assert placement['success'] and placement['release_floor_supported']
setting = next(s for s in json.loads((run/'scenes.json').read_text())['scenes'] if s['id'] == 'L1-C')
args = SimpleNamespace(orchard=orchard, eg2=repo/'fruit_picking/assets/rm75b_eg2/rm75b_eg2.urdf')
model, _ = scene_model(args, setting, {a['id']:a for a in MANIFEST['apples']}, textures=run/'maturity-preview',
                       wrist_housing=True, edit_spec=lambda spec: add_orchard(spec, preview/'orchard-ground.png'))
views = model.camera('environment_rgbd').id, model.camera('wrist_rgb').id
set_view(model, views[0], json.loads((preview/'camera-options.json').read_text())[2])
with np.load(preview/'low-place/low-trace.npz', allow_pickle=False) as trace:
    data = mj.MjData(model)
    with mj.Renderer(model,height=480,width=640) as env, mj.Renderer(model,height=256,width=256) as wrist:
        images = render(model, data, env, wrist, views, trace['qpos'])
    np.savez(preview/'low-place/frames.npz', **images, time_s=trace['time_s'],
             state=trace['state'], action=trace['action'], release_time_s=placement['release_time_s'])
    print('Rendered RGB-D and synchronized wrist RGB', len(trace['qpos']), 'frames', flush=True)
