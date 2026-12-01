import argparse
import itertools
import json
from pathlib import Path

import mujoco as mj
import numpy as np

from collection_pilot import MANIFEST, scene_model
from formal_collection import camera_matrix, intrinsics
from scan import BASKET, HALF, HEIGHT


parser = argparse.ArgumentParser()
for key in ('orchard', 'eg2', 'pilot', 'run'):
    parser.add_argument(f'--{key}', type=Path, required=True)
args = parser.parse_args()
scenes = json.loads((args.run / 'scenes.json').read_text())['scenes']
apples = {a['id']: a for a in MANIFEST['apples']}
results = []
basket_corners = BASKET + np.array(list(itertools.product(
    (-HALF[0] - .016, HALF[0] + .016), (-HALF[1] - .016, HALF[1] + .016), (0, HEIGHT))))


def inside(points, extrinsic, intrinsic, width, height):
    camera_points = points @ extrinsic[:3, :3].T + extrinsic[:3, 3]
    pixels = camera_points @ intrinsic.T
    uv = pixels[..., :2] / pixels[..., 2:3]
    return (pixels[..., 2] > 0) & np.all((uv >= 0) & (uv < [width, height]), axis=-1)


for setting in scenes:
    model, _ = scene_model(args, setting, apples, wrist_housing=True)
    camera = model.camera('wrist_rgb').id
    environment = model.camera('environment_rgbd').id
    camera_k = np.asarray(intrinsics(model, camera, 256, 256))
    env_k = np.asarray(intrinsics(model, environment, 640, 480))
    data = mj.MjData(model)
    mj.mj_forward(model, data)
    env_extrinsic = camera_matrix(data, environment)
    assert inside(basket_corners, env_extrinsic, env_k, 640, 480).all()
    with mj.Renderer(model, height=256, width=256) as renderer:
        renderer.enable_segmentation_rendering()
        trials = sorted((args.pilot / 'trials' / setting['id']).glob('*-nominal.json'))
        for path in trials:
            row = json.loads(path.read_text())
            name = row['target']
            count = []
            in_frame = []
            outside_env = 0
            with np.load(args.pilot / row['trajectory_file'], allow_pickle=False) as trace:
                close = int(np.flatnonzero(trace['action'][:, 7] < .55)[0])
                wrist_frames = (max(0, close - 12), close - 5, close + 3)
                for i, qpos in enumerate(trace['qpos']):
                    data.qpos[:] = qpos
                    mj.mj_kinematics(model, data)
                    mj.mj_comPos(model, data)
                    mj.mj_camlight(model, data)
                    positions = np.stack((data.cam_xpos[camera], data.xpos[model.body(name).id]))
                    outside_env += int(not inside(positions, env_extrinsic, env_k, 640, 480).all())
                    if i not in wrist_frames:
                        continue
                    renderer.update_scene(data, camera=camera)
                    labels = renderer.render()
                    visible = (labels[..., 0] == model.geom(f'visual_{name}').id) & (labels[..., 1] == mj.mjtObj.mjOBJ_GEOM)
                    count.append(int(visible.sum()))
                    extr = camera_matrix(data, camera)
                    z = extr[:3, :3] @ data.xpos[model.body(name).id] + extr[:3, 3]
                    center = camera_k @ z
                    in_frame.append(bool(z[2] > 0 and np.all((0 <= center[:2] / center[2]) & (center[:2] / center[2] < 256))))
            results.append(dict(scene=setting['id'], target=name, visible_pixels=count, center_in_frame=in_frame,
                                environment_outside_frames=outside_env))
assert len(results) == 65
with (args.run / 'wrist-coverage.json').open('x') as output:
    json.dump(results, output, indent=2)
print('Wrist-visible trials in approach / near / grasp:',
      [sum(row['visible_pixels'][i] > 24 for row in results) for i in range(3)], 'out of', len(results))
print('At least one visible wrist frame:', sum(max(row['visible_pixels']) > 24 for row in results))
print('Environment-frustum trials with no wrist-mount or target center clipped:',
      sum(row['environment_outside_frames'] == 0 for row in results), 'out of', len(results))
