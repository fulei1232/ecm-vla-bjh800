import argparse
import json
import subprocess
from pathlib import Path

import mujoco as mj
import numpy as np

from collection_pilot import MANIFEST, scene_model


parser = argparse.ArgumentParser()
for option in ('orchard', 'eg2', 'run'):
    parser.add_argument(f'--{option}', type=Path, required=True)
args = parser.parse_args()
config = json.loads((args.run / 'scenes.json').read_text())
settings = {s['id']: s for s in config['scenes']}
row = json.loads((args.run / 'trials/L1-C/Apple_001-nominal.json').read_text())
assert row['success'] and row['diameter_mm'] == 62 and row['color'] == '半熟'
apples = {fruit['id']: fruit for fruit in MANIFEST['apples']}
model, _ = scene_model(args, settings[row['scene']], apples, textures=args.run / 'maturity-preview')
data = mj.MjData(model)
width, height = 960, 720
path = args.run / 'L1-C-Apple_001-62mm.mp4'
args_ffmpeg = ['ffmpeg', '-nostdin', '-n', '-v', 'error', '-f', 'rawvideo', '-pix_fmt', 'rgb24',
               '-s', f'{width}x{height}', '-r', str(row['sample_hz']), '-i', 'pipe:0',
               '-c:v', 'libx264', '-threads', '2', '-crf', '19', '-pix_fmt', 'yuv420p', '-movflags', '+faststart', str(path)]
with np.load(args.run / row['trajectory_file'], allow_pickle=False) as trajectory, \
        mj.Renderer(model, height=height, width=width) as renderer, \
        subprocess.Popen(args_ffmpeg, stdin=subprocess.PIPE) as encoder:
    for qpos in trajectory['qpos']:
        data.qpos[:] = qpos
        mj.mj_kinematics(model, data)
        mj.mj_comPos(model, data)
        mj.mj_camlight(model, data)
        renderer.update_scene(data, camera='overview')
        encoder.stdin.write(renderer.render().tobytes())
    encoder.stdin.close()
    if encoder.wait() != 0:
        raise RuntimeError('Failed to encode MuJoCo clip')
print(f'{path} {path.stat().st_size} bytes')
