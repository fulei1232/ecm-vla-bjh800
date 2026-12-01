import argparse
import json
from collections import Counter
from pathlib import Path

import numpy as np


parser = argparse.ArgumentParser()
parser.add_argument('run', type=Path)
parser.add_argument('data', type=Path)
parser.add_argument('--preflight', action='store_true')
args = parser.parse_args()
operator = json.loads((args.run/'environment-camera.json').read_text())
assert operator == {'eye': [-.99, -.72, 1.22], 'aim': [0, -.35, .64], 'fov': 39}
scene_set = json.loads((args.run/'scenes.json').read_text())
tracks = json.loads((args.run/'fixed-trajectories.json').read_text())
assert len(scene_set['scenes']) == 15 and len(tracks['item_paths']) == tracks['trajectory_count'] == 9
coverage = json.loads((args.run/'fixed-camera-validation.json').read_text())
assert len(coverage) == 65 and all(row['basket'] and row['grasp_triplet'] for row in coverage)
if args.preflight:
    ids = ('S0011','R0011','S0028','R0028')
else:
    markers = sorted(args.data.glob('*.json'))
    ids = tuple(next(p.stem for p in markers if p.stem.startswith(kind)) for kind in 'SR')

for id in ids:
    meta = json.loads((args.data / (id+'.json')).read_text())
    assert meta['success']
    if meta['kind'] == 'S':
        assert meta['controlled_touchdown'] and meta['release_floor_supported']
        assert meta['held_at_release'] or meta['release_floor_support_n'] > 0
        assert meta['post_open_descent_m'] < .006 and meta['basket_confirmed_gt'] and not meta['hard_contacts']
    else:
        assert meta['rest_error_rad'] < .05 and not meta['detached'] and not meta['hard_contacts']
    with np.load(args.data / (id+'.npz'), allow_pickle=False) as sample:
        times = sample['time_s']
        count = meta['records']
        assert meta['sample_hz'] == 10 and times.shape == (count,)
        assert np.all(np.diff(times) > 0) and np.allclose(np.diff(times)[:-1], .1)
        rgb, depth, wrist = [sample[k] for k in ('environment_rgb','environment_depth_z_m','wrist_rgb')]
        assert rgb.shape == (count,480,640,3) and rgb.dtype == np.uint8
        assert depth.shape == (count,480,640) and depth.dtype == np.float32
        assert wrist.shape == (count,256,256,3) and wrist.dtype == np.uint8
        assert np.std(rgb[0]) > 1 and np.std(wrist[count//2]) > 1 and (np.isfinite(depth) & (depth > 0)).all()
        assert sample['state'].shape == sample['action'].shape == (count,8)
        transform = sample['environment_world_to_camera']
        assert np.allclose(-transform[:3,:3].T @ transform[:3,3], operator['eye'])
        expected_focal_length = 240/np.tan(np.deg2rad(operator['fov'])/2)
        assert np.isclose(sample['environment_intrinsics'][1,1], expected_focal_length)
        assert np.isclose(sample['camera_near_clip_m'], .012)
        assert sample['wrist_world_to_camera'].shape == (count,4,4)
    print(id, meta['scene'], meta['target'], count,
          'basket placement' if meta['kind']=='S' else meta['interruption']['phase'], flush=True)

counts = Counter(p.stem[0] for p in args.data.glob('*.json'))
print('Validated', len(ids), 'episodes, counts at check:', dict(counts),
      'failed attempts exhausted:', len(list(args.data.glob('*.failure'))), flush=True)
if args.preflight:
    (args.run/'preflight.passed').touch(exist_ok=False)
