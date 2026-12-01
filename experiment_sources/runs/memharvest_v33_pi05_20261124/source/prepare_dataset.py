"""Validate the frozen collection and prepare two aligned camera inputs per frame."""

import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor, as_completed
import json
from pathlib import Path
import time
from zipfile import ZipFile

import numpy as np
from PIL import Image

from harness.isolate import Camera, Slot, isolate


CAMERAS = {
    'environment_rgb': ((480, 640, 3), np.uint8),
    'environment_depth_z_m': ((480, 640), np.float32),
    'wrist_rgb': ((256, 256, 3), np.uint8),
}


def atomic_json(path, value):
    pending = path.with_suffix('.pending')
    pending.write_text(json.dumps(value, ensure_ascii=False, indent=2) + '\n')
    pending.replace(path)


def require(condition, description):
    if not condition:
        raise ValueError(description)


def planned_jobs(scenes):
    targets = [(scene['id'], fruit['id']) for scene in scenes for fruit in scene['slots'] if fruit['present']]
    require(len(scenes) == 15 and len(targets) == 65, 'unexpected frozen scene design')
    return {
        f'{kind}{index:04}': (kind, *targets[index % len(targets)], 5100000 + offset + index)
        for kind, count, offset in [('S', 3000, 0), ('R', 450, 3000)]
        for index in range(count)
    }


def load_fields(path):
    # Read every camera byte to validate the ZIP checksum, not just the array headers.
    values = {}
    with ZipFile(path) as archive:
        names = archive.namelist()
        require(len(names) == len(set(names)), 'duplicate archive member')
        for field in (*CAMERAS, 'time_s', 'state', 'action', 'environment_world_to_camera',
                      'environment_intrinsics', 'wrist_world_to_camera', 'wrist_intrinsics',
                      'camera_near_clip_m', 'slot_centers_m', 'slot_radius_m', 'slot_present'):
            with archive.open(field + '.npy') as file:
                values[field] = np.lib.format.read_array(file, allow_pickle=False)
                require(not file.read(1), f'trailing data in {field}')
    return values


def check_data(meta, sample, setting, camera_settings):
    count = meta['records']
    target = meta['target']
    require(meta['success'] and not meta['hard_contacts'] and meta['rest_error_rad'] < .05, 'trajectory did not pass')
    if meta['kind'] == 'S':
        require(meta['detached'] == [target] and meta['basket_confirmed_gt'] and meta['controlled_touchdown']
                and meta['release_floor_supported'] and meta['post_open_descent_m'] < .006, 'pick delivery failed')
    else:
        require(not meta['detached'] and meta['interruption']['phase'] in ('approach', 'after_close'), 'return failed')
    times = sample['time_s']
    require(meta['sample_hz'] == 10 and count >= 2 and times.shape == (count,) and np.isfinite(times).all()
            and np.isclose(times[0], 0), 'invalid timestamps')
    dt = np.diff(times)
    require(np.allclose(dt[:-1], .1) and 0 < dt[-1] < .100001, 'camera/robot time sequence discontinuity')
    for field, (shape, dtype) in CAMERAS.items():
        image = sample[field]
        require(image.shape == (count, *shape) and image.dtype == dtype, f'invalid shape/type of {field}')
        for start in range(0, count, 32):
            frames = image[start:start+32]
            if dtype == np.float32:
                require(np.isfinite(frames).all() and frames.min() > 0, f'invalid depth at frame {start}')
            else:
                require(np.all(np.ptp(frames[:, ::16, ::16, :], axis=(1, 2, 3)) > 1),
                        f'blank {field} near frame {start}')
    for field in ('state', 'action'):
        data = sample[field]
        require(data.shape == (count, 8) and data.dtype == np.float32 and np.isfinite(data).all(),
                f'invalid {field}')
    for field, shape in [('environment_world_to_camera', (4, 4)), ('wrist_world_to_camera', (count, 4, 4)),
                         ('environment_intrinsics', (3, 3)), ('wrist_intrinsics', (3, 3))]:
        matrix = sample[field]
        require(matrix.shape == shape and np.isfinite(matrix).all(), f'invalid {field}')
        if shape[-1] == 4:
            rotations = matrix[..., :3, :3]
            require(np.allclose(rotations @ rotations.swapaxes(-1, -2), np.eye(3), atol=1e-6)
                    and np.allclose(np.linalg.det(rotations), 1), f'invalid camera rotation {field}')
        else:
            require(min(matrix[0, 0], matrix[1, 1]) > 0, f'invalid focal length {field}')
    env = sample['environment_world_to_camera']
    require(np.allclose(-env[:3, :3].T @ env[:3, 3], camera_settings['eye'])
            and np.isclose(sample['environment_intrinsics'][1, 1], 240 / np.tan(np.deg2rad(camera_settings['fov']) / 2))
            and np.isclose(sample['camera_near_clip_m'], .012), 'environment calibration changed')
    slots = setting['slots']
    require(meta['slot_ids'] == [slot['id'] for slot in slots]
            and np.array_equal(sample['slot_present'], [slot['present'] for slot in slots])
            and np.allclose(sample['slot_centers_m'], [slot['center_m'] for slot in slots])
            and np.allclose(sample['slot_radius_m'], [slot.get('diameter_mm', 62) / 2000 for slot in slots]),
            'slot metadata drifted')


def resized_environment(rgb):
    resized = np.zeros((256, 256, 3), dtype=np.uint8)
    resized[32:224] = np.asarray(Image.fromarray(rgb).resize((256, 192), Image.Resampling.BILINEAR))
    return resized


def check_episode(raw, prepared, episode, job, scenes, camera_settings, radius_padding, stem_extension):
    marker = raw / f'{episode}.json'
    source = raw / f'{episode}.npz'
    meta = json.loads(marker.read_text())
    require((meta['kind'], meta['scene'], meta['target'], meta['seed']) == job and meta['id'] == episode,
            'episode metadata does not match the collection plan')
    signature = [source.stat().st_size, source.stat().st_mtime_ns, marker.stat().st_mtime_ns]
    require(meta['bytes'] == signature[0], 'archive size changed')
    receipt = prepared / f'{episode}.json'
    images_path = prepared / f'{episode}.rgb.npy'
    motion_path = prepared / f'{episode}.motion.npy'
    if receipt.is_file() and images_path.is_file() and motion_path.is_file():
        prior = json.loads(receipt.read_text())
        if prior['raw_signature'] == signature and prior['prepared_bytes'] == [
            images_path.stat().st_size, motion_path.stat().st_size
        ]:
            return prior
    sample = load_fields(source)
    check_data(meta, sample, scenes[meta['scene']], camera_settings)
    intrinsics = sample['environment_intrinsics']
    camera = Camera(intrinsics[0, 0], intrinsics[1, 1], intrinsics[0, 2], intrinsics[1, 2],
                    sample['environment_world_to_camera'])
    rng = np.random.default_rng(meta['seed'])
    centers = sample['slot_centers_m'] + rng.normal(0, .005, sample['slot_centers_m'].shape)
    non_targets = []
    for index, slot_id in enumerate(meta['slot_ids']):
        if slot_id != meta['target']:
            center = centers[index]
            stem = center + [0, 0, stem_extension]
            non_targets.append(Slot(tuple(center), sample['slot_radius_m'][index] + radius_padding, tuple(stem)))

    pending = images_path.with_suffix('.pending')
    frames = np.lib.format.open_memmap(pending, mode='w+', dtype=np.uint8, shape=(meta['records'], 2, 256, 256, 3))
    for frame, (rgb, depth, wrist) in enumerate(zip(*(sample[name] for name in CAMERAS), strict=True)):
        visible, _ = isolate(rgb, depth, camera, non_targets, depth_kind='z')
        frames[frame, 0] = resized_environment(visible)
        frames[frame, 1] = wrist
    frames.flush()
    del frames
    pending.replace(images_path)
    pending = motion_path.with_suffix('.pending')
    with pending.open('wb') as file:
        np.save(file, np.stack([sample['state'], sample['action']], axis=1), allow_pickle=False)
    pending.replace(motion_path)
    record = dict(episode=episode, kind=meta['kind'], scene=meta['scene'], target=meta['target'],
                  frames=meta['records'], raw_signature=signature,
                  prepared_bytes=[images_path.stat().st_size, motion_path.stat().st_size])
    atomic_json(receipt, record)
    return record


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--collection', type=Path, required=True)
    parser.add_argument('--raw', type=Path, required=True)
    parser.add_argument('--prepared', type=Path, required=True)
    parser.add_argument('--workers', type=int, default=16)
    parser.add_argument('--radius-padding-mm', type=float, required=True)
    parser.add_argument('--stem-extension-mm', type=float, required=True)
    parser.add_argument('--sample', nargs='+', help='Prepare only these example IDs, without writing a training manifest.')
    args = parser.parse_args()
    config = json.loads((args.collection / 'scenes.json').read_text())
    camera = json.loads((args.collection / 'environment-camera.json').read_text())
    scenes = {scene['id']: scene for scene in config['scenes']}
    full_plan = planned_jobs(config['scenes'])
    jobs = {episode: full_plan[episode] for episode in args.sample} if args.sample else full_plan
    args.prepared.mkdir(parents=True, exist_ok=True)
    receipts, failures = {}, {}
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        while len(receipts) + len(failures) < len(jobs):
            ready = {p.stem for p in args.raw.glob('*.json')}
            unexpected = ready - full_plan.keys()
            require(not unexpected, f'unplanned episode metadata: {sorted(unexpected)}')
            now = sorted(jobs.keys() & ready - receipts.keys() - failures.keys())
            submitted = {
                pool.submit(check_episode, args.raw, args.prepared, episode, jobs[episode], scenes, camera,
                            args.radius_padding_mm / 1000, args.stem_extension_mm / 1000): episode
                for episode in now
            }
            for future in as_completed(submitted):
                episode = submitted[future]
                try:
                    receipts[episode] = future.result()
                except Exception as error:
                    failures[episode] = str(error)
                    print('FAILED', episode, repr(error), flush=True)
                done = len(receipts) + len(failures)
                if done % 50 == 0 or args.sample:
                    print('checked', done, '/', len(jobs), 'failed', len(failures), flush=True)
            if failures:
                atomic_json(args.prepared / 'issues.json', failures)
                raise RuntimeError(f'{len(failures)} episodes failed verification')
            if len(receipts) == len(jobs):
                break
            status = (args.collection / 'status').read_text().strip()
            if status in ('INCOMPLETE', 'COMPLETED') or args.sample:
                missing = sorted(jobs.keys() - receipts.keys())
                atomic_json(args.prepared / 'issues.json', dict(missing=missing, collection_status=status))
                raise RuntimeError(f'{status} with {len(missing)} required episodes missing')
            time.sleep(15)
    if not args.sample:
        while (status := (args.collection / 'status').read_text().strip()) == 'RUNNING':
            time.sleep(3)
        require(status == 'COMPLETED', f'collection status was {status}')
        require(not any(args.raw.glob('*.failure')), 'collection recorded exhausted attempts')
        require({p.stem for p in args.raw.glob('*.npz')} == jobs.keys(), 'archive inventory does not match the plan')
        counts = Counter(record['kind'] for record in receipts.values())
        frames = Counter()
        for record in receipts.values():
            frames[record['kind']] += record['frames']
        atomic_json(args.prepared / 'validated.json', dict(
            episodes=dict(counts), frames=dict(frames), camera_fields=list(CAMERAS),
            radius_padding_mm=args.radius_padding_mm, stem_extension_mm=args.stem_extension_mm,
            records=[receipts[episode] for episode in sorted(receipts)],
        ))
        print('VALIDATED', dict(counts), 'synchronized frames', dict(frames), flush=True)


if __name__ == '__main__':
    main()
