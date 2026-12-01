"""Collect frozen-path MemHarvest pick and return demonstrations with synchronous RGB-D."""

import argparse
import json
import time
import zipfile
from pathlib import Path

import mujoco as mj
import numpy as np

import demo
from collection_pilot import MANIFEST, OPEN_M, SAMPLE_HZ, scene_model
from interaction import OrchardInteraction
from orchard_background import add_orchard, set_view
from place_low import PlacementPathUnavailable
from scan import REST, evaluate


def read(path):
    return json.loads(path.read_text())


def plan_jobs(config):
    targets = [(scene['id'], fruit['id']) for scene in config['scenes'] for fruit in scene['slots'] if fruit['present']]
    if len(targets) != 65:
        raise ValueError(f'Expected the verified 65 scene-target combinations, got {len(targets)}')
    for index in range(3000):
        scene, slot = targets[index % len(targets)]
        yield dict(id=f'S{index:04d}', kind='S', scene=scene, target=slot, seed=5100000 + index)
        if index < 450:
            yield dict(id=f'R{index:04d}', kind='R', scene=scene, target=slot, seed=5103000 + index)


class TrialInterrupted(Exception):
    pass


def simulate(model, frozen, poses, target, kind, rng):
    """Keep the pick's arm program fixed; home starts at a sampled prefix of that program."""
    arm = [model.joint(f'joint_{i}').qposadr.item() for i in range(1, 8)]
    jaws = [model.joint(f'jaw_{s}').qposadr.item() for s in ('left', 'right')]
    actuators = [model.actuator(f'servo_joint_{i}').id for i in range(1, 8)]
    jaw_actuators = [model.actuator(f'jaw_{s}_motor').id for s in ('left', 'right')]
    dt = model.opt.timestep
    every = round(1 / (dt * SAMPLE_HZ))
    qpositions, states, actions, times = [], [], [], []
    recorder = []
    interruption = None
    if kind == 'R':
        if rng.integers(2) == 0:
            phase, when = 'approach', rng.uniform(0.75, 2.03)
        else:
            phase, when = 'after_close', rng.uniform(2.74, 2.91)
        interruption = dict(phase=phase, step=round(when / dt))

    class Recorder(OrchardInteraction):
        def __init__(self, m, d):
            super().__init__(m, d)
            self.steps, self.origin = 0, float(d.time)
            recorder.append(self)

        def save(self):
            data = self.data
            times.append(float(data.time) - self.origin)
            qpositions.append(data.qpos.copy())
            states.append([*data.qpos[arm], 2 * data.qpos[jaws].mean() / OPEN_M - 1])
            actions.append([*data.ctrl[actuators], 2 * data.ctrl[jaw_actuators].mean() / OPEN_M - 1])

        def step(self):
            if self.steps % every == 0:
                self.save()
            self.steps += 1
            return super().step()

    class InterruptiblePick(demo.Pick):
        def step(self):
            if interruption and self.k >= interruption['step']:
                raise TrialInterrupted(self)
            return super().step()

    route = frozen['transit_routes'][target]
    try:
        result = evaluate(model, frozen['item_paths'][target], route, poses, InterruptiblePick, Recorder, OPEN_M)
    except TrialInterrupted as stopped:
        pick = stopped.args[0]
        it = pick.interaction
        it.steps, it.origin = 0, float(it.data.time)
        qpositions.clear(); states.clear(); actions.clear(); times.clear()
        data = it.data
        hard_contacts = set()

        def step(q, opening):
            data.ctrl[actuators] = q
            data.ctrl[jaw_actuators] = opening
            it.step()
            for a, b in it.contacts:
                if pick.index in (it.apple_geom.get(a), it.apple_geom.get(b)) and (a in it.pads or b in it.pads):
                    continue
                hard_contacts.add(tuple(sorted((model.geom(a).name, model.geom(b).name))))

        q_start = data.qpos[arm].copy()
        was_open = data.ctrl[jaw_actuators].mean()
        n_open = round(0.45 / dt)
        for k in range(1, n_open + 1):
            fraction = k / n_open
            step(q_start, was_open + (OPEN_M - was_open) * fraction)
        for k in range(pick.k, -1, -1):
            q, _, _ = pick.control(k * dt)
            step(q, OPEN_M)
        for a, b in zip(route[::-1], route[-2::-1]):
            start, end = poses[a], poses[b]
            count = round(max(0.85, abs(end - start).max() / 0.8) / dt)
            for k in range(1, count + 1):
                u = k / count
                step(start + (end - start) * (u * u * (3 - 2 * u)), OPEN_M)
        for _ in range(round(0.85 / dt)):
            step(REST, OPEN_M)
        err = float(np.max(np.abs(data.qpos[arm] - REST)))
        detached = [event['apple'] for event in it.events]
        result = dict(target=target, success=not hard_contacts and not detached and err < 0.05,
                      detached=detached, rest_error_rad=err, hard_contacts=sorted(hard_contacts),
                      simulation_s=float(data.time) - it.origin, interruption=interruption)

    it = recorder[0]
    if float(it.data.time) - it.origin - times[-1] > 1e-8:
        it.save()
    return result, np.asarray(qpositions), dict(time_s=np.array(times, dtype=np.float64),
        state=np.array(states, dtype=np.float32), action=np.array(actions, dtype=np.float32))


def camera_matrix(data, camera_id):
    world_to_camera = np.eye(4)
    world_to_camera[:3, :3] = np.diag([1, -1, -1]) @ data.cam_xmat[camera_id].reshape(3, 3).T
    world_to_camera[:3, 3] = -world_to_camera[:3, :3] @ data.cam_xpos[camera_id]
    return world_to_camera


def intrinsics(model, camera_id, width, height):
    f = height / (2 * np.tan(np.deg2rad(model.cam_fovy[camera_id]) / 2))
    return [[f, 0, (width - 1) / 2], [0, f, (height - 1) / 2], [0, 0, 1]]


def render(model, data, env, wrist, views, qpositions):
    rgb, depth, wrist_rgb, env_matrix, wrist_matrix = [], [], [], [], []
    for positions in qpositions:
        data.qpos[:] = positions
        mj.mj_kinematics(model, data)
        mj.mj_comPos(model, data)
        mj.mj_camlight(model, data)
        env.update_scene(data, camera=views[0])
        rgb.append(env.render())
        env.enable_depth_rendering()
        depth.append(env.render())
        env.disable_depth_rendering()
        wrist.update_scene(data, camera=views[1])
        wrist_rgb.append(wrist.render())
        env_matrix.append(camera_matrix(data, views[0]))
        wrist_matrix.append(camera_matrix(data, views[1]))
    assert np.allclose(env_matrix[0], env_matrix[-1]) and np.isfinite(depth).all()
    return dict(environment_rgb=np.asarray(rgb), environment_depth_z_m=np.asarray(depth, dtype=np.float32),
                wrist_rgb=np.asarray(wrist_rgb), environment_world_to_camera=np.array(env_matrix[0]),
                wrist_world_to_camera=np.asarray(wrist_matrix),
                environment_intrinsics=np.array(intrinsics(model, views[0], 640, 480)),
                wrist_intrinsics=np.array(intrinsics(model, views[1], 256, 256)),
                camera_near_clip_m=np.array(model.vis.map.znear * model.stat.extent))


def write_episode(path, arrays):
    temporary = path.with_suffix('.part')
    with zipfile.ZipFile(temporary, 'w', compression=zipfile.ZIP_DEFLATED, compresslevel=1) as archive:
        for field, value in arrays.items():
            with archive.open(f'{field}.npy', 'w', force_zip64=True) as handle:
                np.lib.format.write_array(handle, np.ascontiguousarray(value), allow_pickle=False)
    temporary.replace(path)


def collect(args, config, jobs):
    frozen = read(args.run / 'fixed-trajectories.json')
    camera = read(args.run / 'environment-camera.json')
    poses = {name: np.array(q) for name, q in frozen['poses'].items()}
    apples = {fruit['id']: fruit for fruit in MANIFEST['apples']}
    demo.JAW_OPEN = OPEN_M
    args.destination.mkdir(parents=True, exist_ok=True)
    for setting in config['scenes']:
        selected = [job for job in jobs if job['scene'] == setting['id']
                    and not (args.destination / f"{job['id']}.json").is_file()]
        if not selected:
            continue
        model, active = scene_model(args, setting, apples, textures=args.textures, wrist_housing=True,
                                   edit_spec=lambda spec: add_orchard(
                                       spec, args.run / 'orchard-ground.png', list(apples.values())))
        MANIFEST['apples'] = [fruit for name, fruit in apples.items() if name in active]
        pads = [model.geom(f'pad_{side}').id for side in ('left', 'right')]
        base_friction = model.geom_friction[pads].copy()
        views = model.camera('environment_rgbd').id, model.camera('wrist_rgb').id
        set_view(model, views[0], camera)
        assert model.cam_bodyid[views[0]] == 0 and model.cam_bodyid[views[1]] == model.body('omnipicker_proxy').id
        render_data = mj.MjData(model)
        with mj.Renderer(model, height=480, width=640) as env, mj.Renderer(model, height=256, width=256) as wrist:
            for job in selected:
                started = time.perf_counter()
                errors = []
                for attempt in range(4):
                    rng = np.random.default_rng(np.random.SeedSequence([job['seed'], attempt]))
                    friction = float(rng.uniform(0.90, 1.0)) if attempt < 3 else 1.0
                    model.geom_friction[pads] = base_friction * friction
                    try:
                        outcome, qpositions, low = simulate(model, frozen, poses, job['target'], job['kind'], rng)
                    except PlacementPathUnavailable as error:
                        errors.append(dict(target=job['target'], success=False, error=str(error)))
                        continue
                    if outcome['success']:
                        break
                    errors.append(outcome)
                else:
                    fail_path = args.destination / f"{job['id']}.failure"
                    fail_path.write_text(json.dumps({'job': job, 'attempts': errors}, ensure_ascii=False))
                    print(f"{job['id']} no accepted trajectory in four attempts", flush=True)
                    continue
                images = render(model, render_data, env, wrist, views, qpositions)
                arrays = low | images
                arrays['slot_centers_m'] = np.array([slot['center_m'] for slot in setting['slots']])
                arrays['slot_present'] = np.array([slot['present'] for slot in setting['slots']])
                arrays['slot_radius_m'] = np.array([slot.get('diameter_mm', 62) / 2000 for slot in setting['slots']])
                path = args.destination / f"{job['id']}.npz"
                write_episode(path, arrays)
                metadata = job | outcome | dict(records=len(low['time_s']), sample_hz=SAMPLE_HZ,
                                                pad_friction_scale=friction, prior_failures=errors,
                                                slot_ids=[slot['id'] for slot in setting['slots']],
                                                target_diameter_mm=active[job['target']]['diameter_mm'],
                                                target_color=active[job['target']]['color'],
                                                bytes=path.stat().st_size,
                                                wall_s=round(time.perf_counter() - started, 2))
                marker = path.with_suffix('.json')
                temp = path.with_suffix('.json.part')
                temp.write_text(json.dumps(metadata, ensure_ascii=False) + '\n')
                temp.replace(marker)
                print(job['id'], job['scene'], job['target'], metadata['records'], metadata['wall_s'], flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ('orchard', 'eg2', 'run', 'textures', 'destination'):
        parser.add_argument(f'--{key}', type=Path, required=True)
    parser.add_argument('--scenes', nargs='+')
    parser.add_argument('--smoke', action='store_true')
    args = parser.parse_args()
    config = read(args.run / 'scenes.json')
    jobs = list(plan_jobs(config))
    if args.scenes:
        jobs = [job for job in jobs if job['scene'] in args.scenes]
    if args.smoke:
        jobs = [job for job in jobs if job['id'] in {'S0011', 'R0011', 'S0028', 'R0028'}]
    collect(args, config, jobs)
