"""Trial collection for the 15 frozen scenes using nine fixed EG2 arm paths."""

import argparse
import json
from collections import Counter
from pathlib import Path
from time import perf_counter

import mujoco as mj
import numpy as np

import demo
from interaction import MANIFEST, OrchardInteraction
from orchard import add_cameras, install_eg2, resize_fruit
from plan import Search, scene
from render_collection_scenes import add_preview_materials
from scan import REST, add_basket, evaluate, replan, transit_graph


OPEN_M = 0.04
SAMPLE_HZ = 10
TRIALS = {'nominal': 1.0, 'reduced_friction': 0.90}


class EG2Search(Search):
    def set_pose(self, q, opening=0.06):
        super().set_pose(q, min(opening, OPEN_M))


def freeze(args, config, apples):
    placement = json.loads((args.orchard / 'placement.json').read_text())
    centers = {row['id']: row['target_center_m'] for row in config['trajectory_targets']}
    if len(centers) != 9:
        raise ValueError(f'Expected nine fixed trajectory targets, found {len(centers)}')
    assets = {f'assets/robot/{p.name}': p.read_bytes() for p in (args.orchard / 'assets/robot').glob('*.STL')}
    spec = mj.MjSpec.from_string(scene(placement['base'], planning=True), assets=assets)
    install_eg2(spec, args.eg2)
    resize_fruit(spec, list(apples), max(config['diameter_mm']))
    add_basket(spec)
    search = EG2Search(spec.compile())
    for key, center in centers.items():
        if not np.allclose(center, placement['paths'][key]['position_m'], atol=1e-7, rtol=0):
            raise ValueError(f'Slot {key} moved relative to the registered trajectory')
    paths = replan(search, {key: placement['paths'][key] for key in centers})
    poses = {'rest': REST, **{name: np.asarray(item['q_approach_rad'][0]) for name, item in paths.items()}}
    routes = transit_graph(search, poses)
    if missing := set(centers) - routes.keys():
        raise RuntimeError(f'No fixed rest-to-pregrasp route for {sorted(missing)}')
    for row in paths.values():
        row['q_approach_rad'] = np.asarray(row['q_approach_rad']).tolist()
    result = dict(trajectory_count=len(paths), reference_diameter_mm=max(config['diameter_mm']),
                  item_paths=paths, transit_routes=routes, poses={k: v.tolist() for k, v in poses.items()})
    with (args.run / 'fixed-trajectories.json').open('x') as handle:
        json.dump(result, handle, indent=2)
    print('Frozen paths:', ', '.join(sorted(paths)), flush=True)


def scene_model(args, setting, apples, textures=None, wrist_housing=False, edit_spec=None):
    active = {row['id']: row for row in setting['slots'] if row['present']}
    spec = mj.MjSpec.from_file(str(args.orchard / 'scene.xml'))
    if textures is not None:
        add_preview_materials(spec, textures)
    for name in apples:
        if name not in active:
            spec.delete(spec.equality(f'stem_{name}'))
            spec.delete(spec.body(name))
    for name, fruit in active.items():
        spec.body(name).pos = fruit['center_m']
        resize_fruit(spec, [name], fruit['diameter_mm'])
        if textures is not None:
            spec.geom(f'visual_{name}').material = f"maturity_preview_{fruit['ripeness_score']}"
    install_eg2(spec, args.eg2)
    add_basket(spec)
    if wrist_housing:
        add_cameras(spec, wrist_eye=(0.024, -0.095, 0.047), wrist_aim=(0, 0.038, 0),
                    environment_eye=(-0.40, -1.54, 0.93), environment_aim=(0, -0.37, 0.71),
                    environment_fovy=52.0)
        tool = spec.body('omnipicker_proxy')
        eye = np.asarray(spec.camera('wrist_rgb').pos).copy()
        # Keep the visual shell behind the optical center and out of the wrist frustum.
        tool.add_geom(name='wrist_camera_shell', type=mj.mjtGeom.mjGEOM_BOX,
                      pos=eye - (0, 0.016, 0), size=(0.037, 0.010, 0.011),
                      rgba=(0.22, 0.24, 0.24, 1), group=2, contype=0, conaffinity=0, density=0)
        for side in (-1, 1):
            tool.add_geom(name=f'wrist_camera_optic_{side}', type=mj.mjtGeom.mjGEOM_CYLINDER,
                          pos=eye + (side * 0.022, -0.005, 0), size=(0.0048, 0.0007, 0),
                          quat=(0.70710678, 0.70710678, 0, 0), rgba=(0.06, 0.08, 0.08, 1),
                          group=2, contype=0, conaffinity=0, density=0)
    else:
        add_cameras(spec)
    if edit_spec is not None:
        edit_spec(spec)
    model = spec.compile()
    model.vis.quality.offsamples = 0
    if wrist_housing:
        model.vis.map.znear = 0.012 / model.stat.extent
    return model, active


def collect(args, config, apples):
    setting = next(scene for scene in config['scenes'] if scene['id'] == args.scene)
    frozen = json.loads((args.run / 'fixed-trajectories.json').read_text())
    poses = {key: np.array(value) for key, value in frozen['poses'].items()}
    model, active = scene_model(args, setting, apples)
    MANIFEST['apples'] = [item for name, item in apples.items() if name in active]
    demo.JAW_OPEN = OPEN_M
    pads = [model.geom(f'pad_{side}').id for side in ('left', 'right')]
    base_friction = model.geom_friction[pads].copy()
    arm = [model.joint(f'joint_{i}').qposadr.item() for i in range(1, 8)]
    jaws = [model.joint(f'jaw_{side}').qposadr.item() for side in ('left', 'right')]
    servos = [model.actuator(f'servo_joint_{i}').id for i in range(1, 8)]
    jaw_servos = [model.actuator(f'jaw_{side}_motor').id for side in ('left', 'right')]
    interval = round(1 / (model.opt.timestep * SAMPLE_HZ))
    folder = args.run / 'trials' / setting['id']
    folder.mkdir(parents=True, exist_ok=True)
    for name, fruit in active.items():
        for condition, friction_scale in TRIALS.items():
            dest = folder / f'{name}-{condition}'
            report_path = dest.with_suffix('.json')
            if report_path.exists():
                continue
            model.geom_friction[pads] = base_friction * friction_scale
            states, actions, qpos, times, contacts = [], [], [], [], []

            class RecordedInteraction(OrchardInteraction):
                def __init__(self, model, data):
                    super().__init__(model, data)
                    self.steps = 0
                    self.target_index = self.targets.index(name)
                    recorder.append(self)

                def record(self):
                    times.append(float(self.data.time))
                    qpos.append(self.data.qpos.copy())
                    states.append([*self.data.qpos[arm], 2 * self.data.qpos[jaws].mean() / OPEN_M - 1])
                    actions.append([*self.data.ctrl[servos], 2 * self.data.ctrl[jaw_servos].mean() / OPEN_M - 1])
                    contacts.append([*self.normals[self.target_index], self.data.eq_active[self.welds[self.target_index]]])

                def step(self):
                    if self.steps % interval == 0:
                        self.record()
                    self.steps += 1
                    return super().step()

            recorder = []
            result = evaluate(model, frozen['item_paths'][name], frozen['transit_routes'][name], poses,
                              demo.Pick, RecordedInteraction, OPEN_M)
            if recorder[0].data.time - times[-1] > 1e-8:
                recorder[0].record()
            trajectory = dest.with_suffix('.npz')
            temporary = dest.with_suffix('.npz.part')
            with temporary.open('wb') as handle:
                np.savez_compressed(handle, qpos=np.asarray(qpos, dtype=np.float32), time_s=times,
                                    state=np.asarray(states, dtype=np.float32), action=np.asarray(actions, dtype=np.float32),
                                    pad_normals_and_attached=np.asarray(contacts, dtype=np.float32))
            temporary.replace(trajectory)
            result.update(scene=setting['id'], layout=setting['layout'], trajectory_id=name,
                          diameter_mm=fruit['diameter_mm'], color=fruit['color'], ripeness_score=fruit['ripeness_score'],
                          condition=condition, pad_friction_scale=friction_scale, samples=len(times), sample_hz=SAMPLE_HZ,
                          trajectory_file=str(trajectory.relative_to(args.run)))
            temp_report = report_path.with_suffix('.json.part')
            temp_report.write_text(json.dumps(result, ensure_ascii=False) + '\n')
            temp_report.replace(report_path)
            print(setting['id'], name, fruit['diameter_mm'], fruit['color'], condition, result['success'], flush=True)


def sensor_samples(args, config, apples):
    settings = {s['id']: s for s in config['scenes']}
    rows = [json.loads(path.read_text()) for path in sorted((args.run / 'trials').glob('*/*.json'))]
    candidates = [row for row in rows if row['success'] and row['condition'] == 'nominal']
    counts = Counter()
    folder = args.run / 'sensor-examples'
    folder.mkdir(exist_ok=True)
    chosen = []
    for target in sorted({slot['id'] for slot in config['trajectory_targets']}):
        matches = [row for row in candidates if row['target'] == target]
        if not matches:
            continue
        row = min(matches, key=lambda item: (counts[item['diameter_mm']] + counts[item['color']], item['scene']))
        counts.update((row['diameter_mm'], row['color']))
        chosen.append(row)
    for row in chosen:
        started = perf_counter()
        model, _ = scene_model(args, settings[row['scene']], apples, textures=args.textures)
        data = mj.MjData(model)
        env_rgb, env_depth, wrist_rgb = [], [], []
        with np.load(args.run / row['trajectory_file'], allow_pickle=False) as archive, \
                mj.Renderer(model, height=480, width=640) as env, mj.Renderer(model, height=256, width=256) as wrist:
            time, state, action = (archive[key] for key in ('time_s', 'state', 'action'))
            for position in archive['qpos']:
                data.qpos[:] = position
                mj.mj_kinematics(model, data)
                mj.mj_comPos(model, data)
                mj.mj_camlight(model, data)
                env.update_scene(data, camera='environment_rgbd')
                env_rgb.append(env.render())
                env.enable_depth_rendering()
                env_depth.append(env.render())
                env.disable_depth_rendering()
                wrist.update_scene(data, camera='wrist_rgb')
                wrist_rgb.append(wrist.render())
        path = folder / f"{row['scene']}-{row['target']}.npz"
        with path.open('xb') as out:
            np.savez_compressed(out, time_s=time, state=state, action=action, environment_rgb=env_rgb,
                                environment_depth_z_m=env_depth, wrist_rgb=wrist_rgb)
        row.update(sensor_file=str(path.relative_to(args.run)), sensor_wall_s=perf_counter() - started,
                   sensor_bytes=path.stat().st_size)
        print('Sensors:', row['scene'], row['target'], len(time), flush=True)
    with (args.run / 'sensor-examples.json').open('x') as out:
        json.dump(chosen, out, ensure_ascii=False, indent=2)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('command', choices=('freeze', 'collect', 'sensors'))
    for item in ('orchard', 'eg2', 'config', 'run'):
        parser.add_argument(f'--{item}', type=Path, required=True)
    parser.add_argument('--scene')
    parser.add_argument('--textures', type=Path)
    args = parser.parse_args()
    config = json.loads(args.config.read_text())
    apples = {entry['id']: entry for entry in MANIFEST['apples']}
    {'freeze': freeze, 'collect': collect, 'sensors': sensor_samples}[args.command](args, config, apples)
