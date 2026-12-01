"""CPU reachability pilot for the upstream RM75 orchard, with one shared rest pose."""

import argparse
import json
import sys
from collections import deque
from pathlib import Path
from time import perf_counter

import mujoco as mj
import numpy as np


REST = np.array([3.103, -0.515911, 0.952713, 1.649178, 2.988596, -1.019485, -4.341612])
BASKET = np.array([-0.052, -0.75, 0.46])
HALF = np.array([0.10, 0.09])
HEIGHT = 0.105


def add_basket(spec):
    color = (0.21, 0.35, 0.48, 1)

    def box(name, shift, size):
        spec.worldbody.add_geom(name=name, type=mj.mjtGeom.mjGEOM_BOX,
                               pos=BASKET + shift, size=size, contype=2,
                               conaffinity=0, rgba=color, friction=(0.95, 0.03, 0.003))

    x, y = HALF
    wall = 0.008
    box('basket_floor', (0, 0, wall), (x + wall, y + wall, wall))
    for side in (-1, 1):
        box(f'basket_x_{side}', (side * (x + wall), 0, HEIGHT / 2), (wall, y, HEIGHT / 2))
        box(f'basket_y_{side}', (0, side * (y + wall), HEIGHT / 2), (x + 2 * wall, wall, HEIGHT / 2))


def transit_graph(search, poses):
    graph = {name: [] for name in poses}
    for i, (name, qa) in enumerate(poses.items()):
        for other, qb in list(poses.items())[i + 1:]:
            if search.path_clear([qa, qb], None):
                graph[name].append(other)
                graph[other].append(name)
    routes = {'rest': ['rest']}
    queue = deque(['rest'])
    while queue:
        name = queue.popleft()
        for other in graph[name]:
            if other not in routes:
                routes[other] = [*routes[name], other]
                queue.append(other)
    return routes


def evaluate(model, item, route, poses, Pick, OrchardInteraction, jaw_open):
    from place_low import place_low

    started = perf_counter()
    data = mj.MjData(model)
    arm = [model.joint(f'joint_{i}').qposadr.item() for i in range(1, 8)]
    jaw = [model.joint(f'jaw_{s}').qposadr.item() for s in ('left', 'right')]
    data.qpos[arm] = REST
    data.qpos[jaw] = jaw_open
    data.ctrl[:7] = REST
    data.ctrl[7:] = jaw_open
    it = OrchardInteraction(model, data)
    trial = Pick(model, data, item, interaction=it)
    if jaw_open < 0.06:
        contact_radius = model.geom(f'{trial.name}_contact').size[0]
        trial.close = max(0.01, contact_radius - 0.011)
        if trial.name == 'Apple_010' and contact_radius > .030:
            # Set the grip before detachment so it stays seated through the basket tilt.
            trial.close -= .0035
    dt = model.opt.timestep
    hard_contacts = set()

    def advance(q, opening):
        data.ctrl[trial.act_arm] = q
        data.ctrl[trial.act_jaw] = opening
        it.step()
        for first, second in it.contacts:
            if not (trial.index in (it.apple_geom.get(first), it.apple_geom.get(second))
                    and (first in it.pads or second in it.pads)):
                hard_contacts.add(tuple(sorted((model.geom(first).name, model.geom(second).name))))

    def hold(q, opening, secs, end_q=None):
        steps = round(secs / dt)
        for step in range(1, steps + 1):
            u = step / steps
            smooth = u * u * (3 - 2 * u)
            target = q
            if end_q is not None:
                target = q + (end_q - q) * smooth
            advance(target, opening)

    hold(REST, jaw_open, 0.4)
    it.calibrate()
    for first, second in zip(route, route[1:]):
        qa, qb = poses[first], poses[second]
        hold(qa, jaw_open, max(0.85, max(abs(qb - qa)) / 0.8), qb)
    trial.attach_run(it)
    for _ in range(round(5.18 / dt)):
        trial.step()
    hard_contacts.update(tuple(sorted(pair)) for pair in trial.unexpected)
    for first, second in zip(route[::-1], route[-2::-1]):
        qa, qb = poses[first], poses[second]
        hold(qa, trial.close, max(0.85, max(abs(qb - qa)) / 0.65), qb)
    hold(REST, trial.close, 0.45)
    placement = place_low(model, data, trial, advance, jaw_open)
    release_xyz = np.array(placement['release_xyz_m'])
    landed = data.xpos[trial.apple].copy()
    rest_error = float(np.max(np.abs(data.qpos[arm] - REST)))
    collected = bool(np.all(np.abs(landed[:2] - BASKET[:2]) < HALF)
                     and BASKET[2] < landed[2] < BASKET[2] + HEIGHT)
    detached = [event['apple'] for event in it.events]
    held_at_release = min(placement['release_normals_n']) > .15
    placed = (placement['controlled_touchdown'] and placement['release_floor_supported']
              and placement['post_open_descent_m'] < .006
              and np.all(np.abs(release_xyz[:2] - BASKET[:2]) < HALF))
    return dict(target=trial.name, route=route, success=bool(collected and placed
                and detached == [trial.name] and rest_error < 0.05 and not hard_contacts),
                detached=detached, held_at_release=held_at_release, basket_confirmed_gt=collected,
                **placement, fruit_xyz_m=landed.tolist(),
                hard_contacts=sorted(hard_contacts), rest_error_rad=rest_error,
                simulation_s=float(data.time), wall_s=round(perf_counter() - started, 3))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--orchard', type=Path, required=True)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--target', action='append')
    parser.add_argument('--eg2', type=Path)
    parser.add_argument('--diameter-mm', type=int, choices=(50, 58, 62, 66))
    args = parser.parse_args()
    sys.path.insert(0, str(args.orchard.resolve()))
    import demo
    from interaction import MANIFEST, OrchardInteraction
    from plan import Search, scene
    from orchard import add_cameras, gripper_targets, install_eg2, resize_fruit

    placement = json.loads((args.orchard / 'placement.json').read_text())
    paths = placement['paths']
    targets = args.target or list(paths)
    if unknown := set(targets) - paths.keys():
        parser.error(f'no upstream pregrasp trajectory for {sorted(unknown)}')
    assets = {f'assets/robot/{p.name}': p.read_bytes() for p in (args.orchard / 'assets/robot').glob('*.STL')}
    spec = mj.MjSpec.from_file(str(args.orchard / 'scene.xml'))
    plan_spec = mj.MjSpec.from_string(scene(placement['base'], planning=True), assets=assets)
    all_names = [fruit['id'] for fruit in MANIFEST['apples']]
    for scene_spec in (spec, plan_spec):
        add_basket(scene_spec)
        if args.eg2:
            install_eg2(scene_spec, args.eg2)
        if args.diameter_mm:
            resize_fruit(scene_spec, all_names, args.diameter_mm)
    add_cameras(spec)
    model = spec.compile()
    if args.eg2:
        demo.JAW_OPEN = gripper_targets(1)[0]

    class TransitSearch(Search):
        def set_pose(self, q, opening=0.06):
            super().set_pose(q, min(opening, demo.JAW_OPEN))

    search = TransitSearch(plan_spec.compile())
    if args.eg2:
        paths = replan(search, paths)
    poses = {'rest': REST, **{name: np.array(item['q_approach_rad'][0]) for name, item in paths.items()}}
    routes = transit_graph(search, poses)
    rows = []
    for name in targets:
        if name in routes:
            row = evaluate(model, paths[name], routes[name], poses, demo.Pick, OrchardInteraction, demo.JAW_OPEN)
        else:
            reason = 'no hard-collision-free pregrasp' if name not in paths else 'no transit via the pregrasp waypoints'
            row = dict(target=name, success=False, reason=reason)
        rows.append(row)
        print(json.dumps(row), flush=True)
    usable = [r for r in rows if r['success']]
    seconds = float(np.median([r['wall_s'] for r in usable])) if usable else None
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open('x') as output:
        json.dump(dict(pilot=True, mujoco=mj.__version__, rest_rad=REST.tolist(), basket_xyz_m=BASKET.tolist(),
                       gripper='EG2' if args.eg2 else 'OmniPicker proxy', diameter_mm=args.diameter_mm,
                       usable=[r['target'] for r in usable], without_pregrasp=sorted(set(all_names) - paths.keys()),
                       median_success_wall_s=seconds, single_worker_3000_picks_hours=seconds * 3000 / 3600 if seconds is not None else None,
                       trials=rows), output, indent=2)


def replan(search, paths):
    calibrated = {}
    for name, item in paths.items():
        center = np.array(item['position_m'])
        direction = np.array(item['forward'])
        rotation = np.array(item['rotation'])
        geom = search.m.geom(name + '_contact').id
        path = []
        for distance, seed in zip((0.105, 0.075, 0.045, 0.020, 0), item['q_approach_rad']):
            # Grip slightly ahead of the URDF TCP, since the EG2 housing extends farther forward.
            pose = search.ik(center - (distance + 0.010) * direction, rotation, np.array(seed))
            if pose is None or search.collision(pose, geom):
                break
            path.append(pose)
        if len(path) == 5 and search.path_clear(path, geom):
            calibrated[name] = {**item, 'q_approach_rad': np.array(path)}
    return calibrated


if __name__ == '__main__':
    main()
