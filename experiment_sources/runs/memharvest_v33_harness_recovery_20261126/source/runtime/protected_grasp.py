"""Hand off a VLA approach to a registered, tactile-gated pick skill."""

import json
import math
from functools import partial
from types import SimpleNamespace

import numpy as np

from harness.isolate import isolate
from pi05_policy import action_to_ctrl, resized_environment
from protected_placement import basket_load, floor_placement, move, read_pads
from receipts import GripperReceiptTracker


def registered_grasp(robot, target):
    anchor = robot._perceived_anchors.get(target)
    if anchor is None:
        return None
    registry = json.loads((robot.collection_run / 'fixed-trajectories.json').read_text())
    ranked = sorted((float(np.linalg.norm(np.asarray(anchor[0]) - item['position_m'])), name)
                    for name, item in registry['item_paths'].items())
    distance, match = ranked[0]
    if distance > .035 or (len(ranked) > 1 and ranked[1][0] - distance < .025):
        return None
    poses = {key: np.asarray(value) for key, value in registry['poses'].items()}
    route = [poses[key] for key in registry['transit_routes'][match]]
    return (np.asarray(registry['item_paths'][match]['q_approach_rad']), route,
            float(np.clip(anchor[1] - .011, .010, .022)), anchor[0])


def approach(robot, target, pregrasp, center, open_m):
    from collection_pilot import EG2Search
    from vla_executor import build_non_target_slots

    search = EG2Search(robot.model)
    non_targets = build_non_target_slots(
        target, robot.setting['slots'], robot._perceived_anchors,
        radius_padding_m=robot.radius_padding_m, stem_extension_m=robot.stem_extension_m,
    )
    previous = robot.data.qpos[robot.arm].copy()
    chunk = None
    chunk_idx = 0
    limit = min(80, robot.max_pick_steps)
    for step in range(limit):
        if chunk is None or chunk_idx >= min(robot.execute_steps, len(chunk)):
            q = robot.data.qpos[robot.arm].copy()
            distance = float(np.linalg.norm(robot.data.site_xpos[robot.tcp_site] - center))
            if step > 0 and distance < .19 and search.path_clear([q, pregrasp], None, open_m):
                return step, q, search
            env, depth, wrist, camera = robot.render_sensors()
            masked, _ = isolate(env, depth, camera, non_targets, depth_kind='z')
            if robot.frame_callback:
                robot.frame_callback(masked, wrist)
            chunk = robot.policy.predict(resized_environment(masked), wrist, robot.current_state_8(),
                                         skill='S', seed=robot.seed * 10000 + robot.cycle * 500 + step)
            chunk_idx = 0
        command, _ = action_to_ctrl(chunk[chunk_idx], previous, smooth_alpha=robot.smooth_alpha)
        previous = command
        chunk_idx += 1
        robot._step_physics(command, open_m)
    return limit, None, search


def park(robot, grip):
    robot._held_grip = grip
    robot.data.ctrl[robot.act_arm] = robot.data.qpos[robot.arm]
    robot.data.ctrl[robot.act_jaws] = grip


def registered_route_clear(robot, search, route, opening):
    """Check the frozen route with the same soft-leaf exemption as demonstration collection."""
    leaves = robot.interaction.leaf_geom
    for before, after in zip(route, route[1:]):
        samples = max(3, math.ceil(float(np.max(np.abs(after - before))) / .07) + 1)
        for blend in np.linspace(0., 1., samples):
            search.set_pose(before + blend * (after - before), opening)
            robot._mj.mj_collision(search.m, search.d)
            for contact in search.d.contact[:search.d.ncon]:
                a, b = map(int, contact.geom)
                if contact.dist <= -.00015 and (a in search.arm_geom or b in search.arm_geom):
                    if a not in leaves and b not in leaves:
                        return False
    return True


def protected_pick(robot, target, cycle, close_guard):
    from demo import Pick
    from vla_executor import PickTrace

    robot.cycle = int(cycle)
    if robot._initial_slots is None:
        robot.initial_observation()
    anchors = {key: xyz for key, (xyz, _) in robot._perceived_anchors.items() if key in robot._attached_known}
    tracker = GripperReceiptTracker(target, robot.cycle, anchors, robot.BASKET, robot.HALF,
                                    robot.HEIGHT, thresholds=robot.thresholds)
    previous_grip = robot._held_grip
    plan = registered_grasp(robot, target) if previous_grip is None else None
    open_m = robot.thresholds.open_m
    steps = home_steps = 0
    blocked = False
    event_cursor = 0

    def notify():
        nonlocal event_cursor
        if robot.on_live_event:
            for event in tracker.events[event_cursor:]:
                robot.on_live_event(event)
        event_cursor = len(tracker.events)

    def block(reason, evidence=None):
        nonlocal blocked
        blocked = True
        if robot._held_grip is not None:
            park(robot, robot._held_grip)
        tracker.block_placement(reason, evidence or {})
        notify()

    def grasp_step(arm, jaw, *, obey_guard=False):
        nonlocal steps, empty
        if obey_guard and jaw <= robot.thresholds.close_cmd_m and not tracker.close_initiated:
            stopped = tracker.step(robot.data.site_xpos[robot.tcp_site], float(robot.data.qpos[robot.jaws].mean()),
                                   jaw, close_guard, pad_forces=(0., 0.))
            if stopped:
                notify()
                return stopped
        robot._step_physics(arm, jaw)
        steps += 1
        pads = read_pads(robot)
        opening = float(robot.data.qpos[robot.jaws].mean())
        tracker.step(robot.data.site_xpos[robot.tcp_site], opening, jaw, pad_forces=pads.forces)
        if tracker.hold_confirmed:
            robot._held_grip = squeeze
            empty = empty + 1 if max(pads.forces) < .12 else 0
            if empty >= 2:
                tracker.lose_protected_grip(opening, {'stage': 'registered_grasp_or_carry'})
                robot._held_grip = None
                notify()
                return 'hold_lost'
        notify()
        return None

    if previous_grip is not None:
        block('previous_grip_unresolved')
    elif plan is None:
        block('grasp_anchor_unverified')
    else:
        path, route, squeeze, center = plan
        scale_baseline = basket_load(robot)
        steps, q, search = approach(robot, target, path[0], center, open_m)
        if q is None:
            # Retry the connection from rest using only the registered collision-checked route.
            home_steps += robot._run_home_policy()
            q = robot.data.qpos[robot.arm].copy()
            connection = [q, *route]
            route_clear = registered_route_clear(robot, search, connection, open_m)
        else:
            connection = [q, path[0]]
            route_clear = search.path_clear(connection, None, open_m)

        if not route_clear:
            block('pregrasp_plan_blocked')
        else:
            for before, after in zip(connection, connection[1:]):
                frames = max(8, math.ceil(float(np.max(np.abs(before - after))) / .08))
                for _ in move(robot, before, after, open_m, frames):
                    steps += 1
            tracker._emit('REGISTERED_GRASP', target=target)
            notify()
            empty = 0
            control = SimpleNamespace(path=path, close=squeeze)
            control.joint_at = partial(Pick.joint_at, control)
            stopped = None
            for step in range(52):
                arm, jaw, _ = Pick.control(control, .1 * step)
                stopped = grasp_step(arm, min(jaw, open_m), obey_guard=True)
                if stopped or (step >= 30 and not tracker.hold_confirmed):
                    break
            if not stopped and tracker.hold_confirmed:
                for before, after in zip(route[:0:-1], route[-2::-1]):
                    frames = max(9, math.ceil(float(np.max(np.abs(before - after))) / .060))
                    for step in range(1, frames + 1):
                        progress = step / frames
                        progress = progress * progress * (3 - 2 * progress)
                        stopped = grasp_step(before + (after - before) * progress, squeeze)
                        if stopped:
                            break
                    if stopped:
                        break
                if not stopped:
                    outcome, evidence = floor_placement(robot, squeeze, scale_baseline)
                    if outcome == 'released':
                        tracker.confirm_placement(evidence)
                        robot._held_grip = None
                    elif outcome == 'hold_lost':
                        tracker.lose_protected_grip(float(robot.data.qpos[robot.jaws].mean()), evidence)
                        robot._held_grip = None
                    else:
                        if outcome == 'release_unverified':
                            robot._held_grip = None
                        block(outcome, evidence)
                    notify()

            if not tracker.released and not blocked and min(read_pads(robot).forces) >= .25:
                park(robot, squeeze)
                block('grip_present_before_home')
    if not blocked and not robot._at_rest():
        home_steps += robot._run_home_policy()
    events = tracker.finalize()
    notify()
    if robot.next_instruction is not None and (instruction := robot.next_instruction()):
        events.append(dict(type='INSTRUCTION_UPDATE', cycle=robot.cycle,
                           event_id=f'{robot.cycle}/{len(events) + 1}', instruction=instruction))
    robot.traces.append(PickTrace(target, robot.cycle, steps, home_steps, tracker.vetoed, False,
                                 tracker.hold_confirmed, tracker.hold_lost, tracker.released,
                                 tracker.released_in_basket, events))
    yield from events
