"""Sensor-gated transport and low placement for the EG2 grasp executor."""

from dataclasses import dataclass
import math

import numpy as np


@dataclass(frozen=True)
class PadReading:
    forces: tuple[float, float]
    center: np.ndarray | None


def read_pads(robot):
    """Return bilateral pad forces and their contact midpoint, without object identities."""
    model, data, mj = robot.model, robot.data, robot._mj
    pads = {model.geom('pad_left').id: 0, model.geom('pad_right').id: 1}
    forces = np.zeros(2)
    points = np.zeros((2, 3))
    buffer = np.zeros(6)
    for index, contact in enumerate(data.contact[:data.ncon]):
        side = next((pads[int(g)] for g in contact.geom if int(g) in pads), None)
        if side is None or contact.efc_address < 0:
            continue
        mj.mj_contactForce(model, data, index, buffer)
        force = max(0., float(buffer[0]))
        points[side] += contact.pos * force
        forces[side] += force
    midpoint = (points / forces[:, None]).mean(axis=0) if min(forces) >= .08 else None
    return PadReading(tuple(map(float, forces)), midpoint)


def basket_load(robot):
    """Simulate a basket scale with the aggregate vertical reaction on its floor."""
    model, data, mj = robot.model, robot.data, robot._mj
    floor_id = model.geom('basket_floor').id
    buffer = np.zeros(6)
    load = 0.
    for index, contact in enumerate(data.contact[:data.ncon]):
        a, b = map(int, contact.geom)
        if floor_id not in (a, b) or contact.efc_address < 0:
            continue
        other = b if a == floor_id else a
        if model.geom_contype[other] == 1:
            continue
        mj.mj_contactForce(model, data, index, buffer)
        load += max(0., float(buffer[0])) * abs(float(contact.frame[2]))
    return load


def in_transfer_area(robot):
    x, y, z = robot.data.site_xpos[robot.tcp_site] - robot.BASKET
    return abs(x) < .22 and -.17 < y < .28 and .10 < z < .44


def move(robot, start, end, jaw, steps, *, from_jaw=None):
    for frame in range(1, steps + 1):
        u = frame / steps
        u = u * u * (3 - 2 * u)
        opening = jaw if from_jaw is None else from_jaw + (jaw - from_jaw) * u
        robot._step_physics(start + (end - start) * u, opening)
        yield frame


def floor_placement(robot, grip, baseline_load):
    """Place the continuously held object, then open only after measured support.

    Return (reason, evidence). A blocked placement leaves the jaw command closed.
    """
    from collection_pilot import EG2Search
    from place_low import axis_rotation

    model, data = robot.model, robot.data
    floor = model.geom('basket_floor')
    floor_z = float(data.geom_xpos[floor.id, 2] + floor.size[2])
    reading = read_pads(robot)
    if reading.center is None:
        return 'not_bilateral', {}
    start = data.qpos[robot.arm].copy()
    sensed_width = float(data.qpos[robot.jaws].mean())
    orientation = data.site_xmat[robot.tcp_site].reshape(3, 3).copy()
    object_offset = orientation.T @ (reading.center - data.site_xpos[robot.tcp_site])
    radius = float(np.clip(sensed_width, .023, .033))
    search = EG2Search(model)
    facing_down = np.asarray([-.25, 0., -1.])
    facing_down /= np.linalg.norm(facing_down)
    axis = np.cross(orientation[:, 1], facing_down)
    axis_norm = np.linalg.norm(axis)
    angle = np.arctan2(axis_norm, orientation[:, 1] @ facing_down) if axis_norm > 1e-6 else 0.
    axis = axis / axis_norm if axis_norm > 1e-6 else np.array([1., 0., 0.])
    goal_z = floor_z + radius - .010
    above_basket = np.r_[robot.BASKET[:2], max(float(reading.center[2]), robot.BASKET[2] + .105 + radius + .025)]

    def append_pose(path, center, rotation, widths):
        pose = search.ik(center - rotation @ object_offset, rotation, path[-1], maxiter=95)
        if pose is None or not all(search.path_clear([path[-1], pose], None, width) for width in widths):
            return False
        path.append(pose)
        return True

    # Hold the grasp orientation throughout lateral transfer, without lifting to the rest pose.
    transfer = [start]
    rise = np.r_[reading.center[:2], above_basket[2]]
    for center in [rise, *np.linspace(rise, above_basket, 9)[1:]]:
        if not append_pose(transfer, center, orientation, (sensed_width,)):
            return 'no_safe_path', {'stage': 'transfer_planning'}

    widths = (sensed_width, robot.thresholds.open_m)
    heights = np.linspace(above_basket[2], goal_z, 27)
    descent_step_m = float(heights[0] - heights[1])
    for rotation_amount in (angle, 0.):
        path = [transfer[-1]]
        for height in heights[1:]:
            ratio = min(1., (above_basket[2] - height) / .085)
            rotation = axis_rotation(axis, rotation_amount * ratio) @ orientation
            if not append_pose(path, np.r_[above_basket[:2], height], rotation, widths):
                break
        # Remaining contact-height error is covered by the real basket scale.
        if len(path) >= len(heights) - 1:
            break
    else:
        return 'no_safe_path', {'stage': 'descent_planning'}

    no_contact = 0

    def lost():
        nonlocal no_contact
        no_contact = no_contact + 1 if max(read_pads(robot).forces) < .12 else 0
        return no_contact >= 2

    def grip_loss(stage):
        return 'hold_lost', dict(stage=stage, tcp_xyz=data.site_xpos[robot.tcp_site].tolist(),
                                 floor_load_delta_n=round(float(basket_load(robot) - baseline_load), 4))

    for before, after in zip(transfer, transfer[1:]):
        frames = max(3, math.ceil(float(np.max(np.abs(before - after))) / .022))
        for _ in move(robot, before, after, grip, frames):
            if lost():
                return grip_loss('transfer')

    support = 0.
    locked = None
    reached = [path[0]]
    for index, (before, after) in enumerate(zip(path, path[1:]), 1):
        planned_z = heights[index]
        steps = max(1, math.ceil(descent_step_m / .0008)) if planned_z < floor_z + radius + .038 else 2
        for frame in range(1, steps + 1):
            pose = before + (after - before) * (frame / steps)
            robot._step_physics(pose, grip)
            support = basket_load(robot) - baseline_load
            if support > .13:
                # Freeze at the measured pose to remove the remaining servo overtravel.
                locked = data.qpos[robot.arm].copy()
                for _ in range(3):
                    robot._step_physics(locked, grip)
                support = basket_load(robot) - baseline_load
                for _ in range(4):
                    if support <= 3.:
                        break
                    locked += (before - after) * .14
                    for _ in range(3):
                        robot._step_physics(locked, grip)
                    support = basket_load(robot) - baseline_load
                if .13 < support <= 3.:
                    break
                if support > 3.:
                    return 'excess_floor_force', {'floor_load_delta_n': round(float(support), 4)}
                locked = None
            if lost():
                return grip_loss('descent')
        if locked is not None:
            break
        reached.append(after)
    if locked is None:
        return 'no_floor_support', {'floor_load_delta_n': round(float(support), 4)}

    release_xyz = robot.data.site_xpos[robot.tcp_site].copy().tolist()
    open_m = robot.thresholds.open_m
    for _ in move(robot, locked, locked, open_m, 7, from_jaw=grip):
        pass
    for _ in range(3):
        robot._step_physics(locked, open_m)
    landed = basket_load(robot) - baseline_load
    for earlier in reversed(reached):
        robot._step_physics(earlier, open_m)
        robot._step_physics(earlier, open_m)
    # After the supported release an open-jaw return to rest is safe.
    retreat = data.qpos[robot.arm].copy()
    if search.path_clear([retreat, robot.REST], None, open_m):
        frames = max(12, math.ceil(float(np.max(np.abs(retreat - robot.REST))) / .032))
        for _ in move(robot, retreat, robot.REST, open_m, frames):
            pass
        for _ in range(4):
            robot._step_physics(robot.REST, open_m)
    evidence = dict(tcp_xyz=release_xyz, support_n=round(float(support), 4),
                    basket_load_delta_n=round(float(landed), 4), mode='floor_supported')
    return ('released' if landed > .13 else 'release_unverified'), evidence
