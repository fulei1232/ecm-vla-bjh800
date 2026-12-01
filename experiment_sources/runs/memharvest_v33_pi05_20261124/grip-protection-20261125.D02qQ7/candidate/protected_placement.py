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
    return abs(x) < .22 and -.17 < y < .22 and .07 < z < .44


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
    orient = data.site_xmat[robot.tcp_site].reshape(3, 3).copy()
    object_offset = orient.T @ (reading.center - data.site_xpos[robot.tcp_site])
    radius = float(np.clip(sensed_width, .023, .033))
    search = EG2Search(model)
    if not search.path_clear([start, robot.REST], None, sensed_width):
        return 'transfer_path_blocked', {}

    search.set_pose(robot.REST, sensed_width)
    orientation = search.d.site_xmat[search.tcp].reshape(3, 3).copy()
    held_start = search.d.site_xpos[search.tcp] + orientation @ object_offset
    facing_down = np.asarray([-.25, 0., -1.])
    facing_down /= np.linalg.norm(facing_down)
    axis = np.cross(orientation[:, 1], facing_down)
    axis_norm = np.linalg.norm(axis)
    if axis_norm < 1e-6:
        return 'placement_orientation_unavailable', {}
    angle = np.arctan2(axis_norm, orientation[:, 1] @ facing_down)
    axis /= axis_norm
    goal_z = floor_z + radius - .010
    if held_start[2] <= goal_z:
        return 'placement_height_unavailable', {}
    path = [robot.REST.copy()]
    for height in np.linspace(held_start[2], goal_z, 27)[1:]:
        ratio = min(1., (held_start[2] - height) / .10)
        rotation = axis_rotation(axis, angle * ratio) @ orientation
        center = np.r_[held_start[:2] * (1 - ratio) + robot.BASKET[:2] * ratio, height]
        pose = search.ik(center - rotation @ object_offset, rotation, path[-1], maxiter=95)
        if pose is None or not all(
            search.path_clear([path[-1], pose], None, width) for width in (sensed_width, robot.thresholds.open_m)
        ):
            # A lower mathematical waypoint may be unreachable after the fruit has found support.
            break
        path.append(pose)
    if len(path) < 2:
        return 'placement_path_blocked', {}

    no_contact = 0

    def lost():
        nonlocal no_contact
        no_contact = no_contact + 1 if max(read_pads(robot).forces) < .12 else 0
        return no_contact >= 2

    frames = max(12, math.ceil(float(np.max(np.abs(start - robot.REST))) / .035))
    for _ in move(robot, start, robot.REST, grip, frames):
        if lost():
            return 'hold_lost', {}

    support = 0.
    reached = []
    for pose in path:
        robot._step_physics(pose, grip)
        reached.append(pose)
        support = basket_load(robot) - baseline_load
        if support > .13:
            robot._step_physics(pose, grip)
            support = basket_load(robot) - baseline_load
            if support > .13:
                break
        if lost():
            return 'hold_lost', {}
    else:
        return 'no_floor_support', {'floor_load_delta_n': round(float(support), 4)}

    release_xyz = robot.data.site_xpos[robot.tcp_site].copy().tolist()
    open_m = robot.thresholds.open_m
    for _ in move(robot, pose, pose, open_m, 7, from_jaw=grip):
        pass
    for _ in range(3):
        robot._step_physics(pose, open_m)
    landed = basket_load(robot) - baseline_load
    for earlier in reversed(reached):
        robot._step_physics(earlier, open_m)
    for _ in range(6):
        robot._step_physics(robot.REST, open_m)
    evidence = dict(tcp_xyz=release_xyz, support_n=round(float(support), 4),
                    basket_load_delta_n=round(float(landed), 4), mode='floor_supported')
    return ('released' if landed > .13 else 'release_unverified'), evidence
