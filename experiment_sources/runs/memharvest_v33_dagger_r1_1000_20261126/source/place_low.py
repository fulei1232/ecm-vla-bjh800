"""Put a held apple down on the basket floor before opening the jaws."""

import mujoco as mj
import numpy as np

from scan import BASKET, REST


class PlacementPathUnavailable(RuntimeError):
    pass


def axis_rotation(axis, angle):
    x, y, z = axis
    cross = np.array(((0, -z, y), (z, 0, -x), (-y, x, 0)))
    return np.eye(3) + np.sin(angle) * cross + (1 - np.cos(angle)) * (cross @ cross)


def place_low(model, data, trial, step, jaw_open):
    from collection_pilot import EG2Search

    dt = model.opt.timestep

    def smooth_frames(seconds):
        count = round(seconds / dt)
        for n in range(1, count + 1):
            u = n / count
            yield u * u * (3 - 2 * u)

    floor = model.geom('basket_floor')
    fruit = model.geom(f'{trial.name}_contact')
    floor_top = float(data.geom_xpos[floor.id, 2] + floor.size[2])
    start = data.geom_xpos[fruit.id].copy()
    start_orientation = data.site_xmat[trial.site].reshape(3, 3).copy()
    fruit_local = start_orientation.T @ (start - data.site_xpos[trial.site])
    fruit_axes = start_orientation.T @ data.geom_xmat[fruit.id].reshape(3, 3)
    direction = np.array([-.25, 0., -1.])
    direction /= np.linalg.norm(direction)
    axis = np.cross(start_orientation[:, 1], direction)
    angle = np.arctan2(np.linalg.norm(axis), start_orientation[:, 1] @ direction)
    axis /= np.linalg.norm(axis)
    base_orientation = axis_rotation(axis, angle) @ start_orientation
    search = EG2Search(model)
    # Offline expert only: choose a wrist roll that clears the larger cradle during
    # both descent and opening. Physics below still requires floor-supported release.
    failures = []
    for roll_deg in (0, 15, -15, 30, -30, 45, -45, 60, -60, 90, -90):
        final_orientation = axis_rotation(direction, np.deg2rad(roll_deg)) @ base_orientation
        quaternion = np.zeros(4)
        mj.mju_mat2Quat(quaternion, np.ascontiguousarray(final_orientation @ start_orientation.T).ravel())
        if quaternion[0] < 0:
            quaternion *= -1
        angle = 2*np.arctan2(np.linalg.norm(quaternion[1:]), quaternion[0])
        axis = quaternion[1:] / np.linalg.norm(quaternion[1:])
        planned_radius = np.linalg.norm((final_orientation @ fruit_axes)[2] * fruit.size)
        goal_z = floor_top + planned_radius - .0005
        path = [REST.copy()]
        for z in np.linspace(start[2], goal_z, 31)[1:]:
            fraction = min(1, (start[2] - z) / .10)
            orientation = axis_rotation(axis, angle * fraction) @ start_orientation
            center = np.r_[start[:2] * (1 - fraction) + BASKET[:2] * fraction, z]
            q = search.ik(center - orientation @ fruit_local, orientation, path[-1], maxiter=95)
            if q is None or not all(search.path_clear([path[-1], q], None, width) for width in (trial.close, jaw_open)):
                failures.append(dict(roll_deg=roll_deg, z=float(z), collision=None if q is None else
                                     [search.collision(q, None, width) for width in (trial.close, jaw_open)]))
                break
            path.append(q)
        if len(path) == 31:
            break
    else:
        raise PlacementPathUnavailable(f'No collision-free basket descent for {trial.name}: {failures}')
    path = np.asarray(path)
    waypoints = np.linspace(0, 1, len(path))
    force = np.zeros(6)
    pair = {floor.id, fruit.id}
    vertical_dof = model.joint(f'{trial.name}_free').dofadr.item() + 2
    gripped_at_start = bool(min(trial.interaction.normals[trial.index]) > .15)
    contact_free_steps = longest_contact_free = 0
    touchdown_speed = None

    def floor_force():
        for i, contact in enumerate(data.contact[:data.ncon]):
            if contact.efc_address >= 0 and {int(g) for g in contact.geom} == pair:
                mj.mj_contactForce(model, data, i, force)
                return max(0.0, float(force[0]))
        return 0.0

    def at(progress):
        return np.array([np.interp(progress, waypoints, axis_values) for axis_values in path.T])

    def descend(q):
        nonlocal contact_free_steps, longest_contact_free, touchdown_speed
        pre_step_speed = float(data.qvel[vertical_dof])
        step(q, trial.close)
        support = floor_force()
        if touchdown_speed is None:
            if support > .08:
                touchdown_speed = abs(pre_step_speed)
            elif max(trial.interaction.normals[trial.index]) > .08:
                contact_free_steps = 0
            else:
                contact_free_steps += 1
                longest_contact_free = max(longest_contact_free, contact_free_steps)
        return support

    for fraction in smooth_frames(2.1):
        descend(at(.94 * fraction))
    for fraction in smooth_frames(1.55):
        progress = .94 + .06 * fraction
        q = at(progress)
        if descend(q) > .12:
            break
    for _ in smooth_frames(.24):
        descend(q)
    support = floor_force()
    end_z_velocity = float(data.qvel[vertical_dof])
    fruit_radius = np.linalg.norm(data.geom_xmat[fruit.id].reshape(3,3)[2] * fruit.size)
    clearance = float(data.geom_xpos[fruit.id, 2] - fruit_radius - floor_top)
    release_time = float(data.time)
    release_xyz = data.xpos[trial.apple].copy()
    release_normals = trial.interaction.normals[trial.index].tolist()
    lowest_after_opening = float(data.xpos[trial.apple, 2])
    for fraction in smooth_frames(.65):
        step(q, trial.close + (jaw_open - trial.close) * fraction)
        lowest_after_opening = min(lowest_after_opening, float(data.xpos[trial.apple, 2]))
    for _ in smooth_frames(.22):
        step(q, jaw_open)
        lowest_after_opening = min(lowest_after_opening, float(data.xpos[trial.apple, 2]))
    for fraction in smooth_frames(2.30):
        step(at(progress * (1 - fraction)), jaw_open)
    for _ in smooth_frames(.45):
        step(REST, jaw_open)
    return dict(placement_roll_deg=roll_deg, release_floor_support_n=support, release_floor_clearance_m=clearance,
                release_floor_supported=support > .08 and abs(end_z_velocity) < .025,
                controlled_touchdown=gripped_at_start and touchdown_speed is not None
                    and touchdown_speed < .10 and longest_contact_free * dt <= .012,
                touchdown_speed_m_s=touchdown_speed, contact_free_s=longest_contact_free * dt,
                release_vertical_speed_m_s=end_z_velocity, release_time_s=release_time,
                release_xyz_m=release_xyz.tolist(), release_normals_n=release_normals,
                post_open_descent_m=float(release_xyz[2] - lowest_after_opening))
