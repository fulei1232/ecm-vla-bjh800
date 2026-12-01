"""EG2 contact-pad variants; all motion and opening remain policy outputs."""

import numpy as np


def pad_sides(model):
    return {i: side_index for i in range(model.ngeom)
            for side_index, side in enumerate(('left', 'right'))
            if model.geom(i).name == f'pad_{side}' or model.geom(i).name.startswith(f'pad_{side}_rim_')}


def contact_readings(model, data, mj):
    """Pad force and basket-scale signals without fruit identities or poses."""
    pads = pad_sides(model)
    floor = model.geom('basket_floor').id
    forces = np.zeros(2)
    positions = np.zeros((2, 3))
    load = 0.
    buffer = np.zeros(6)
    for index, contact in enumerate(data.contact[:data.ncon]):
        if contact.efc_address < 0:
            continue
        a, b = map(int, contact.geom)
        if a not in pads and b not in pads and floor not in (a, b):
            continue
        mj.mj_contactForce(model, data, index, buffer)
        normal = max(0., float(buffer[0]))
        for geom in (a, b):
            if geom in pads:
                forces[pads[geom]] += normal
                positions[pads[geom]] += normal * contact.pos
        if floor in (a, b) and model.geom_contype[b if a == floor else a] != 1:
            load += normal * abs(float(contact.frame[2]))
    center = (positions / forces[:, None]).mean(axis=0) if min(forces) >= .08 else None
    return tuple(map(float, forces)), load, center


def configure_gripper(spec, design='stock'):
    if design not in ('stock', 'friction', 'wide', 'wide_friction', 'cradle'):
        raise ValueError(f'Unknown gripper design: {design}')
    for side in ('left', 'right'):
        pad = spec.geom(f'pad_{side}')
        if design in ('friction', 'wide_friction', 'cradle'):
            # Simulation material candidate; requires measured friction before hardware use.
            pad.friction = (2.4, .045, .003)
        if design in ('wide', 'wide_friction', 'cradle'):
            finger = spec.body(f'finger_{side}')
            previous_volume = float(np.prod(pad.size))
            pad.size = (.004, .025, .016)
            finger.mass *= float(np.prod(pad.size)) / previous_volume
            # Box inertia in the finger frame, with unchanged attachment and inner face.
            x, y, z = 2 * np.asarray(pad.size)
            finger.ipos = pad.pos
            finger.iquat = (1, 0, 0, 0)
            finger.inertia = finger.mass / 12 * np.array([y*y + z*z, x*x + z*z, x*x + y*y])
        if design == 'cradle':
            import mujoco as mj

            # Rounded perimeter protrudes 3 mm into the jaw, with 74 mm open clearance.
            parts = [(float(finger.mass), np.array(finger.ipos), np.array(finger.inertia))]
            for axis, offsets, half_length, direction in (
                ('z', (-.013, .013), .019, 1), ('y', (-.022, .022), .010, 2),
            ):
                for k, offset in enumerate(offsets):
                    pos = np.array([0., pad.pos[1], 0.])
                    pos[2 if axis == 'z' else 1] += offset
                    radius = .003
                    quat = (2**-.5, 2**-.5, 0, 0) if direction == 1 else (1, 0, 0, 0)
                    finger.add_geom(name=f'pad_{side}_rim_{axis}{k}', type=mj.mjtGeom.mjGEOM_CAPSULE,
                                    pos=pos, quat=quat, size=(radius, half_length, 0),
                                    contype=pad.contype, conaffinity=pad.conaffinity, condim=pad.condim,
                                    friction=pad.friction, priority=pad.priority, solref=pad.solref,
                                    solimp=pad.solimp, rgba=pad.rgba, material=pad.material, group=pad.group,
                                    mass=0)
                    cylinder_mass = 1100 * np.pi * radius**2 * 2 * half_length
                    sphere_mass = 1100 * 4/3 * np.pi * radius**3
                    axial = (.5 * cylinder_mass + .4 * sphere_mass) * radius**2
                    lateral = cylinder_mass * (3*radius**2 + 4*half_length**2)/12
                    lateral += sphere_mass * (.4*radius**2 + half_length**2 + .75*half_length*radius)
                    inertia = np.full(3, lateral)
                    inertia[direction] = axial
                    parts.append((cylinder_mass + sphere_mass, pos, inertia))
            total = sum(mass for mass, _, _ in parts)
            center = sum(mass*pos for mass, pos, _ in parts)/total
            inertia = np.zeros(3)
            for mass, pos, moment in parts:
                displacement = pos-center
                inertia += moment + mass * (displacement @ displacement - displacement**2)
            finger.mass, finger.ipos, finger.inertia = total, center, inertia
