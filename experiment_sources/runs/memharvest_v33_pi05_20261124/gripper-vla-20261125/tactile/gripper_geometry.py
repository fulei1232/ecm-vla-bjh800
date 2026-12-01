"""EG2 contact-pad variants; all motion and opening remain policy outputs."""

import numpy as np


def contact_readings(model, data, mj):
    """Pad force and basket-scale signals without fruit identities or poses."""
    pads = {model.geom(f'pad_{side}').id: i for i, side in enumerate(('left', 'right'))}
    floor = model.geom('basket_floor').id
    forces = np.zeros(2)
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
        if floor in (a, b) and model.geom_contype[b if a == floor else a] != 1:
            load += normal * abs(float(contact.frame[2]))
    return tuple(map(float, forces)), load


def configure_gripper(spec, design='stock'):
    if design not in ('stock', 'friction', 'wide', 'wide_friction'):
        raise ValueError(f'Unknown gripper design: {design}')
    for side in ('left', 'right'):
        pad = spec.geom(f'pad_{side}')
        if design in ('friction', 'wide_friction'):
            # Simulation material candidate; requires measured friction before hardware use.
            pad.friction = (2.4, .045, .003)
        if design in ('wide', 'wide_friction'):
            finger = spec.body(f'finger_{side}')
            previous_volume = float(np.prod(pad.size))
            pad.size = (.004, .025, .016)
            finger.mass *= float(np.prod(pad.size)) / previous_volume
            # Box inertia in the finger frame, with unchanged attachment and inner face.
            x, y, z = 2 * np.asarray(pad.size)
            finger.ipos = pad.pos
            finger.iquat = (1, 0, 0, 0)
            finger.inertia = finger.mass / 12 * np.array([y*y + z*z, x*x + z*z, x*x + y*y])
