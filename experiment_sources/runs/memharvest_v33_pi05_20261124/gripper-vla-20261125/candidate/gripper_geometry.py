"""EG2 contact-pad variants; all motion and opening remain policy outputs."""

import numpy as np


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
