import unittest

import numpy as np

from harness.isolate import Camera
from perception import ORCHARD_DIAMETER_SCALE, Anchor, anchor_from_mask, associate


class TestPerception(unittest.TestCase):
    def test_depth_sphere_in_camera_and_world_coordinates(self):
        width, height, focal = 160, 120, 280
        cx, cy = 79.5, 59.5
        y, x = np.indices((height, width))
        rays = np.stack(((x - cx) / focal, (y - cy) / focal, np.ones(x.shape)), axis=-1)
        center = np.array([0.04, 0.01, 0.65])
        radius = 0.029
        a = np.square(rays).sum(axis=-1)
        b = rays @ center
        c = center @ center - radius * radius
        mask = b * b > a * c
        z = np.zeros(mask.shape)
        z[mask] = (b[mask] - np.sqrt(b[mask] ** 2 - a[mask] * c)) / a[mask]
        translation = np.array([0.1, 0.0, 0.15])
        transform = np.eye(4)
        transform[:3, 3] = translation
        camera = Camera(focal, focal, cx, cy, transform)
        for depth, kind in ((z, 'z'), (z * np.sqrt(a), 'radial')):
            anchor = anchor_from_mask(mask, depth, camera, depth_kind=kind)
            self.assertIsNotNone(anchor)
            np.testing.assert_allclose(anchor.center_m, center - translation, atol=1e-6)
            self.assertAlmostEqual(anchor.diameter_mm, 58, places=4)
            calibrated = anchor_from_mask(mask, depth, camera, depth_kind=kind,
                                          diameter_scale=ORCHARD_DIAMETER_SCALE)
            self.assertEqual(calibrated.center_m, anchor.center_m)
            self.assertEqual(calibrated.residual_m, anchor.residual_m)
            self.assertAlmostEqual(calibrated.diameter_mm, 58 * ORCHARD_DIAMETER_SCALE, places=4)

    def test_assignment_uses_alternate_slot_when_required(self):
        first = Anchor((0.035, 0, 0), 50, 0)
        second = Anchor((-0.042, 0, 0), 58, 0)
        self.assertEqual(associate([first, second], {'1': (0, 0, 0), '2': (0.077, 0, 0)}),
                         {'1': second, '2': first})
