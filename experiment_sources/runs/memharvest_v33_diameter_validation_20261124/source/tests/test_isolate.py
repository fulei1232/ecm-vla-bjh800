import unittest

import numpy as np

from harness.isolate import Camera, Slot, isolate


class TestIsolation(unittest.TestCase):
    def setUp(self):
        self.rgb = np.full((101, 101, 3), (23, 93, 47), dtype=np.uint8)
        self.rgb[43:58, 43:58] = (210, 35, 40)
        self.depth = np.ones((101, 101))
        self.camera = Camera(100, 100, 50, 50, np.eye(4))

    def test_local_fill_and_foreground(self):
        self.depth[49, 49] = 0.65
        arm = np.zeros(self.depth.shape, dtype=bool)
        arm[51, 51] = True
        rgb, changed = isolate(self.rgb, self.depth, self.camera, [Slot((0, 0, 1), 0.11)],
                               depth_kind='z', arm_mask=arm)
        np.testing.assert_array_equal(rgb[50, 50], [23, 93, 47])
        np.testing.assert_array_equal(rgb[49, 49], self.rgb[49, 49])
        np.testing.assert_array_equal(rgb[51, 51], self.rgb[51, 51])
        self.assertFalse(changed[49, 49] or changed[51, 51] or changed[0, 0])
        np.testing.assert_array_equal(self.rgb[50, 50], [210, 35, 40])

    def test_z_and_radial_agree_off_axis(self):
        y, x = np.indices(self.depth.shape)
        factor = np.sqrt(1 + ((x - 50) / 100)**2 + ((y - 50) / 100)**2)
        self.depth[49:52, 81] = 0.80
        self.depth[49:52, 82] = 0.97
        slots = [Slot((0.32, 0, 1), 0.08, (0.32, -0.09, 1))]
        _, z_mask = isolate(self.rgb, self.depth, self.camera, slots, depth_kind='z', fill_mode='fixed')
        _, radial_mask = isolate(self.rgb, self.depth * factor, self.camera, slots, depth_kind='radial',
                                 fill_mode='fixed')
        np.testing.assert_array_equal(z_mask, radial_mask)
        self.assertFalse(z_mask[50, 81])
        self.assertTrue(z_mask[50, 82])
        self.assertTrue(z_mask[37, 82])

    def test_no_visible_non_targets(self):
        rgb, mask = isolate(self.rgb, self.depth, self.camera, [Slot((0, 0, -2), 0.1), Slot((20, 0, 1), 0.1)],
                            depth_kind='z')
        np.testing.assert_array_equal(rgb, self.rgb)
        self.assertFalse(mask.any())

    def test_invalid_depth_can_be_erased(self):
        self.depth[50, 50] = np.nan
        _, mask = isolate(self.rgb, self.depth, self.camera, [Slot((0, 0, 1), 0.08)], depth_kind='z')
        self.assertTrue(mask[50, 50])


if __name__ == '__main__':
    unittest.main()
