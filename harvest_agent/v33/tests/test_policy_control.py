"""Prevent scripted arm/jaw commands from silently re-entering VLA execution."""

from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch
import numpy as np

from gripper_geometry import configure_gripper
from receipts import GripperReceiptTracker
from vla_executor import VlaOrchardExecutor


class PolicyControlTests(unittest.TestCase):
    def test_only_near_floor_release_can_wait_for_scale_confirmation(self):
        for clearance in (.001, .1):
            tracker = GripperReceiptTracker('fruit', 1, {}, np.zeros(3), .1, .1)
            for _ in range(3):
                tracker.step(np.zeros(3), .027, .014, pad_forces=(3., 3.), basket_support_n=0.)
            tracker.step(np.zeros(3), .04, .04, pad_forces=(0., 0.), basket_support_n=0.,
                         release_clearance_m=clearance)
            if clearance < .01:
                self.assertFalse(tracker.released)
                tracker.step(np.zeros(3), .04, .04, pad_forces=(0., 0.), basket_support_n=1.,
                             release_clearance_m=clearance)
                self.assertTrue(tracker.released_in_basket)
            else:
                self.assertTrue(tracker.released)
                self.assertFalse(tracker.released_in_basket)

    def test_tactile_hold_is_not_aborted_by_small_jaw_width(self):
        tracker = GripperReceiptTracker('fruit', 1, {'fruit': np.zeros(3)}, np.zeros(3), .1, .1)
        for _ in range(5):
            result = tracker.step(np.zeros(3), .017, .013,
                                  pad_forces=(3., 3.), basket_support_n=0.)
            self.assertIsNone(result)
        self.assertTrue(tracker.hold_confirmed)
        self.assertFalse(tracker.hold_lost)
        self.assertIsNone(tracker.step(np.zeros(3), .013, .013,
                                      pad_forces=(0., 0.), basket_support_n=0.))
        self.assertEqual(tracker.step(np.zeros(3), .013, .013,
                                      pad_forces=(0., 0.), basket_support_n=0.), 'hold_lost')

    def test_releasing_over_basket_requires_measured_support(self):
        for load, expected in ((0., False), (1., True)):
            tracker = GripperReceiptTracker('fruit', 1, {}, np.zeros(3), .1, .1)
            for _ in range(3):
                tracker.step(np.zeros(3), .027, .014, pad_forces=(3., 3.), basket_support_n=0.)
            tracker.step(np.zeros(3), .04, .04, pad_forces=(0., 0.), basket_support_n=load)
            self.assertTrue(tracker.released)
            self.assertEqual(tracker.released_in_basket, expected)

    def test_home_uses_predicted_jaw_and_does_not_add_a_scripted_fallback(self):
        action = np.r_[np.arange(7) / 10, -.4].astype(np.float32)
        commands = []
        robot = SimpleNamespace(
            _at_rest=lambda: False, data=SimpleNamespace(qpos=np.zeros(9)), arm=list(range(7)),
            setting={'slots': []}, _perceived_anchors={}, radius_padding_m=0., stem_extension_m=0.,
            max_home_steps=2, execute_steps=4, frame_callback=None, seed=1, cycle=1, smooth_alpha=1.,
            policy=SimpleNamespace(predict=Mock(return_value=np.stack([action, action]))),
            render_sensors=lambda: (np.zeros((256, 256, 3), dtype=np.uint8), None, None, None),
            current_state_8=lambda: np.zeros(8),
            _step_physics=lambda q, jaw: commands.append((q.copy(), jaw)),
        )
        with patch('vla_executor.isolate', side_effect=lambda rgb, *a, **kw: (rgb, None)):
            self.assertEqual(VlaOrchardExecutor._run_home_policy(robot), 2)
        self.assertEqual(len(commands), 2)
        for q, jaw in commands:
            np.testing.assert_allclose(q, action[:7])
            self.assertAlmostEqual(jaw, .012, places=6)
        self.assertEqual(robot.policy.predict.call_args.kwargs['skill'], 'R')

    def test_settling_preserves_the_last_policy_command(self):
        control = np.arange(9, dtype=float)
        before = control.copy()
        step = Mock()
        robot = SimpleNamespace(data=SimpleNamespace(ctrl=control), interaction=SimpleNamespace(step=step))
        VlaOrchardExecutor.hold_rest(robot, 3)
        np.testing.assert_array_equal(control, before)
        self.assertEqual(step.call_count, 3)

    def test_blocked_contact_prevents_home_or_additional_settling(self):
        robot = SimpleNamespace(_placement_blocked=True)
        self.assertEqual(VlaOrchardExecutor._run_home_policy(robot), 0)
        VlaOrchardExecutor.hold_rest(robot, 10)
        with self.assertRaisesRegex(RuntimeError, 'holding'):
            list(VlaOrchardExecutor.pick(robot, 'next', 2))

    def test_shape_variant_keeps_inner_surface_and_recomputes_positive_inertia(self):
        pads = {side: SimpleNamespace(size=np.array([.004, .022, .011]),
                                     pos=np.array([sign*.004, .022, 0.]), friction=np.array([1.85,.038,.002]))
                for side, sign in (('left', -1), ('right', 1))}
        bodies = {side: SimpleNamespace(mass=.03) for side in pads}
        spec = SimpleNamespace(geom=lambda name: pads[name.removeprefix('pad_')],
                               body=lambda name: bodies[name.removeprefix('finger_')])
        configure_gripper(spec, 'wide_friction')
        for side in pads:
            self.assertAlmostEqual(abs(pads[side].pos[0]) - pads[side].size[0], 0.)
            self.assertTrue(np.all(bodies[side].inertia > 0))
            self.assertGreater(bodies[side].mass, .03)
        with self.assertRaises(ValueError):
            configure_gripper(spec, 'unsupported')


if __name__ == '__main__':
    unittest.main()
