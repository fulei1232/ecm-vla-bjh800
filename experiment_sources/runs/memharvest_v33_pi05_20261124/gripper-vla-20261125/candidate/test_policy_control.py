"""Prevent scripted arm/jaw commands from silently re-entering VLA execution."""

from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch
import numpy as np

from gripper_geometry import configure_gripper
from vla_executor import VlaOrchardExecutor


class PolicyControlTests(unittest.TestCase):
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
