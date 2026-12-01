"""CPU-only integration checks; run with python -B tests/test_physttt.py."""
import json
import logging
from pathlib import Path
import sys
from threading import Thread
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch
import urllib.error
import urllib.request

import numpy as np

SOURCE = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(SOURCE), str(SOURCE / 'runtime'), str(SOURCE.parents[2] / 'harvest_agent/v33')]
import pi05_policy as policy
import vla_executor as executor
from harness.isolate import Camera
from recovery import RecoveryConfig
_original_path = sys.path[:]
import run
sys.path[:] = _original_path


class PolicyTests(unittest.TestCase):
    def setUp(self):
        self.rgb = np.zeros((256, 256, 3), dtype=np.uint8)
        self.state = np.arange(8, dtype=np.float32) / 10
        self.fields = dict(target_center_m=[.1, -.15, .7], target_radius_m=.032,
            neighbors=[[[.2, -.1, .72], .03]], prev_state_8=(self.state - .01).tolist(),
            is_occluded=True, contact_active=False)
        self.model = SimpleNamespace(predict=Mock(return_value=np.zeros((20, 8), np.float32)))
        self.server = policy.ThreadingHTTPServer(('127.0.0.1', 0), policy.make_policy_handler(
            self.model, dict(use_physttt=True, use_rel_prefix=True, use_ph_fm=True)))
        self.thread = Thread(target=self.server.serve_forever, daemon=True)
        self.thread.start()
        self.url = f'http://127.0.0.1:{self.server.server_port}'
        self.client = policy.Pi05PolicyClient(self.url)
        self.opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))

    def tearDown(self):
        self.server.shutdown()
        self.server.server_close()
        self.thread.join()

    def post_json(self, **fields):
        body = dict(env_rgb=self.rgb.tolist(), wrist_rgb=self.rgb.tolist(), state=self.state.tolist(), **fields)
        req = urllib.request.Request(self.url + '/infer', data=json.dumps(body).encode(),
                                     headers={'Content-Type': 'application/json'})
        return self.opener.open(req, timeout=5)

    def test_binary_client_and_health(self):
        self.assertTrue(self.client.health()['use_physttt'])
        self.assertTrue(self.client.use_physttt)
        actions = self.client.predict(self.rgb, self.rgb, self.state, **self.fields)
        self.assertEqual(actions.shape, (20, 8))
        args, kwargs = self.model.predict.call_args
        np.testing.assert_array_equal(args[2], self.state)
        for key, value in self.fields.items():
            self.assertEqual(kwargs[key], value)

    def test_json_fields_and_no_shared_history(self):
        with self.post_json(**self.fields) as response:
            self.assertEqual(response.status, 200)
        self.assertEqual(self.model.predict.call_args.kwargs['neighbors'], self.fields['neighbors'])
        with self.post_json() as response:
            self.assertEqual(response.status, 200)
        kw = self.model.predict.call_args.kwargs
        self.assertIsNone(kw['prev_state_8'])
        self.assertEqual(kw['neighbors'], [])
        self.assertFalse(kw['is_occluded'])
        self.assertIsNone(kw['contact_active'])

    def test_invalid_observations_return_400(self):
        for bad in [dict(prev_state_8=[0]), dict(target_center_m=[0, 0, float('nan')]),
                    dict(neighbors=[[[0, 0, 0], -1]]), dict(contact_active='false')]:
            with self.subTest(bad=bad), patch.object(logging, 'exception'):
                with self.assertRaises(urllib.error.HTTPError) as error:
                    self.post_json(**bad)
                self.assertEqual(error.exception.code, 400)
        self.model.predict.assert_not_called()

    def test_legacy_server_ignores_optional_fields(self):
        self.server.RequestHandlerClass = policy.make_policy_handler(self.model, {})
        self.assertFalse(self.client.health().get('use_physttt', False))
        self.assertFalse(self.client.use_physttt)
        self.client.predict(self.rgb, self.rgb, self.state, target_center_m=[.1, .2, .3], target_radius_m=.03)
        self.assertEqual(self.model.predict.call_args.kwargs, dict(skill='S', num_steps=None, seed=0))

    def test_launcher_preserves_existing_modes(self):
        for mode in ('vanilla', 'geo_ph', 'ph_only', 'physttt'):
            with self.subTest(mode=mode):
                args = SimpleNamespace(policy_mode=mode, geo_stats=Path('/observed/geo_stats.json'))
                command = run.policy_command(args, Path('/weights/20000'), Path('/assets'))
                self.assertEqual(command[0], str(run.VENDOR / '.venv/bin/python'))
                self.assertEqual(command[command.index('--checkpoint') + 1], '/weights/20000')
                self.assertEqual(command[command.index('--assets') + 1], '/assets')
                self.assertEqual('--no-geo-adarms' in command, mode == 'ph_only')
                self.assertEqual('--policy-mode' in command, mode == 'physttt')
                self.assertEqual('--geo-stats' in command, mode != 'vanilla')
                if mode != 'vanilla':
                    self.assertEqual(command[command.index('--geo-stats') + 1], str(args.geo_stats))
                expected_script = (run.SOURCE / 'runtime/pi05_policy.py' if mode in ('vanilla', 'physttt') else
                    run.ROOT.parent / 'memharvest_v33_geo_ph_pi05_20261127/source/pi05_geo_policy.py')
                self.assertEqual(command[2], str(expected_script))
        command = run.policy_command(SimpleNamespace(policy_mode='physttt', geo_stats=None), Path('/weights'), Path('/assets'))
        self.assertEqual(command[command.index('--geo-stats') + 1], '/assets/geo_stats.json')


class ObservableExecutorTests(unittest.TestCase):
    def setUp(self):
        self.ex = executor.VlaOrchardExecutor.__new__(executor.VlaOrchardExecutor)
        self.ex.policy = SimpleNamespace(use_physttt=True, predict=Mock(return_value=np.zeros((20, 8))))
        self.ex.perceptor = object()
        self.ex._active_target = 'target'
        self.ex._perceived_anchors = {'target': ((0., 0., 1.), .1), 'neighbor': ((.2, 0., 1.), .03)}
        self.ex._prev_raw_state_8 = None
        self.raw = np.arange(8, dtype=np.float32) / 10
        self.ex.current_state_8 = lambda: self.raw.copy()
        class NoTruth:
            def __getattr__(self, name):
                raise AssertionError(f'Simulator truth accessed: {name}')
            def __getitem__(self, key):
                raise AssertionError(f'Scene layout accessed: {key}')
        self.ex.model = self.ex.data = self.ex.interaction = self.ex.setting = NoTruth()
        self.ex._mj = object()
        self.cam = Camera(fx=100, fy=100, cx=32, cy=32, world_to_camera=np.eye(4))
        self.rgb = np.zeros((64, 64, 3), np.uint8)

    def predict(self, depth=.91, skill='S', forces=(0., 0.)):
        with patch.object(executor, 'contact_readings', return_value=(forces, 0., None)):
            return self.ex._predict_physttt(self.rgb, self.rgb, np.full((64, 64), depth), self.cam, skill=skill, seed=0)

    def test_observable_neighbors_history_and_home(self):
        self.predict()
        kw = self.ex.policy.predict.call_args.kwargs
        self.assertEqual(kw['neighbors'], [[[.2, 0., 1.], .03]])
        self.assertEqual(kw['target_center_m'], (0., 0., 1.))
        self.assertIsNone(kw['prev_state_8'])
        self.assertFalse(kw['is_occluded'])
        previous = self.raw.copy()
        self.raw += .01
        self.predict(depth=.6, skill='R', forces=(.3, 0.))
        kw = self.ex.policy.predict.call_args.kwargs
        np.testing.assert_array_equal(kw['prev_state_8'], previous)
        self.assertTrue(kw['is_occluded'])
        self.assertTrue(kw['contact_active'])
        self.assertEqual(kw['skill'], 'R')

    def test_missing_observation_does_not_use_nominal_layout(self):
        self.ex._perceived_anchors.pop('target')
        self.predict()
        kw = self.ex.policy.predict.call_args.kwargs
        self.assertIsNone(kw['target_center_m'])
        self.assertTrue(kw['is_occluded'])
        self.ex.perceptor = None
        with self.assertRaisesRegex(RuntimeError, 'online perceptor'):
            self.predict()

    def test_new_cycle_and_refresh_reset_history(self):
        self.ex._prev_raw_state_8 = self.raw.copy()
        self.ex._placement_blocked = False
        self.ex._perceived_anchors = {}
        self.ex.initial_observation = Mock(side_effect=RuntimeError('observation boundary'))
        with self.assertRaisesRegex(RuntimeError, 'observation boundary'):
            next(self.ex.pick('target', 2))
        self.assertIsNone(self.ex._prev_raw_state_8)
        self.ex._prev_raw_state_8 = self.raw.copy()
        self.ex.recovery_config = RecoveryConfig(refresh=False)
        self.ex.refresh_target('target')
        self.assertIsNone(self.ex._prev_raw_state_8)

    def test_reobserve_retry_resets_history(self):
        self.ex._prev_raw_state_8 = self.raw.copy()
        self.ex.render_sensors = lambda: (self.rgb, np.ones((64, 64)), self.rgb, self.cam)
        self.ex.data = SimpleNamespace(site_xpos=np.array([[0., 0., .5]]))
        self.ex.tcp_site = 0
        self.ex._retry_budget_remaining = True
        self.ex.recovery_config = RecoveryConfig(diagnosis=False)
        self.ex.recovery_log = []
        self.ex.cycle = 1
        action, _ = self.ex._diagnose('target', 'approach', 'stagnation', [], contact=False, step=100)
        self.assertEqual(action, 'reobserve_retry')
        self.assertIsNone(self.ex._prev_raw_state_8)


if __name__ == '__main__':
    unittest.main()
