"""CPU runtime/HTTP regressions. Run with python -B tests/test_seq_physttt_runtime.py."""
import ast
from concurrent.futures import ThreadPoolExecutor
from contextlib import redirect_stderr, redirect_stdout
from copy import deepcopy
from dataclasses import asdict
import io
import inspect
import json
import logging
from pathlib import Path
import sys
import tempfile
from threading import Lock, Thread
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch
import urllib.error
import urllib.request

import numpy as np

SOURCE = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(SOURCE), str(SOURCE / 'runtime'), str(SOURCE / 'tests'),
               str(SOURCE.parents[2] / 'harvest_agent/v33')]
import pi05_policy as policy
import vla_executor as executor
from recovery import RecoveryConfig
from receipts import ReceiptThresholds
from harness.isolate import Camera
_original_path = sys.path[:]
import run
sys.path[:] = _original_path
from test_depth_noise import evaluate, ANCHORS, SEED


def encoder_module():
    """Execute only the real numpy encoders; no JAX/GPU is needed for unit tests."""
    root = Path('/media/fulei/fuleivla/ecm_vla/runs') / policy.MODEL_RUNS['seq_physttt'] / 'source'
    namespace = dict(np=np)
    for filename, names in [
        ('phys_ttt_reference.py', {'PHYSICAL_DIM', 'BASKET_POS_M', '_RM75_LINKS',
                                  '_quat_to_mat', 'rm75_fk', 'encode_physttt_state'}),
        ('seq_physttt_pi0.py', {'PROPRIO_DIM', 'ANCHOR_CHANNELS', 'encode_frame', 'pooled_rgb'})]:
        tree = ast.parse((root / filename).read_text())
        nodes = []
        for node in tree.body:
            ids = {n.id for n in ast.walk(node) if isinstance(n, ast.Name) and isinstance(n.ctx, ast.Store)} if isinstance(node, ast.Assign) else set()
            if getattr(node, 'name', None) in names or ids & names:
                nodes.append(node)
        exec(compile(ast.Module(nodes, type_ignores=[]), filename, 'exec'), namespace)
    return SimpleNamespace(**namespace)


def fake_local():
    p = policy.Pi05LocalPolicy.__new__(policy.Pi05LocalPolicy)
    p.use_seq_physttt = p.use_observed_state = p.use_physttt = p.use_self_check = True
    p.num_steps = 10
    p.stats = policy.QuantileStats(np.zeros(8), np.ones(8), np.zeros(8), np.ones(8))
    p.geo_stats = dict(center_mean=[0, 0, 0], center_std=[1, 1, 1], radius_mean=.03, radius_std=.005)
    p._seq_module = encoder_module()
    p._jnp = np
    p._jax = SimpleNamespace(random=SimpleNamespace(key=lambda seed: seed))
    p._model_api = SimpleNamespace(Observation=SimpleNamespace)
    p.encoder = SimpleNamespace(tokenize=lambda *a: (np.zeros(64, np.int32), np.zeros(64, bool)))
    p.model = object()
    p._initial_memory = np.full((1, 64, 64), .02, np.float32)
    p._session_memory = {}
    p._memory_lock = Lock()
    p.inputs = []

    def sample(model, key, obs, frame, previous, reset, steps):
        p.inputs.append((previous.copy(), reset.copy(), deepcopy(frame)))
        # Deterministic recurrence exposes lost updates, cross-session mixing and resets.
        memory = previous * np.float32(.9) + np.float32(.01 + (float(frame['proprio'].sum()) + float(frame['state'].sum())) * .0001)
        checks = dict(gamma_vis=np.array([[.35]]), p_safe_close=np.array([.8]),
                      p_phase=np.array([.2]), d_pred=np.array([.1]))
        return np.full((1, 20, 32), memory.mean(), np.float32), memory, checks
    p._sample_seq = Mock(side_effect=sample)
    return p


class CliConfigTests(unittest.TestCase):
    def test_all_modes_and_defaults(self):
        for mode in ('vanilla', 'ph_only', 'geo_ph', *policy.CUSTOM_MODES):
            args = run.parse_args(['--policy-mode', mode])
            self.assertEqual(args.policy_mode, mode)
            self.assertFalse(args.neural_close_guard)
        self.assertEqual(run.parse_args([]).policy_mode, 'vanilla')

    def test_custom_server_cli_and_launcher(self):
        for mode in policy.CUSTOM_MODES:
            args = run.parse_args(['--policy-mode', mode])
            cmd = run.policy_command(args, Path('/weights/20000'), Path('/assets'))
            parsed = policy.parse_args(cmd[3:])
            self.assertEqual(parsed.policy_mode, mode)
            self.assertEqual(parsed.geo_stats, Path('/assets/geo_stats.json'))

    def test_guard_passthrough(self):
        args = run.parse_args(['--policy-mode', 'seq_physttt', '--neural-close-guard'])
        worker = evaluate.parse_args(run.evaluation_command(args, 0, SOURCE)[3:])
        self.assertTrue(worker.neural_close_guard)
        self.assertFalse(evaluate.parse_args(run.evaluation_command(run.parse_args([]), 0, SOURCE)[3:]).neural_close_guard)

    def test_guard_rejects_non_self_check_modes(self):
        for mode in ('vanilla', 'geo_ph', 'ph_only', 'physttt', 'rel_only', 'physttt_nogate'):
            with self.subTest(mode=mode), redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
                run.parse_args(['--policy-mode', mode, '--neural-close-guard'])

    def test_exact_model_config(self):
        module = SimpleNamespace(PhysTTTPi0Config=Mock(), SeqPhysTTTPi0Config=Mock())
        for mode in policy.CUSTOM_MODES:
            policy.custom_config(module, mode)
            if mode in ('seq_physttt', 'seq_physttt_v2', 'seq_physttt_v3'):
                self.assertEqual(module.SeqPhysTTTPi0Config.call_args.kwargs,
                                 dict(pi05=True, action_horizon=20, max_token_len=64))
            else:
                kwargs = module.PhysTTTPi0Config.call_args.kwargs
                self.assertEqual(kwargs['use_physttt'], mode != 'rel_only')
                self.assertTrue(kwargs['use_rel_prefix'] and kwargs['use_ph_fm'])
                self.assertEqual(kwargs.get('disable_vis_gate', False), mode == 'physttt_nogate')

    def test_health_metadata(self):
        self.assertEqual(policy.mode_metadata('vanilla'), {})
        rel = policy.mode_metadata('rel_only')
        self.assertFalse(rel['use_physttt'])
        self.assertTrue(rel['use_rel_prefix'] and rel['use_ph_fm'])
        self.assertTrue(policy.mode_metadata('physttt_nogate')['disable_vis_gate'])
        seq = policy.mode_metadata('seq_physttt')
        self.assertEqual(seq['arch'], 'SeqPhysTTT-SelfCheck-pi0.5')
        self.assertTrue(seq['use_seq_physttt'] and seq['use_self_check'])


class MemoryTests(unittest.TestCase):
    def setUp(self):
        self.p = fake_local()
        self.rgb = np.zeros((256, 256, 3), np.uint8)
        self.raw = np.arange(8, dtype=np.float32) / 10
        self.fields = dict(target_center_m=[.1, -.1, .7], target_radius_m=.03,
                           neighbors=[[[.2, .1, .6], .025]])

    def infer(self, sid='one', **kwargs):
        return self.p.predict(self.rgb, self.rgb, self.raw, session_id=sid, **(self.fields | kwargs))

    def test_memory_evolves_and_reset_is_bit_exact(self):
        first = self.infer(reset_memory=True)
        w1 = self.p._session_memory['one'].copy()
        self.infer()
        self.assertFalse(np.array_equal(w1, self.p._session_memory['one']))
        reset = self.infer(reset_memory=True)
        np.testing.assert_array_equal(self.p.inputs[-1][0], self.p._initial_memory)
        np.testing.assert_array_equal(w1, self.p._session_memory['one'])
        np.testing.assert_array_equal(first['actions'], reset['actions'])
        self.assertEqual(first['self_check'], reset['self_check'])

    def test_concurrent_sessions_match_independent_sequences(self):
        def worker(sid):
            for _ in range(8):
                self.infer(sid)
            return self.p._session_memory[sid].copy()
        with ThreadPoolExecutor(2) as pool:
            a, b = list(pool.map(worker, ['a', 'b']))
        np.testing.assert_array_equal(a, b)
        self.assertFalse(np.shares_memory(self.p._session_memory['a'], self.p._session_memory['b']))
        saved = b.copy()
        self.infer('a', reset_memory=True)
        np.testing.assert_array_equal(saved, self.p._session_memory['b'])

    def test_same_session_concurrent_updates_are_atomic(self):
        with ThreadPoolExecutor(2) as pool:
            list(pool.map(lambda _: self.infer('shared'), range(10)))
        for _ in range(10):
            self.infer('sequential')
        np.testing.assert_array_equal(self.p._session_memory['shared'], self.p._session_memory['sequential'])

    def test_invalid_output_does_not_commit_memory(self):
        self.infer()
        before = self.p._session_memory['one'].copy()
        self.p._sample_seq.side_effect = None
        self.p._sample_seq.return_value = (np.full((1, 20, 32), np.nan), before + 1,
            dict(gamma_vis=.5, p_safe_close=.5, p_phase=.5, d_pred=.1))
        with self.assertRaisesRegex(ValueError, 'actions'):
            self.infer()
        np.testing.assert_array_equal(before, self.p._session_memory['one'])

    def test_missing_session_and_non_boolean_reset_rejected(self):
        for sid, reset in [(None, False), ('', False), (' ', False), ('a'*129, False), ('a', 'false')]:
            with self.subTest(sid=sid), self.assertRaises(ValueError):
                self.infer(sid, reset_memory=reset)
        self.p._sample_seq.assert_not_called()

    def test_visible_frame_matches_training_encoder(self):
        self.infer(prev_state_8=self.raw.tolist())
        frame = self.p.inputs[-1][2]
        state, proprio = self.p._seq_module.encode_frame(
            policy.normalize_state(self.raw, self.p.stats), self.raw, self.raw,
            dict(center_m=self.fields['target_center_m'], radius_m=.03, neighbors=self.fields['neighbors']),
            'S', self.p.geo_stats)
        np.testing.assert_array_equal(frame['state'][0], state)
        np.testing.assert_array_equal(frame['proprio'][0], proprio)
        np.testing.assert_array_equal(frame['visual'][0], -np.ones(96))
        self.assertEqual(frame['observed'].tolist(), [1.])

    def test_occlusion_masks_anchors_without_forcing_gate(self):
        first = self.infer()
        w1 = self.p._session_memory['one'].copy()
        for fields in [dict(is_occluded=True), dict(target_center_m=None), dict(skill='R')]:
            self.infer(**fields)
            frame = self.p.inputs[-1][2]
            np.testing.assert_array_equal(frame['state'][0, self.p._seq_module.ANCHOR_CHANNELS], 0)
            np.testing.assert_array_equal(frame['state'][0, 27:29], 0)
            self.assertEqual(frame['observed'].tolist(), [0.])
        self.assertFalse(np.array_equal(w1, self.p._session_memory['one']))
        self.assertEqual(first['self_check']['gamma_vis'], .35)

    def test_self_check_rejects_nonfinite_and_missing_values(self):
        valid = dict(gamma_vis=.5, p_safe_close=.8, p_phase=.2, d_pred=.1)
        for fields in [valid | dict(gamma_vis=np.nan), valid | dict(p_safe_close=2),
                       valid | dict(d_pred=-1), {'gamma_vis': .5}]:
            with self.assertRaises((ValueError, KeyError)):
                policy.validate_self_check(fields)


class HttpTests(unittest.TestCase):
    def setUp(self):
        MemoryTests.setUp(self)
        self.server = policy.ThreadingHTTPServer(('127.0.0.1', 0),
            policy.make_policy_handler(self.p, policy.mode_metadata('seq_physttt')))
        self.thread = Thread(target=self.server.serve_forever, daemon=True)
        self.thread.start()
        self.url = f'http://127.0.0.1:{self.server.server_port}'

    def tearDown(self):
        self.server.shutdown()
        self.server.server_close()
        self.thread.join()

    def test_binary_two_workers_and_reset(self):
        def worker(sid):
            client = policy.Pi05PolicyClient(self.url)
            self.assertTrue(client.health()['use_seq_physttt'])
            first = client.predict(self.rgb, self.rgb, self.raw, session_id=sid, reset_memory=True, **self.fields)
            client.predict(self.rgb, self.rgb, self.raw, session_id=sid, **self.fields)
            reset = client.predict(self.rgb, self.rgb, self.raw, session_id=sid, reset_memory=True, **self.fields)
            np.testing.assert_array_equal(first, reset)
            self.assertEqual(set(client.last_self_check), set(policy.SELF_CHECK_FIELDS))
            return self.p._session_memory[sid]
        with ThreadPoolExecutor(2) as pool:
            a, b = list(pool.map(worker, ['worker-a', 'worker-b']))
        np.testing.assert_array_equal(a, b)

    def test_json_and_invalid_session(self):
        body = dict(env_rgb=self.rgb.tolist(), wrist_rgb=self.rgb.tolist(), state=self.raw.tolist(),
                    session_id='json', reset_memory=True, **self.fields)
        def post(data):
            req = urllib.request.Request(self.url+'/infer', data=json.dumps(data).encode(),
                                         headers={'Content-Type': 'application/json'})
            return urllib.request.urlopen(req)
        with post(body) as response:
            result = json.load(response)
        self.assertEqual(np.asarray(result['actions']).shape, (20, 8))
        self.assertEqual(set(result['self_check']), set(policy.SELF_CHECK_FIELDS))
        for bad in [dict(session_id=None), dict(reset_memory='true')]:
            with patch.object(logging, 'exception'), self.assertRaises(urllib.error.HTTPError) as caught:
                post(body | bad)
            self.assertEqual(caught.exception.code, 400)

    def test_binary_preserves_full_precision_geometry(self):
        client = policy.Pi05PolicyClient(self.url)
        client.health()
        fields = self.fields | dict(target_center_m=[.123456789123, -.23456789123, .7123456789],
                                    target_radius_m=.028104498982429504)
        direct = self.p.predict(self.rgb, self.rgb, self.raw, session_id='json-equivalent',
                                reset_memory=True, **fields)
        binary = client.predict(self.rgb, self.rgb, self.raw, session_id='binary',
                                reset_memory=True, **fields)
        np.testing.assert_array_equal(binary, direct['actions'])
        np.testing.assert_array_equal(self.p._session_memory['binary'], self.p._session_memory['json-equivalent'])

    def test_rel_only_receives_observed_fields(self):
        fake = SimpleNamespace(predict=Mock(return_value=np.zeros((20, 8))))
        self.server.RequestHandlerClass = policy.make_policy_handler(fake, policy.mode_metadata('rel_only'))
        client = policy.Pi05PolicyClient(self.url)
        client.health()
        self.assertFalse(client.use_physttt)
        self.assertTrue(client.use_observed_state)
        client.predict(self.rgb, self.rgb, self.raw, **self.fields)
        self.assertEqual(fake.predict.call_args.kwargs['neighbors'], self.fields['neighbors'])


class ExecutorTests(unittest.TestCase):
    def make_executor(self, safe=.8, guard=True, preclose=True):
        ex = executor.VlaOrchardExecutor.__new__(executor.VlaOrchardExecutor)
        ex.session_id = 'executor'
        ex.neural_close_guard = guard
        ex.neural_vetoes = 0
        ex.self_check_trace = []
        ex._reset_policy_memory()
        checks = dict(gamma_vis=.4, p_safe_close=safe, p_phase=.2, d_pred=.1)
        ex.policy = SimpleNamespace(use_seq_physttt=True, use_observed_state=True, use_self_check=True,
            predict=Mock(return_value=np.tile([0, 0, 0, 0, 0, 0, 0, -1.], (20, 1))), last_self_check=checks)
        ex.perceptor = object()
        ex._perceived_anchors = {'target': ((0., 0., 1.), .1)}
        ex._attached_known = {'target'}
        ex._active_target = 'target'
        ex._placement_blocked = False
        ex.setting = dict(slots=[dict(id='target')])
        ex.model = SimpleNamespace(geom=lambda _: SimpleNamespace(id=0, size=np.zeros(3)))
        ex.data = SimpleNamespace(qpos=np.zeros(9), site_xpos=np.array([[0., 0., 1.]]),
                                  geom_xpos=np.zeros((1, 3)), time=0.)
        ex.arm = np.arange(7)
        ex.jaws = [7, 8]
        ex.tcp_site = 0
        ex._mj = None
        ex.current_state_8 = lambda: np.zeros(8, np.float32)
        ex.cam = Camera(fx=100, fy=100, cx=32, cy=32, world_to_camera=np.eye(4))
        rgb = np.zeros((64, 64, 3), np.uint8)
        ex.render_sensors = lambda: (rgb, np.full((64, 64), .91), rgb, ex.cam)
        ex._isolate_frame = lambda rgb, *a: (rgb, None)
        ex.BASKET = np.zeros(3)
        ex.HALF = np.ones(2)
        ex.HEIGHT = 1.
        ex.radius_padding_m = ex.stem_extension_m = 0.
        ex.thresholds = ReceiptThresholds()
        ex.recovery_config = RecoveryConfig(progress=False, diagnosis=False, detach=False,
                                            adaptive_chunks=False, preclose_guard=preclose, refresh=False)
        ex.recovery_log = []
        ex.peak_pad_force_n = 0.
        ex.seed = 0
        ex.cycle = 0
        ex.execute_steps = 4
        ex.max_pick_steps = 1
        ex.smooth_alpha = .5
        ex.frame_callback = ex.on_live_event = ex.next_instruction = None
        ex._step_physics = Mock()
        ex._run_home_policy = Mock(return_value=0)
        ex._at_rest = lambda: True
        ex.traces = []
        return ex

    def predict(self, ex, depth=None):
        rgb, measured, wrist, cam = ex.render_sensors()
        with patch.object(executor, 'contact_readings', return_value=((0., 0.), 0., None)):
            return ex._predict_physttt(rgb, wrist, measured if depth is None else depth, cam, skill='S', seed=0)

    def test_unique_session_ids_created_before_simulation(self):
        ids = []
        for _ in range(2):
            ex = executor.VlaOrchardExecutor.__new__(executor.VlaOrchardExecutor)
            with patch.object(executor, 'ensure_sim_paths', side_effect=RuntimeError('boundary')):
                with self.assertRaises(RuntimeError):
                    ex.__init__(SOURCE, SOURCE, {}, None)
            ids.append(ex.session_id)
        self.assertNotEqual(*ids)

    def test_pending_reset_sent_once_and_after_refresh(self):
        ex = self.make_executor()
        self.predict(ex)
        self.assertTrue(ex.policy.predict.call_args.kwargs['reset_memory'])
        self.predict(ex)
        self.assertFalse(ex.policy.predict.call_args.kwargs['reset_memory'])
        ex.refresh_target('target')
        self.predict(ex)
        self.assertTrue(ex.policy.predict.call_args.kwargs['reset_memory'])
        self.assertEqual(ex.policy.predict.call_args.kwargs['session_id'], 'executor')

    def test_occlusion_and_missing_anchor_use_only_observables(self):
        ex = self.make_executor()
        class NoTruth:
            def __getattr__(self, name):
                raise AssertionError('GT read: '+name)
        ex.model = ex.data = ex.interaction = ex.setting = NoTruth()
        self.predict(ex, np.full((64, 64), .6))
        self.assertTrue(ex.policy.predict.call_args.kwargs['is_occluded'])
        ex._perceived_anchors.clear()
        self.predict(ex)
        self.assertIsNone(ex.policy.predict.call_args.kwargs['target_center_m'])
        self.assertNotIn('gate_override', ex.policy.predict.call_args.kwargs)

    def test_neural_guard_bypasses_both_geometric_vetoes(self):
        ex = self.make_executor(safe=.8)
        guard = Mock(side_effect=AssertionError('legacy guard called'))
        with patch.object(executor, 'contact_readings', return_value=((0., 0.), 0., None)), \
             patch.object(executor, 'nearest_anchors', side_effect=AssertionError('distance guard called')), \
             patch.object(executor, 'target_proximity_veto', side_effect=AssertionError('distance veto called')):
            list(ex.pick('target', 1, close_guard=guard))
        guard.assert_not_called()
        ex._step_physics.assert_called_once()
        self.assertEqual(ex.neural_vetoes, 0)
        self.assertTrue(ex.policy.predict.call_args.kwargs['reset_memory'])

    def test_neural_veto_before_physics_even_without_preclose(self):
        for preclose in (True, False):
            ex = self.make_executor(safe=.49, preclose=preclose)
            guard = Mock(return_value=True)
            with patch.object(executor, 'contact_readings', return_value=((0., 0.), 0., None)):
                events = list(ex.pick('target', 1, close_guard=guard))
            ex._step_physics.assert_not_called()
            guard.assert_not_called()
            self.assertEqual(ex.neural_vetoes, 1)
            self.assertEqual(ex.traces[-1].neural_vetoes, 1)
            self.assertEqual(events[0]['reason'], 'neural_safe_close')
            self.assertEqual(ex.traces[-1].self_check['count'], 1)

    def test_guard_disabled_preserves_external_veto(self):
        ex = self.make_executor(safe=.99, guard=False)
        guard = Mock(return_value=False)
        with patch.object(executor, 'contact_readings', return_value=((0., 0.), 0., None)):
            list(ex.pick('target', 1, close_guard=guard))
        guard.assert_called_once()
        ex._step_physics.assert_not_called()
        self.assertEqual(ex.neural_vetoes, 0)

    def test_telemetry_mean_last_and_trace_are_serializable(self):
        ex = self.make_executor()
        self.predict(ex)
        ex.policy.last_self_check = dict(gamma_vis=.2, p_safe_close=.4, p_phase=.6, d_pred=.3)
        self.predict(ex)
        result = ex.self_check_summary()
        self.assertAlmostEqual(result['mean']['gamma_vis'], .3)
        self.assertEqual(result['last'], dict(ex.policy.last_self_check, delta_w_norm=None))
        with tempfile.TemporaryDirectory(dir=SOURCE/'tests') as d:
            path = Path(d)/'self_check.json'
            path.write_text(json.dumps(ex.self_check_trace, allow_nan=False))
            self.assertEqual(len(json.loads(path.read_text())), 2)

    def test_reobserve_retry_sends_reset_on_next_frame(self):
        ex = self.make_executor()
        self.predict(ex)
        ex._retry_budget_remaining = True
        action, _ = ex._diagnose('target', 'approach', 'stagnation', [], contact=False, step=100)
        self.assertEqual(action, 'reobserve_retry')
        self.predict(ex)
        self.assertTrue(ex.policy.predict.call_args.kwargs['reset_memory'])

    def test_evaluator_writes_result_and_inference_telemetry(self):
        ex = self.make_executor(safe=.49)
        with patch.object(executor, 'contact_readings', return_value=((0., 0.), 0., None)):
            list(ex.pick('target', 1, close_guard=Mock()))
        # Use the real evaluator's output path with simulator/perceptor boundaries stubbed.
        observed = Mock()
        observed.__enter__ = Mock(return_value=observed)
        observed.__exit__ = Mock(return_value=False)
        for name in ('self_check_trace', 'neural_vetoes', 'traces', 'recovery_config', 'recovery_log',
                     'peak_pad_force_n', 'data'):
            setattr(observed, name, getattr(ex, name))
        observed.self_check_summary = ex.self_check_summary
        observed._perceived_anchors = observed._initial_anchors_before_noise = ANCHORS
        observed.cycle_scores = observed.dispatch_inputs = observed.frames = observed.states = []
        observed.approach_nontarget_contacts = 0
        observed.interaction = SimpleNamespace(targets=['physical'], normals=[[0., 0.]])
        observed.judge_truth.return_value = dict(basket=[], detached=[])
        observed._at_rest.return_value = True
        harness = SimpleNamespace(run=Mock(return_value=dict(success=False, attempts=1, retries=0)),
                                  memory=SimpleNamespace(nodes={}))
        with tempfile.TemporaryDirectory(dir=SOURCE/'tests') as folder:
            root = Path(folder)
            case = dict(id='case', shift_mm=0, scene='scene', seed=SEED, target='physical',
                reference_dynamic_id='target', center_m=list(ANCHORS['target'][0]), instruction='pick target')
            (root/'plan.json').write_text(json.dumps([case]))
            coll = root/'collection'; coll.mkdir()
            (coll/'scenes.json').write_text(json.dumps(dict(scenes=[dict(id='scene', slots=[])])))
            client = Mock()
            client.health.return_value = dict(checkpoint=str(root/'weights'), **policy.mode_metadata('seq_physttt'))
            args = evaluate.parse_args(['--root', str(root), '--checkpoint', '20000',
                '--expected-checkpoint', str(root/'weights'), '--policy-url', 'http://unused.invalid',
                '--workers', '1', '--neural-close-guard'])
            with patch.object(evaluate, 'COLL', coll), \
                 patch.object(evaluate, 'FullObserved', return_value=observed) as constructor, \
                 patch.object(evaluate, 'Pi05PolicyClient', return_value=client), \
                 patch.object(evaluate, 'Sam3Client'), patch.object(evaluate, 'OnlinePerceptor'), \
                 patch.object(evaluate, 'Compiler', return_value=SimpleNamespace(calls=[])), \
                 patch.object(evaluate, 'Harness', return_value=harness), \
                 patch.object(evaluate.Memory, 'replay', return_value={}), redirect_stdout(io.StringIO()):
                evaluate.main(args)
            dest = root/'20000/case'
            result = json.loads((dest/'result.json').read_text())
            telemetry = json.loads((dest/'self_check.json').read_text())
            inspect.signature(executor.VlaOrchardExecutor.__init__).bind(None, *constructor.call_args.args, **constructor.call_args.kwargs)
            self.assertTrue(constructor.call_args.kwargs['neural_close_guard'])
            self.assertEqual(result['neural_vetoes'], 1)
            self.assertEqual(result['self_check'], ex.self_check_summary())
            self.assertEqual(result['traces'][0]['self_check']['last'], telemetry[-1]['self_check'])
            self.assertTrue(telemetry[0]['reset_memory'])

    def test_guard_requires_self_check_policy(self):
        with self.assertRaisesRegex(ValueError, 'self_check'), patch.object(executor, 'ensure_sim_paths') as sim:
            executor.VlaOrchardExecutor(SOURCE, SOURCE, {}, None, neural_close_guard=True)
        sim.assert_not_called()


if __name__ == '__main__':
    unittest.main()
