"""CPU-only depth-noise checks; no simulator, checkpoint or production service."""
from contextlib import redirect_stdout, redirect_stderr
from copy import deepcopy
import importlib.util
import io
import json
from pathlib import Path
import random
import sys
import tempfile
from types import ModuleType, SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import numpy as np

SOURCE = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(SOURCE), str(SOURCE / 'runtime'), str(SOURCE.parents[2] / 'harvest_agent/v33')]
import vla_executor as executor
from harness.isolate import Camera, Slot
from recovery import RecoveryConfig
_original_path = sys.path[:]
import run
sys.path[:] = _original_path
import summarize

# Import the real evaluator while replacing only the simulator-backed module.
generalize = ModuleType('generalize')
generalize.COLL = SOURCE / 'tests'
generalize.REPO = SOURCE
generalize.Observed = executor.VlaOrchardExecutor
generalize.dump = lambda path, row: path.write_text(json.dumps(row))
generalize.setting_for = lambda case, scenes: deepcopy(scenes[case['scene']])
spec = importlib.util.spec_from_file_location('depth_noise_evaluate', SOURCE / 'evaluate.py')
evaluate = importlib.util.module_from_spec(spec)
with patch.dict(sys.modules, generalize=generalize):
    spec.loader.exec_module(evaluate)

ANCHORS = {'neighbor-b': ((.3, .1, .7), .032),
           'target': ((.1, -.1, .6), .03),
           'neighbor-a': ((-.2, .1, .8), .034)}
SEED = 6200000


class SimulationBoundary(Exception):
    pass


def make_executor(noise=0.0, seed=SEED, target='target', anchors=None):
    ex = executor.VlaOrchardExecutor.__new__(executor.VlaOrchardExecutor)
    # Exercise the real constructor through RNG setup without importing MuJoCo.
    with patch.object(executor, 'ensure_sim_paths', side_effect=SimulationBoundary):
        try:
            ex.__init__(SOURCE, SOURCE, {}, None, seed=seed,
                        depth_noise_mm=noise, depth_noise_target_id=target)
        except SimulationBoundary:
            pass
    anchors = deepcopy(ANCHORS if anchors is None else anchors)
    slots = [dict(id=sid, anchor_std_m=list(c), height_m=c[2],
                  diameter_mm=radius * 2000, visible_ratio=1.0)
             for sid, (c, radius) in anchors.items()]
    ex.setting = dict(slots=[dict(id=sid, center_m=list(c), diameter_mm=r * 2000)
                             for sid, (c, r) in anchors.items()])
    ex.perceptor = Mock()
    ex.perceptor.scan_initial.return_value = (slots, anchors)
    ex.perceptor.scan_refresh.return_value = dict(
        anchors=anchors, slots={s['id']: s for s in slots},
        matches={sid: sid for sid in anchors})
    ex.evidence_dir = None
    ex._initial_slots = None
    ex._perceived_anchors = {}
    ex._capture_initial_baseline = Mock()
    ex.render_sensors = Mock(return_value=(np.zeros((4, 6, 3), dtype=np.uint8),
        np.ones((4, 6), dtype=np.float32), None, None))
    ex.recovery_config = RecoveryConfig()
    ex.recovery_log = []
    ex._at_rest = lambda: True
    ex._placement_blocked = False
    ex.cycle = 1
    return ex


def expected_anchors(anchors, rng, noise, target='target'):
    order = sorted(anchors)
    if target in order:
        order.remove(target)
        order.insert(0, target)
    result = dict(anchors)
    for sid in order:
        center, radius = anchors[sid]
        result[sid] = (tuple(np.asarray(center) + rng.normal(0.0, noise / 1000.0, size=3)), radius)
    return result


def captured_depth(ex, depth):
    rgb = np.zeros((*depth.shape, 3), dtype=np.uint8)
    with patch.object(executor, 'isolate', side_effect=lambda rgb, d, *a, **k: (rgb, d)) as isolate:
        output = ex._isolate_frame(rgb, depth, None, [object()])
        assert isolate.call_args.kwargs == dict(depth_kind='z')
        return output[1]


class DepthNoiseTests(unittest.TestCase):
    def test_zero_preserves_objects_and_random_states(self):
        state = np.random.get_state()
        python_state = random.getstate()
        with patch.object(np.random, 'default_rng', side_effect=AssertionError('zero noise used RNG')):
            ex = make_executor()
            slots, anchors = ex.perceptor.scan_initial.return_value
            self.assertIs(ex.initial_observation(), slots)
            self.assertIs(ex._perceived_anchors, anchors)
            self.assertIs(ex.initial_observation(), slots)
            self.assertIs(ex._redetect(), ex.perceptor.scan_refresh.return_value)
            depth = np.array([[0., -.01, np.nan, np.inf]], dtype=np.float32)
            self.assertIs(captured_depth(ex, depth), depth)
            self.assertIs(ex._noisy_anchors(anchors), anchors)
            self.assertFalse(hasattr(ex, '_anchor_noise_rng'))
        after = np.random.get_state()
        self.assertEqual(state[0], after[0])
        np.testing.assert_array_equal(state[1], after[1])
        self.assertEqual(state[2:], after[2:])
        self.assertEqual(random.getstate(), python_state)
        ex.perceptor.scan_initial.assert_called_once()
        ex._capture_initial_baseline.assert_called_once()

    def test_initial_target_and_neighbors_match_exact_ik_draws(self):
        for noise in (15.0, 25.0):
            with self.subTest(noise=noise):
                ex = make_executor(noise)
                slots = ex.initial_observation()
                rng = np.random.default_rng(int(SEED) + round(noise * 100))
                expected = expected_anchors(ANCHORS, rng, noise)
                self.assertEqual(ex._perceived_anchors, expected)
                for s in slots:
                    self.assertEqual(s['anchor_std_m'], list(expected[s['id']][0]))
                    self.assertEqual(s['height_m'], expected[s['id']][0][2])
                    self.assertNotEqual(expected[s['id']][0], ANCHORS[s['id']][0])
                    self.assertEqual(expected[s['id']][1], ANCHORS[s['id']][1])
                self.assertEqual(ex._initial_anchors_before_noise, ANCHORS)
                state = deepcopy(ex._anchor_noise_rng.bit_generator.state)
                self.assertIs(ex.initial_observation(), slots)
                self.assertEqual(ex._anchor_noise_rng.bit_generator.state, state)

    def test_anchor_order_and_replay_are_deterministic(self):
        for noise in (15.0, 25.0):
            for target in ('target', None):
                with self.subTest(noise=noise, target=target):
                    a = make_executor(noise, target=target)
                    b = make_executor(noise, target=target, anchors=dict(reversed(list(ANCHORS.items()))))
                    a.initial_observation()
                    b.initial_observation()
                    self.assertEqual(a._perceived_anchors, b._perceived_anchors)
                    rng = np.random.default_rng(SEED + round(noise * 100))
                    self.assertEqual(a._perceived_anchors, expected_anchors(ANCHORS, rng, noise, target))

    def test_noise_does_not_mutate_perception_or_world_inputs(self):
        for noise in (0.0, 15.0, 25.0):
            with self.subTest(noise=noise):
                ex = make_executor(noise)
                settings = deepcopy(ex.setting)
                observations = deepcopy(ex.perceptor.scan_initial.return_value)
                ex.model = Mock()
                ex.data = SimpleNamespace(qpos=np.arange(9.), eq_active=np.ones(3), xpos=np.eye(3))
                truth = deepcopy(vars(ex.data))
                ex.initial_observation()
                ex._redetect()
                depth = np.ones((8, 8))
                captured_depth(ex, depth)
                self.assertEqual(ex.setting, settings)
                self.assertEqual(ex.perceptor.scan_initial.return_value, observations)
                self.assertEqual(ex.perceptor.scan_refresh.return_value['anchors'], observations[1])
                for k, v in truth.items():
                    np.testing.assert_array_equal(getattr(ex.data, k), v)
                ex.model.assert_not_called()
                np.testing.assert_array_equal(depth, np.ones((8, 8)))

    def test_nominal_fallback_and_override_are_noisy_without_world_edits(self):
        for noise in (0.0, 15.0, 25.0):
            with self.subTest(noise=noise):
                ex = make_executor(noise)
                ex.perceptor = None
                ex._perceived_anchors = {'target': ((.11, -.09, .61), .031)}
                clean = dict(ANCHORS, **ex._perceived_anchors)
                slots = ex.initial_observation()
                expected = clean if noise == 0 else expected_anchors(
                    clean, np.random.default_rng(SEED + round(noise * 100)), noise)
                self.assertEqual(ex._perceived_anchors, expected)
                for s in slots:
                    self.assertEqual(s['anchor_std_m'], list(expected[s['id']][0]))

    def test_refresh_stream_advances_independently_and_replays(self):
        for noise in (15.0, 25.0):
            with self.subTest(noise=noise):
                a, b = make_executor(noise), make_executor(noise)
                a.initial_observation()
                for _ in range(3):
                    captured_depth(a, np.ones((7, 9)))
                rng = np.random.default_rng(np.random.SeedSequence(SEED + round(noise * 100), spawn_key=(1,)))
                first = None
                for _ in range(2):
                    fresh = a._redetect()
                    self.assertEqual(fresh['anchors'], b._redetect()['anchors'])
                    self.assertEqual(fresh['anchors'], expected_anchors(ANCHORS, rng, noise))
                    if first is None:
                        first = fresh['anchors']
                    else:
                        self.assertNotEqual(first, fresh['anchors'])

    def test_refresh_updates_target_neighbors_and_new_obstacles(self):
        for noise in (15.0, 25.0):
            with self.subTest(noise=noise):
                ex = make_executor(noise)
                ex.initial_observation()
                ex.recovery_config = RecoveryConfig(anchor_update_m=0.0, retry_anchor_update_m=0.0)
                fresh = ex.perceptor.scan_refresh.return_value
                fresh['anchors'] = dict(ANCHORS, new=((2., 2., 2.), .03))
                fresh['slots']['new'] = dict(visible_ratio=1.0)
                rng = np.random.default_rng(np.random.SeedSequence(SEED + round(noise * 100), spawn_key=(1,)))
                expected = expected_anchors(fresh['anchors'], rng, noise)
                result = ex.refresh_target('target')
                self.assertTrue(result['ok'], result)
                for sid in ANCHORS:
                    self.assertEqual(ex._perceived_anchors[sid], expected[sid])
                    self.assertEqual(result['updates'][sid]['anchor_std_m'], list(expected[sid][0]))
                self.assertEqual(ex._perceived_anchors['obstacle-4'], expected['new'])

    def test_isolation_depth_exact_noise_clipping_and_independent_steps(self):
        for noise in (15.0, 25.0):
            with self.subTest(noise=noise):
                a, b = make_executor(noise), make_executor(noise)
                a.initial_observation()
                a._redetect()
                depth = np.zeros((20, 20), dtype=np.float32)
                depth[10:] = 1.
                rng = np.random.default_rng(np.random.SeedSequence(SEED + round(noise * 100), spawn_key=(2,)))
                outputs = []
                for _ in range(2):
                    expected = np.maximum(0.0, depth + rng.normal(0., noise / 1000., size=depth.shape))
                    actual = captured_depth(a, depth)
                    np.testing.assert_array_equal(actual, expected)
                    np.testing.assert_array_equal(actual, captured_depth(b, depth))
                    self.assertTrue((actual >= 0).all())
                    self.assertTrue((actual[:10] == 0).any())
                    self.assertFalse(np.shares_memory(actual, depth))
                    outputs.append(actual)
                self.assertFalse(np.array_equal(*outputs))
                np.testing.assert_array_equal(depth[:10], 0.)
                np.testing.assert_array_equal(depth[10:], 1.)

    def test_depth_noise_measured_sigma(self):
        for noise in (15.0, 25.0):
            with self.subTest(noise=noise):
                perturbation = captured_depth(make_executor(noise), np.ones((480, 640))) - 1.
                self.assertLess(abs(perturbation.mean()), noise / 1000. * .01)
                self.assertAlmostEqual(perturbation.std(), noise / 1000., delta=noise / 1000. * .01)

    def test_real_foreground_isolation_changes_under_noise(self):
        camera = Camera(80., 80., 31.5, 31.5, np.eye(4))
        rgb = np.zeros((64, 64, 3), dtype=np.uint8)
        rgb[25:39, 25:39] = 255
        depth = np.full((64, 64), .865, dtype=np.float32)
        slots = [Slot((0., 0., 1.), .12)]
        clean = make_executor()._isolate_frame(rgb, depth, camera, slots)
        for noise in (15.0, 25.0):
            with self.subTest(noise=noise):
                noisy = make_executor(noise)._isolate_frame(rgb, depth, camera, slots)
                replay = make_executor(noise)._isolate_frame(rgb, depth, camera, slots)
                self.assertFalse(np.array_equal(clean[1], noisy[1]))
                self.assertFalse(np.array_equal(clean[0], noisy[0]))
                for a, b in zip(noisy, replay):
                    np.testing.assert_array_equal(a, b)

    def test_isolation_ablation_modes_remain_unchanged(self):
        for noise in (0.0, 15.0, 25.0):
            for mode in ('none', 'flat_2d'):
                with self.subTest(noise=noise, mode=mode):
                    ex = make_executor(noise)
                    ex.recovery_config = RecoveryConfig(isolation_mode=mode)
                    ex._depth_noise_rng = Mock()
                    rgb = np.ones((3, 4, 3), dtype=np.uint8)
                    depth = np.ones((3, 4))
                    with patch.object(executor, 'isolate', return_value=(rgb, depth)) as isolate:
                        output = ex._isolate_frame(rgb, depth, None, [])
                        if mode == 'none':
                            isolate.assert_not_called()
                            np.testing.assert_array_equal(output[0], rgb)
                            self.assertIsNot(output[0], rgb)
                        else:
                            self.assertTrue(np.isnan(isolate.call_args.args[1]).all())
                    ex._depth_noise_rng.normal.assert_not_called()

    def test_invalid_noise_is_rejected_before_simulation(self):
        for value in (-1., float('inf'), float('-inf'), float('nan')):
            with self.subTest(value=value), patch.object(executor, 'ensure_sim_paths') as init:
                with self.assertRaisesRegex(ValueError, 'finite and non-negative'):
                    executor.VlaOrchardExecutor(SOURCE, SOURCE, {}, None, depth_noise_mm=value)
                init.assert_not_called()


def evaluation_args(root, noise=0.0):
    return evaluate.parse_args(['--root', str(root), '--checkpoint', '6000',
        '--expected-checkpoint', str(root / 'weights'), '--policy-url', 'http://unused.invalid',
        '--workers', '1', '--depth-noise-mm', str(noise)])


def run_evaluation(root, noise):
    case = dict(id='case', shift_mm=0, scene='scene', seed=SEED, target='physical',
                reference_dynamic_id='target', center_m=list(ANCHORS['target'][0]),
                instruction='摘 target。')
    (root / 'plan.json').write_text(json.dumps([case]))
    collection = root / 'collection'
    collection.mkdir()
    (collection / 'scenes.json').write_text(json.dumps(dict(scenes=[dict(id='scene', slots=[])])))
    observed = Mock()
    observed.__enter__ = Mock(return_value=observed)
    observed.__exit__ = Mock(return_value=False)
    # Noisy error exceeds 45 mm: eligibility must still use IK's pre-noise gate.
    observed._perceived_anchors = {'target': ((.2, -.1, .6), .03)}
    observed._initial_anchors_before_noise = ANCHORS
    observed.traces = []
    observed.cycle_scores = []
    observed.dispatch_inputs = []
    observed.states = []
    observed.frames = []
    observed.interaction = SimpleNamespace(targets=['physical'], normals=[[0., 0.]])
    observed.judge_truth.return_value = dict(basket=[], detached=[])
    observed._at_rest.return_value = True
    observed.recovery_config = RecoveryConfig()
    observed.recovery_log = []
    observed.peak_pad_force_n = 0.
    observed.approach_nontarget_contacts = 0
    observed.data = SimpleNamespace(time=0.)
    harness = SimpleNamespace(run=Mock(return_value=dict(success=False, attempts=0, retries=0)),
                              memory=SimpleNamespace(nodes={}))
    policy = Mock()
    policy.health.return_value = dict(checkpoint=str(root / 'weights'))
    compiler = SimpleNamespace(calls=[])
    with patch.object(evaluate, 'COLL', collection), \
         patch.object(evaluate, 'FullObserved', return_value=observed) as constructor, \
         patch.object(evaluate, 'Pi05PolicyClient', return_value=policy), \
         patch.object(evaluate, 'Sam3Client'), patch.object(evaluate, 'OnlinePerceptor'), \
         patch.object(evaluate, 'Compiler', return_value=compiler), \
         patch.object(evaluate, 'Harness', return_value=harness), \
         patch.object(evaluate.Memory, 'replay', return_value={}), redirect_stdout(io.StringIO()):
        evaluate.main(evaluation_args(root, noise))
    return constructor, json.loads((root / '6000/case/result.json').read_text())


class CliAndResultsTests(unittest.TestCase):
    def test_both_cli_defaults_and_worker_passthrough(self):
        self.assertEqual(run.parse_args([]).depth_noise_mm, 0.0)
        required = ['--root', str(SOURCE), '--checkpoint', '6000',
                    '--expected-checkpoint', str(SOURCE), '--policy-url', 'http://unused.invalid']
        self.assertEqual(evaluate.parse_args(required).depth_noise_mm, 0.0)
        for noise in (0.0, 15.0, 25.0):
            for cases in ([], ['--cases', 'case']):
                with self.subTest(noise=noise, cases=cases):
                    args = run.parse_args(['--depth-noise-mm', str(noise)] + cases)
                    command = run.evaluation_command(args, 0, SOURCE)
                    worker = evaluate.parse_args(command[3:])
                    self.assertEqual(worker.depth_noise_mm, noise)
                    self.assertIsInstance(worker.depth_noise_mm, float)
                    self.assertEqual(worker.case_id, 'case' if cases else None)

    def test_cli_rejects_invalid_noise(self):
        for value in ('-1', 'nan', 'inf', '-inf'):
            for parse, prefix in (
                    (run.parse_args, []),
                    (evaluate.parse_args, ['--root', str(SOURCE), '--checkpoint', '6000',
                        '--expected-checkpoint', str(SOURCE), '--policy-url', 'http://unused.invalid'])):
                with self.subTest(value=value, parser=parse.__module__), redirect_stderr(io.StringIO()):
                    with self.assertRaises(SystemExit) as error:
                        parse(prefix + ['--depth-noise-mm=' + value])
                    self.assertEqual(error.exception.code, 2)

    def test_evaluator_forwards_noise_and_records_every_result(self):
        for noise in (0.0, 15.0, 25.0):
            with self.subTest(noise=noise), tempfile.TemporaryDirectory(dir=SOURCE / 'tests') as folder:
                constructor, row = run_evaluation(Path(folder), noise)
                self.assertEqual(constructor.call_args.kwargs['depth_noise_mm'], noise)
                self.assertEqual(constructor.call_args.kwargs['depth_noise_target_id'], 'target')
                self.assertEqual(constructor.call_args.kwargs['seed'], SEED)
                self.assertEqual(row['depth_noise_mm'], noise)
                self.assertTrue(row['initial_target_matched'])
                self.assertEqual(row['initial_anchor_error_mm'], 0.0)
                self.assertAlmostEqual(row['noisy_initial_anchor_error_mm'], 100.)

    def test_resume_rejects_different_noise(self):
        with tempfile.TemporaryDirectory(dir=SOURCE / 'tests') as folder:
            root = Path(folder)
            run_evaluation(root, 15.)
            policy = Mock()
            policy.health.return_value = dict(checkpoint=str(root / 'weights'))
            with patch.object(evaluate, 'COLL', root / 'collection'), \
                 patch.object(evaluate, 'Pi05PolicyClient', return_value=policy), \
                 patch.object(evaluate, 'Sam3Client'), patch.object(evaluate, 'OnlinePerceptor'), \
                 patch.object(evaluate, 'FullObserved') as constructor:
                evaluate.main(evaluation_args(root, 15.))
                with self.assertRaisesRegex(ValueError, 'Depth noise differs'):
                    evaluate.main(evaluation_args(root, 25.))
                constructor.assert_not_called()

    def test_comparison_records_noise_and_allows_different_noisy_inputs(self):
        for noise in (0.0, 15.0, 25.0):
            with self.subTest(noise=noise), tempfile.TemporaryDirectory(dir=SOURCE / 'tests') as folder:
                root = Path(folder)
                _, row = run_evaluation(root, noise)
                row['dispatch_inputs'] = [dict(isolated_sha256='noisy' if noise else 'clean')]
                (root / '6000/case/result.json').write_text(json.dumps(row))
                old = dict(row, depth_noise_mm=0., dispatch_inputs=[dict(isolated_sha256='clean')])
                baseline = root / 'baseline/interim-6000-20261126/6000/case'
                baseline.mkdir(parents=True)
                (baseline / 'result.json').write_text(json.dumps(old))
                (root / 'source-sha256.json').write_text('{}')
                with patch.object(summarize, 'ROOT', root / 'baseline'), redirect_stdout(io.StringIO()):
                    summarize.main(root)
                report = json.loads((root / 'comparison.json').read_text())
                self.assertEqual(report['depth_noise_mm'], noise)
                self.assertEqual(report['cases'][0]['depth_noise_mm'], noise)
                self.assertEqual(report['paired'][0]['baseline_depth_noise_mm'], 0.)
                self.assertEqual(report['paired'][0]['initial_inputs_identical'], noise == 0.)

    def test_comparison_retains_zero_noise_input_guard(self):
        with tempfile.TemporaryDirectory(dir=SOURCE / 'tests') as folder:
            root = Path(folder)
            _, row = run_evaluation(root, 0.)
            baseline = root / 'baseline/interim-6000-20261126/6000/case'
            baseline.mkdir(parents=True)
            row['dispatch_inputs'] = [dict(isolated_sha256='changed')]
            (baseline / 'result.json').write_text(json.dumps(row))
            with patch.object(summarize, 'ROOT', root / 'baseline'):
                with self.assertRaises(AssertionError):
                    summarize.main(root)

    def test_comparison_rejects_mixed_noise_levels(self):
        with tempfile.TemporaryDirectory(dir=SOURCE / 'tests') as folder:
            root = Path(folder)
            _, row = run_evaluation(root, 15.)
            other = root / '6000/other'
            other.mkdir()
            (other / 'result.json').write_text(json.dumps(dict(row, depth_noise_mm=25.)))
            with self.assertRaisesRegex(ValueError, 'mixed depth_noise_mm'):
                summarize.main(root)


if __name__ == '__main__':
    unittest.main()
