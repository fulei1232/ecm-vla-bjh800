"""Unit and integration tests for pi0.5 serving, G0 eval, EXEC-REPLAY,
online perception/depth occupancy, gripper receipts, and multimodal VLM QA."""

import base64
from http.server import ThreadingHTTPServer
from io import BytesIO
import json
from pathlib import Path
import tempfile
import threading
import unittest

import numpy as np
from PIL import Image

from eval_g0 import VALIDATION_SEED_BASE, plan_g0_trials, summarize_g0, wilson_ci
from harness.compiler import Compiler, needs_defect_inspection
from harness.isolate import Camera
from harness.memory import Journal, Memory
from harness.runtime import Harness
from harness.verify import veto_close
from online_perception import (
    OnlinePerceptor,
    Sam3Client,
    check_depth_occupancy,
    estimate_ripeness,
    make_sam3_handler,
)
from pi05_policy import (
    ACTION_DIM,
    ACTION_HORIZON,
    OPEN_M,
    PHYSICAL_DIM,
    Pi05PolicyClient,
    action_to_ctrl,
    encode_state,
    load_norm_stats,
    make_policy_handler,
    normalize_state,
    resized_environment,
    unnormalize_actions,
)
from receipts import GripperReceiptTracker, ReceiptThresholds, calibrate_from_prepared
from replay_baseline import ReplayPolicy


REPO = Path('/media/fulei/fuleivla/ecm_vla')
COL2 = REPO / 'runs/memharvest_v33_collection_v2_20261124'
PI05_ASSETS = REPO / 'runs/memharvest_v33_pi05_20261124/formal-h800/assets'
PREPARED = REPO / 'runs/memharvest_v33_pi05_20261124/prepared'


def make_png_b64(color=(180, 40, 40), size=32) -> str:
    img = Image.fromarray(np.full((size, size, 3), color, dtype=np.uint8))
    buf = BytesIO()
    img.save(buf, format='PNG')
    return base64.b64encode(buf.getvalue()).decode('ascii')


class TestPi05PolicyAndHttp(unittest.TestCase):
    def test_letterbox_and_quantile_roundtrip(self):
        raw = np.full((480, 640, 3), 120, dtype=np.uint8)
        lb = resized_environment(raw)
        self.assertEqual(lb.shape, (256, 256, 3))
        self.assertTrue(np.all(lb[:32] == 0))
        self.assertTrue(np.all(lb[224:] == 0))
        self.assertTrue(np.all(lb[32:224] == 120))

        stats = load_norm_stats(PI05_ASSETS)
        s = encode_state(np.array([2.0, 0.1, 0.7, 1.6, 1.7, -1.2, -2.9]), 0.03)
        s_norm = normalize_state(s, stats)
        self.assertEqual(s_norm.shape, (PHYSICAL_DIM,))

        # Round-trip action normalization -> unnormalization
        a_phys = np.tile(s, (ACTION_HORIZON, 1))
        a_norm = np.zeros((1, ACTION_HORIZON, ACTION_DIM), dtype=np.float32)
        a_norm[0, :, :PHYSICAL_DIM] = 2.0 * (a_phys - stats.action_q01) / stats.action_scale - 1.0
        recovered = unnormalize_actions(a_norm, stats)
        np.testing.assert_allclose(recovered, a_phys, atol=1e-5)

        arm_cmd, jaw_m = action_to_ctrl(np.array([1, 2, 3, 4, 5, 6, 7, 0.0], dtype=np.float32),
                                        prev_arm_cmd=np.zeros(7), smooth_alpha=0.5)
        np.testing.assert_allclose(arm_cmd, np.array([0.5, 1.0, 1.5, 2.0, 2.5, 3.0, 3.5]))
        self.assertAlmostEqual(jaw_m, OPEN_M * 0.5, places=6)

    def test_http_policy_server_client_roundtrip(self):
        class DummyPolicy:
            def __init__(self):
                self.seen = []

            def predict(self, env_rgb, wrist_rgb, state, skill='S', num_steps=None, seed=0):
                self.seen.append((env_rgb.shape, wrist_rgb.shape, state.shape, skill, num_steps, seed))
                out = np.zeros((ACTION_HORIZON, PHYSICAL_DIM), dtype=np.float32)
                out[:, :7] = state[:7]
                out[:, 7] = 1.0 if skill == 'R' else -0.5
                return out

        dummy = DummyPolicy()
        server = ThreadingHTTPServer(('127.0.0.1', 0), make_policy_handler(dummy, {'checkpoint': 'dummy'}))
        port = server.server_address[1]
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        try:
            client = Pi05PolicyClient(f'http://127.0.0.1:{port}')
            self.assertEqual(client.health()['status'], 'ok')
            env = np.zeros((256, 256, 3), dtype=np.uint8)
            wrist = np.zeros((256, 256, 3), dtype=np.uint8)
            state = np.array([1, 2, 3, 4, 5, 6, 7, 1.0], dtype=np.float32)
            actions = client.predict(env, wrist, state, skill='S', num_steps=10, seed=7)
            self.assertEqual(actions.shape, (ACTION_HORIZON, PHYSICAL_DIM))
            self.assertAlmostEqual(float(actions[0, 7]), -0.5)
            self.assertEqual(dummy.seen[0], ((256, 256, 3), (256, 256, 3), (8,), 'S', 10, 7))
        finally:
            server.shutdown()
            server.server_close()


class TestGateG0AndReplay(unittest.TestCase):
    def test_replay_policy_nearest_neighbor_and_chunks(self):
        policy = ReplayPolicy(PREPARED, COL2 / 'scenes.json', execute_steps=4, max_demos=100)
        scenes = json.loads((COL2 / 'scenes.json').read_text(encoding='utf-8'))['scenes']
        target_slot = next(s for s in scenes[0]['slots'] if s['present'])
        policy.start_episode(target=target_slot['id'], target_center_m=target_slot['center_m'], scene=scenes[0]['id'])
        dummy_img = np.zeros((256, 256, 3), dtype=np.uint8)
        dummy_state = np.zeros((8,), dtype=np.float32)
        c1 = policy.predict(dummy_img, dummy_img, dummy_state, skill='S')
        c2 = policy.predict(dummy_img, dummy_img, dummy_state, skill='S')
        self.assertEqual(c1.shape, (ACTION_HORIZON, PHYSICAL_DIM))
        self.assertEqual(c2.shape, (ACTION_HORIZON, PHYSICAL_DIM))
        np.testing.assert_allclose(c1[4:10], c2[0:6])

        home_chunk = policy.predict(dummy_img, dummy_img, dummy_state, skill='R')
        self.assertTrue(np.allclose(home_chunk[:, 7], 1.0))

    def test_g0_planning_wilson_and_summary(self):
        scenes = json.loads((COL2 / 'scenes.json').read_text(encoding='utf-8'))['scenes']
        trials = plan_g0_trials(scenes, trials_per_slot=2)
        self.assertGreaterEqual(len(trials), 40)
        self.assertEqual(trials[0]['seed'], VALIDATION_SEED_BASE)

        lo, hi = wilson_ci(80, 100)
        self.assertTrue(0.70 < lo < 0.80 < hi < 0.88)

        records = [
            dict(slot_key=f'L1:Apple_00{(i % 2) + 1}', color='熟红' if i % 2 == 0 else '青',
                 target_in_basket=(i < 17), wrong_pick=False, collateral_drop=False, timed_out=(i >= 17))
            for i in range(20)
        ]
        summary = summarize_g0(records, replay_summary={'single_pick_basket_rate': 0.50})
        self.assertTrue(summary['gate_g0_passed'])
        self.assertAlmostEqual(summary['single_pick_basket_rate'], 0.85)
        self.assertAlmostEqual(summary['margin_vs_replay'], 0.35)
        self.assertTrue(summary['checks']['replay_margin_ok'])
        self.assertIn('青', summary['by_color'])
        self.assertIn('熟红', summary['by_color'])


class TestReceiptsAndOnlinePerception(unittest.TestCase):
    def test_gripper_receipts_normal_veto_and_drop(self):
        anchors = {'A': np.array([0.0, 0.0, 0.6]), 'B': np.array([0.2, 0.0, 0.6])}
        basket = np.array([0.1, -0.5, 0.3])
        thresholds = ReceiptThresholds()

        # 1. Normal successful pick and basket release
        tr = GripperReceiptTracker('A', 1, anchors, basket, 0.12, 0.20, thresholds=thresholds)
        self.assertIsNone(tr.step(np.array([0.0, 0.0, 0.61]), 0.04, 0.04, close_guard=lambda *a: not veto_close(*a)))
        for _ in range(4):
            self.assertIsNone(tr.step(np.array([0.0, 0.0, 0.61]), 0.028, 0.016, close_guard=lambda *a: not veto_close(*a)))
        self.assertTrue(tr.hold_confirmed)
        self.assertIsNone(tr.step(np.array([0.1, -0.5, 0.42]), 0.038, 0.04))
        self.assertTrue(tr.released_in_basket)
        kinds = [e['type'] for e in tr.finalize()]
        self.assertEqual(kinds, ['APPROACH_ID', 'GRASP_CLOSE', 'HOLD_CONFIRMED', 'RELEASE'])

        # 2. Close veto when approaching wrong fruit B
        tr_veto = GripperReceiptTracker('A', 2, anchors, basket, 0.12, 0.20, thresholds=thresholds)
        abort = tr_veto.step(np.array([0.2, 0.0, 0.605]), 0.04, 0.018, close_guard=lambda *a: not veto_close(*a))
        self.assertEqual(abort, 'veto')
        self.assertTrue(tr_veto.vetoed)

        # 3. Mid-transit drop triggers HOLD_LOST
        tr_drop = GripperReceiptTracker('A', 3, anchors, basket, 0.12, 0.20, thresholds=thresholds)
        for _ in range(3):
            tr_drop.step(np.array([0.0, 0.0, 0.61]), 0.027, 0.016)
        self.assertTrue(tr_drop.hold_confirmed)
        tr_drop.step(np.array([0.05, -0.2, 0.5]), 0.015, 0.015)
        abort = tr_drop.step(np.array([0.05, -0.2, 0.5]), 0.015, 0.015)
        self.assertEqual(abort, 'hold_lost')
        self.assertTrue(tr_drop.hold_lost)

        # 4. Empirical calibration against prepared demos
        cal = calibrate_from_prepared(PREPARED, limit=20)
        self.assertEqual(cal['episodes'], 20)
        self.assertGreater(cal['hold_jaw_m_quantiles']['p50'], 0.024)

    def test_ripeness_depth_occupancy_and_sam3_http(self):
        # Verify maturity classifier against all 3 real preview textures
        for expected in range(3):
            img = np.asarray(Image.open(COL2 / f'maturity-preview/fruit-{expected}.png').convert('RGB'))
            mask = np.ones(img.shape[:2], dtype=bool)
            self.assertEqual(estimate_ripeness(img, mask), expected)

        # Synthetic depth sphere occupancy: occupied, vacant, and foreground-occluded (uncertain)
        h, w = 240, 320
        cam = Camera(fx=300.0, fy=300.0, cx=160.0, cy=120.0, world_to_camera=np.eye(4))
        center = (0.0, 0.0, 0.8)
        radius = 0.03
        rgb = np.full((h, w, 3), (60, 120, 60), dtype=np.uint8)
        yy, xx = np.mgrid[0:h, 0:w]
        rx = (xx - cam.cx) / cam.fx
        ry = (yy - cam.cy) / cam.fy
        # Sphere surface z at center ~0.77
        b = 2.0 * (-center[2])
        a = rx * rx + ry * ry + 1.0
        c = center[2] ** 2 - radius ** 2
        disc = b * b - 4 * a * c
        hit = disc >= 0
        depth_occ = np.full((h, w), 1.5, dtype=np.float32)
        depth_occ[hit] = ((-b - np.sqrt(disc[hit])) / (2.0 * a[hit])).astype(np.float32)
        rgb[hit] = (190, 50, 45)  # ripe red

        anchors = {'Apple_001': (center, radius)}
        res_occ = check_depth_occupancy(rgb, depth_occ, cam, anchors, cycle=1)
        self.assertEqual(res_occ['occupancy']['Apple_001'], 'occupied')

        depth_vac = np.full((h, w), 1.5, dtype=np.float32)
        res_vac = check_depth_occupancy(rgb, depth_vac, cam, anchors, cycle=2)
        self.assertEqual(res_vac['occupancy']['Apple_001'], 'vacant')

        depth_fg = np.full((h, w), 0.4, dtype=np.float32)
        res_unc = check_depth_occupancy(rgb, depth_fg, cam, anchors, cycle=3)
        self.assertEqual(res_unc['occupancy']['Apple_001'], 'uncertain')
        self.assertIn('crop_b64', res_unc['evidence']['Apple_001'])

        # OnlinePerceptor + Sam3Server/Client HTTP roundtrip
        class FakeSam3:
            def segment(self, image, prompt=None):
                return hit[None, ...], np.array([0.95], dtype=np.float32)

        srv = ThreadingHTTPServer(('127.0.0.1', 0), make_sam3_handler(FakeSam3(), {'model': 'fake'}))
        port = srv.server_address[1]
        thread = threading.Thread(target=srv.serve_forever, daemon=True)
        thread.start()
        try:
            client = Sam3Client(f'http://127.0.0.1:{port}')
            self.assertEqual(client.health()['status'], 'ok')
            perceptor = OnlinePerceptor(client, diameter_scale=1.0)
            slots, detected = perceptor.scan_initial(rgb, depth_occ, cam, [dict(id='Apple_001', center_m=list(center))])
            self.assertEqual(len(slots), 1)
            self.assertEqual(slots[0]['id'], 'Apple_001')
            self.assertEqual(slots[0]['ripeness_score'], 2)
            self.assertIsNone(slots[0]['scarred'])
            self.assertIn('evidence_crop_b64', slots[0])
            self.assertAlmostEqual(slots[0]['diameter_mm'], 60.0, delta=1.5)
            self.assertIn('Apple_001', detected)
        finally:
            srv.shutdown()
            srv.server_close()


class TestMultimodalVLMHarness(unittest.TestCase):
    def test_t2_defect_inspection_and_visual_arbitration(self):
        self.assertTrue(needs_defect_inspection('挑一个最大的，有疤的别摘。'))
        self.assertFalse(needs_defect_inspection('摘两个熟的。'))

        crop_a = make_png_b64((180, 40, 40))
        crop_b = make_png_b64((170, 50, 45))

        class MultimodalBackend:
            def __init__(self):
                self.seen_messages = []

            def generate(self, messages, schema):
                self.seen_messages.append(messages)
                props = schema.get('properties', {})
                if 'defects' in props:
                    # Assert multi-image blocks were sent in one call
                    user_content = messages[-1]['content']
                    img_blocks = [item for item in user_content if item.get('type') == 'image_url']
                    assert len(img_blocks) == 2, f'Expected 2 images, got {len(img_blocks)}'
                    return json.dumps({
                        'defects': [
                            {'id': 'A', 'scarred': True, 'note': 'dark scar on cheek'},
                            {'id': 'B', 'scarred': False, 'note': 'clean skin'},
                        ]
                    })
                if 'vacant' in props:
                    user_content = messages[-1]['content']
                    assert isinstance(user_content, list), 'Expected multimodal arbitration payload'
                    img_blocks = [item for item in user_content if item.get('type') == 'image_url']
                    assert len(img_blocks) == 1
                    return json.dumps({'vacant': True})
                return json.dumps({
                    'groups': [{
                        'count': 1, 'mode': 'exact',
                        'where': [{'field': 'scarred', 'op': 'eq', 'value': False}],
                        'rank': [{'field': 'diameter_mm', 'direction': 'desc'}],
                        'ids': [], 'relax_where': [],
                    }],
                    'exclude_ids': [],
                })

        class FakeWorld:
            def __init__(self):
                self.cycle = 0
                self.picked = []

            def initial_observation(self):
                return [
                    dict(id='A', diameter_mm=62.0, ripeness_score=2, height_m=0.7, scarred=None,
                         evidence_crop_b64=crop_a),
                    dict(id='B', diameter_mm=58.0, ripeness_score=2, height_m=0.6, scarred=None,
                         evidence_crop_b64=crop_b),
                ]

            def home(self):
                pass

            def hold_rest(self, steps):
                pass

            def pick(self, target, cycle, close_guard):
                self.cycle = cycle
                self.picked.append(target)
                yield dict(type='APPROACH_ID', cycle=cycle, event_id=f'{cycle}/1', id=target, nearest_m=0.01, second_m=0.2)
                yield dict(type='GRASP_CLOSE', cycle=cycle, event_id=f'{cycle}/2')
                yield dict(type='HOLD_CONFIRMED', cycle=cycle, event_id=f'{cycle}/3')
                yield dict(type='RELEASE', cycle=cycle, event_id=f'{cycle}/4', in_basket=True)

            def scan(self):
                # Force target B to be uncertain so visual arbitration is exercised!
                return dict(
                    cycle=self.cycle,
                    occupancy={'A': 'occupied', 'B': 'uncertain'},
                    evidence={'B': {'crop_b64': crop_b, 'stats': {'fg_ratio': 0.6}}},
                )

        backend = MultimodalBackend()
        compiler = Compiler(backend)
        world = FakeWorld()
        with tempfile.TemporaryDirectory() as folder:
            journal = Journal(Path(folder) / 'events.jsonl')
            try:
                harness = Harness(compiler, world, journal)
                report = harness.run('摘一个最大的，有疤的别摘。')
            finally:
                journal.close()
            self.assertTrue(report['success'])
            # Largest slot A was scarred -> VLM defect QA marked A scarred -> Harness picked B!
            self.assertEqual(world.picked, ['B'])
            self.assertEqual(report['delivered'], ['B'])
            self.assertEqual(Memory.replay(Path(folder) / 'events.jsonl'), harness.memory.nodes)
            kinds = [c['kind'] for c in compiler.calls]
            self.assertEqual(kinds, ['inspect_defects', 'compile', 'arbitrate'])
            self.assertEqual(compiler.calls[0]['images'], 2)
            self.assertEqual(compiler.calls[2]['images'], 1)


if __name__ == '__main__':
    unittest.main()
