import json
import unittest

from recovery import (
    RecoveryConfig,
    ProgressMonitor,
    filter_anchor_update,
    classify_telemetry,
    effective_recovery_action,
)
from harness.compiler import Compiler


class RecoveryV3Tests(unittest.TestCase):
    def test_drift_back_early_trigger_and_defer(self):
        cfg = RecoveryConfig(stall_steps=120, drift_steps=5, drift_margin_m=0.04, drift_min_approach_m=0.25)
        m = ProgressMonitor(cfg)
        self.assertFalse(m.update(0, 'approach', 0.30))
        self.assertFalse(m.update(5, 'approach', 0.04))
        self.assertEqual(m.best_step, 5)
        for s in range(6, 10):
            self.assertFalse(m.update(s, 'approach', 0.10))
        self.assertTrue(m.update(10, 'approach', 0.10))
        self.assertEqual(m.trigger_reason, 'drift_back')
        m.defer(10)
        self.assertEqual(m.drift_streak, 0)
        self.assertIsNone(m.trigger_reason)

    def test_drift_back_disabled_waits_for_stagnation(self):
        cfg = RecoveryConfig(stall_steps=20, drift_back=False, drift_steps=5)
        m = ProgressMonitor(cfg)
        self.assertFalse(m.update(0, 'approach', 0.05))
        for s in range(1, 20):
            self.assertFalse(m.update(s, 'approach', 0.15))
        self.assertTrue(m.update(20, 'approach', 0.15))
        self.assertEqual(m.trigger_reason, 'stagnation')

    def test_retry_anchor_filter_relaxes_threshold_only_on_retry(self):
        cfg = RecoveryConfig(anchor_update_m=0.010, retry_anchor_update_m=0.005, retry_diversification=True)
        old = ((0.0, 0.0, 0.0), 0.03)
        shift_7mm = ((0.007, 0.0, 0.0), 0.03)
        self.assertEqual(filter_anchor_update(old, shift_7mm, cfg, is_retry=False), old)
        self.assertEqual(filter_anchor_update(old, shift_7mm, cfg, is_retry=True), shift_7mm)
        cfg_off = RecoveryConfig(anchor_update_m=0.010, retry_anchor_update_m=0.005, retry_diversification=False)
        self.assertEqual(filter_anchor_update(old, shift_7mm, cfg_off, is_retry=True), old)

    def test_telemetry_classifier_contracts(self):
        r1 = classify_telemetry('contact_without_detach', 'stagnation',
                                {'best_remaining': 0.3, 'tcp_to_target_m': 0.03},
                                contact=True, retry_budget=True)
        self.assertEqual(r1['cause'], 'contact_without_detach')
        self.assertEqual(r1['action'], 'stop')

        r2 = classify_telemetry('approach', 'drift_back',
                                {'best_remaining': 0.035, 'tcp_to_target_m': 0.11},
                                contact=False, retry_budget=True)
        self.assertEqual(r2['cause'], 'stalled')
        self.assertEqual(r2['action'], 'reobserve_retry')

        r3 = classify_telemetry('approach', 'drift_back',
                                {'best_remaining': 0.035, 'tcp_to_target_m': 0.11},
                                contact=False, retry_budget=False)
        self.assertEqual(r3['action'], 'stop')
        self.assertEqual(effective_recovery_action(r2, contact=True, retry_budget=True), 'stop')

    def test_compiler_prompt_contains_structured_rubric(self):
        class Backend:
            def generate(self, messages, schema):
                self.messages = messages
                return json.dumps(dict(cause='stalled', action='reobserve_retry', note='drift_back detected'))
        b = Backend()
        c = Compiler(b)
        out = c.diagnose_failure('6', {'trigger': 'drift_back', 'telemetry_hint': {'cause': 'stalled'}}, [])
        self.assertEqual(out['cause'], 'stalled')
        self.assertIn('drift_back', b.messages[0]['content'])



    def test_baseline_relative_occupancy_blocks_false_vacancy(self):
        from recovery import occupancy_consensus
        # Reproduces Apple_015-100mm fruit '3': init_on=0.1402, init_behind=0.8598 (unchanged post-scan).
        obs = [
            {'occupancy': {'3': 'vacant'}, 'evidence': {'3': {'stats': {'on_fruit_ratio': 0.1402, 'behind_ratio': 0.8598}}}}
            for _ in range(3)
        ]
        baseline = {'3': {'on_fruit_ratio': 0.1402, 'behind_ratio': 0.8598, 'status': 'vacant'}}
        res = occupancy_consensus(obs, matched_ids=set(), segmentation_ok=True, baseline_stats=baseline)
        self.assertEqual(res['3'], 'occupied')

    def test_baseline_relative_occupancy_still_detects_real_removal(self):
        from recovery import occupancy_consensus
        # If the partially occluded apple actually disappears (on_fruit drops 0.20 -> 0.01, behind rises 0.70 -> 0.99), allow vacant.
        obs = [
            {'occupancy': {'3': 'vacant'}, 'evidence': {'3': {'stats': {'on_fruit_ratio': 0.01, 'behind_ratio': 0.99}}}}
            for _ in range(3)
        ]
        baseline = {'3': {'on_fruit_ratio': 0.20, 'behind_ratio': 0.70, 'status': 'vacant'}}
        res = occupancy_consensus(obs, matched_ids=set(), segmentation_ok=True, baseline_stats=baseline)
        self.assertEqual(res['3'], 'vacant')

    def test_tactile_guard_overrides_vlm_hallucinated_contact_stop(self):
        from recovery import effective_recovery_action
        # Reproduces Apple_008-100mm: contact=False (0N), yet VLM hallucinated contact_without_detach -> stop.
        ans = {'cause': 'contact_without_detach', 'action': 'stop'}
        hint = {'cause': 'stalled', 'action': 'reobserve_retry'}
        eff = effective_recovery_action(ans, contact=False, retry_budget=True, telemetry_hint=hint)
        self.assertEqual(eff, 'reobserve_retry')
        # When contact IS True, safety guard MUST still force stop.
        eff_contact = effective_recovery_action(ans, contact=True, retry_budget=True, telemetry_hint=hint)
        self.assertEqual(eff_contact, 'stop')

    def test_target_proximity_veto_blocks_far_untracked_grasp(self):
        from recovery import target_proximity_veto
        # Reproduces Base-20k Apple_008-050mm closing 293 mm away from target on an untracked fruit.
        self.assertTrue(target_proximity_veto([0.0, 0.0, 0.0], [0.29, 0.0, 0.0], 0.032))
        # Normal near-target closure (35 mm away) must NOT be vetoed.
        self.assertFalse(target_proximity_veto([0.035, 0.0, 0.0], [0.0, 0.0, 0.0], 0.032))


    def test_strict_ranked_superlative_never_falls_back_to_second(self):
        import tempfile
        from pathlib import Path
        from harness.compiler import Compiler
        from harness.memory import Journal
        from harness.runtime import Harness
        from ideal_orchard import IdealOrchard
        from test_runtime import SLOTS, Backend, spec

        # Largest slot in SLOTS is '5' (diameter 70mm). Force '5' to miss every pick.
        compiled = spec(1, rank=[{'field': 'diameter_mm', 'direction': 'desc'}])
        with tempfile.TemporaryDirectory() as folder:
            journal = Journal(Path(folder) / 'events.jsonl')
            world = IdealOrchard(SLOTS, fault='always_miss')
            report = Harness(Compiler(Backend(compiled)), world, journal).run('只摘最大的一个。')
            self.assertFalse(report['success'])
            # Must ONLY attempt slot '5' (max 2 attempts), NEVER fall back to slot '4' or smaller!
            dispatched = [e['target'] for e in [__import__('json').loads(l) for l in journal.path.read_text().splitlines()] if e['type'] == 'PICK_DISPATCHED']
            self.assertTrue(dispatched and all(t == '5' for t in dispatched), dispatched)

if __name__ == '__main__':
    unittest.main()
