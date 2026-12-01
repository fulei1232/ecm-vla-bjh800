import json
import unittest
import tempfile
from pathlib import Path

import numpy as np
from recovery import (RecoveryConfig, ProgressMonitor, DetachWitness, associate_stable,
                      occupancy_consensus, effective_recovery_action)
from harness.compiler import Compiler, CompilationError
from harness.runtime import Harness
from harness.memory import Journal


def anchor(x):
    return ((x, 0., 0.), .03)


class RecoveryTests(unittest.TestCase):
    def test_stagnation_and_phase_reset(self):
        m = ProgressMonitor(RecoveryConfig(stall_steps=10))
        self.assertFalse(m.update(0, 'approach', .2))
        self.assertTrue(m.update(10, 'approach', .2))
        self.assertFalse(m.update(11, 'approach', .19))
        self.assertFalse(m.update(22, 'transport', .8))
        self.assertTrue(m.update(32, 'transport', .8))

    def test_ids_survive_detection_order_change(self):
        self.assertEqual(associate_stable({'old1': anchor(0), 'old2': anchor(.15)},
                                         {'new1': anchor(.151), 'new2': anchor(.002)}),
                         {'old1': 'new2', 'old2': 'new1'})

    def test_small_refit_noise_does_not_move_policy_mask(self):
        from recovery import filter_anchor_update
        old = anchor(0)
        self.assertEqual(filter_anchor_update(old, ((.004,0,0),.031), RecoveryConfig()), old)
        self.assertEqual(filter_anchor_update(old, ((.020,0,0),.035), RecoveryConfig()),
                         ((.020,0,0),.035))

    def test_ambiguous_match_never_substitutes_neighbor(self):
        self.assertEqual(associate_stable({'target': anchor(0)},
                                         {'one': anchor(.02), 'two': anchor(-.022)}), {})
        self.assertEqual(associate_stable({'target': anchor(0)}, {'other': anchor(.08)}), {})

    def test_one_detection_cannot_claim_two_ids(self):
        self.assertEqual(associate_stable({'a': anchor(0), 'b': anchor(.04)},
                                         {'c': anchor(.02)}), {})

    def test_memory_requires_multiple_independent_checks(self):
        vacant = {'occupancy': {'1': 'vacant'}}
        occupied = {'occupancy': {'1': 'occupied'}}
        self.assertEqual(occupancy_consensus([vacant])['1'], 'uncertain')
        self.assertEqual(occupancy_consensus([vacant, vacant, occupied])['1'], 'uncertain')
        self.assertEqual(occupancy_consensus([vacant]*3, matched_ids=['1'])['1'], 'occupied')
        self.assertEqual(occupancy_consensus([vacant]*3, segmentation_ok=False)['1'], 'uncertain')
        self.assertEqual(occupancy_consensus([vacant]*3)['1'], 'vacant')

    def test_contact_is_not_detachment(self):
        w = DetachWitness([0, 0, 0], .03)
        for _ in range(10):
            self.assertFalse(w.update([0,0,0], [0,0,0], [1,1], origin_vacant=False, wrist_fruit=True))
        self.assertFalse(w.confirmed)

    def test_detachment_requires_visual_and_motion_evidence(self):
        w = DetachWitness([0, 0, 0], .03)
        w.update([0,0,0], [0,0,0], [1,1], origin_vacant=False, wrist_fruit=True)
        self.assertFalse(w.update([.1,0,0], [.1,0,0], [1,1], origin_vacant=True, wrist_fruit=False))
        self.assertFalse(w.update([.1,0,0], [.1,0,0], [1,1], origin_vacant=True, wrist_fruit=True))
        self.assertTrue(w.update([.12,0,0], [.12,0,0], [1,1], origin_vacant=True, wrist_fruit=True))

    def test_unrelated_contact_cannot_initialize_target_identity(self):
        w = DetachWitness([0, 0, 0], .03)
        for _ in range(3):
            self.assertFalse(w.update([.15,0,0], [.15,0,0], [1,1], origin_vacant=True, wrist_fruit=True))

    def test_vlm_cannot_open_held_fruit_or_exceed_budget(self):
        a = {'action': 'reobserve_retry'}
        self.assertEqual(effective_recovery_action(a, contact=True, retry_budget=True), 'stop')
        self.assertEqual(effective_recovery_action(a, contact=False, retry_budget=False), 'stop')
        self.assertEqual(effective_recovery_action(a, contact=False, retry_budget=True), 'reobserve_retry')
        self.assertEqual(effective_recovery_action({'action':'move_left'}, contact=False, retry_budget=True), 'stop')

    def test_diagnosis_schema_and_images(self):
        class Backend:
            raw = json.dumps(dict(cause='stalled', action='reobserve_retry', note='No progress'))
            def generate(self, messages, schema):
                self.messages = messages
                return self.raw
        b = Backend()
        c = Compiler(b)
        r = c.diagnose_failure('1', {'phase':'approach'}, [('before', 'data:image/png;base64,AA==')])
        self.assertEqual(r['action'], 'reobserve_retry')
        self.assertEqual(c.calls[-1]['images'], 1)
        b.raw = '{"action": "move_left"}'
        with self.assertRaises(CompilationError):
            c.diagnose_failure('1', {}, [])

    def test_basket_receipt_without_detachment_stays_unverified(self):
        from ideal_orchard import IdealOrchard
        from test_runtime import SLOTS, Backend, spec
        class World(IdealOrchard):
            recovery_config = RecoveryConfig()
            recovery_advisor = None
        with tempfile.TemporaryDirectory() as folder:
            journal = Journal(Path(folder)/'events.jsonl')
            try:
                report = Harness(Compiler(Backend(spec(1))), World(SLOTS), journal).run('摘一个。')
            finally:
                journal.close()
        self.assertFalse(report['success'])

    def test_detachment_receipt_allows_verified_delivery(self):
        from ideal_orchard import IdealOrchard
        from test_runtime import SLOTS, Backend, spec
        class World(IdealOrchard):
            recovery_config = RecoveryConfig()
            recovery_advisor = None
            def pick(self, target, cycle, guard):
                for event in super().pick(target, cycle, guard):
                    if event['type'] == 'RELEASE':
                        yield dict(type='DETACH_CONFIRMED', cycle=cycle, event_id=f'{cycle}/detach')
                    yield event
        with tempfile.TemporaryDirectory() as folder:
            journal = Journal(Path(folder)/'events.jsonl')
            try:
                report = Harness(Compiler(Backend(spec(1))), World(SLOTS), journal).run('摘一个。')
            finally:
                journal.close()
        self.assertTrue(report['success'])

    def test_unresolved_non_target_cannot_be_reported_safe(self):
        from ideal_orchard import IdealOrchard
        from test_runtime import SLOTS, Backend, spec
        class World(IdealOrchard):
            recovery_config = RecoveryConfig(detach=False)
            recovery_advisor = None
            def scan(self):
                result = super().scan()
                result['occupancy']['5'] = 'uncertain'
                return result
        with tempfile.TemporaryDirectory() as folder:
            journal = Journal(Path(folder)/'events.jsonl')
            world = World(SLOTS)
            try:
                report = Harness(Compiler(Backend(spec(2))), world, journal).run('摘两个。')
            finally:
                journal.close()
        self.assertFalse(report['success'])
        self.assertIn('5', report['unverified'])
        self.assertEqual(world.actual_pick_calls, 1)


if __name__ == '__main__':
    unittest.main()
