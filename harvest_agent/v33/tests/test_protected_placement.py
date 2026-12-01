from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from harness.compiler import Compiler
from harness.memory import Journal
from harness.runtime import Harness
from ideal_orchard import IdealOrchard
from test_runtime import Backend, SLOTS


class ProtectedPlacementTests(unittest.TestCase):
    def test_blocked_placement_preserves_grip_and_stops_more_picks(self):
        class HeldFruit(IdealOrchard):
            home_calls = 0
            picked = []

            def home(self):
                self.home_calls += 1
                super().home()

            def pick(self, target, cycle, guard):
                self.picked.append(target)
                yield dict(type='HOLD_CONFIRMED', cycle=cycle, event_id=f'{cycle}/1')
                yield dict(type='PLACEMENT_BLOCKED', cycle=cycle, event_id=f'{cycle}/2',
                           reason='transport_timeout')

        with TemporaryDirectory() as folder:
            journal = Journal(Path(folder) / 'events.jsonl')
            world = HeldFruit(SLOTS)
            try:
                report = Harness(Compiler(Backend()), world, journal).run('摘两个。')
            finally:
                journal.close()
        self.assertEqual(report['state'], 'blocked')
        self.assertFalse(report['success'])
        self.assertEqual(report['attempts'], 1)
        self.assertEqual(report['unverified'], world.picked)
        self.assertEqual(world.home_calls, 1)
        self.assertEqual(world.held_rest_steps, 0)
