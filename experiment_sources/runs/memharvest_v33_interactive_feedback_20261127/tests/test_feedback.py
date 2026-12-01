import json
from pathlib import Path
import tempfile
import unittest

import numpy as np
from decisions import DecisionTrace
from harness.compiler import Compiler, CompilationError
from harness.memory import Journal
from harness.runtime import Harness
from ideal_orchard import IdealOrchard
from receipts import GripperReceiptTracker


class Backend:
    def __init__(self, value):
        self.value = value

    def generate(self, messages, schema):
        return json.dumps(self.value)


class FeedbackTests(unittest.TestCase):
    def test_no_green_is_explained_without_dispatch_or_substitution(self):
        slots = [dict(id='A',diameter_mm=50,ripeness_score=1,height_m=.5,scarred=False),
                 dict(id='B',diameter_mm=60,ripeness_score=2,height_m=.6,scarred=False)]
        spec = dict(groups=[dict(count=1,mode='exact',where=[dict(field='ripeness_score',op='eq',value=0)],
                                rank=[],ids=[],relax_where=[])],exclude_ids=[])
        trace = DecisionTrace()
        class LiveJournal(Journal):
            def append(self,kind,**values):
                super().append(kind,**values)
                trace.record(kind,values)
        with tempfile.TemporaryDirectory() as folder:
            journal = LiveJournal(Path(folder)/'events.jsonl')
            world = IdealOrchard(slots)
            try:
                report = Harness(Compiler(Backend(spec)),world,journal).run('只摘一个青果。')
            finally:
                journal.close()
        self.assertEqual(world.actual_pick_calls,0)
        self.assertFalse(report['success'])
        self.assertIn('没有符合指令',trace.result_summary(report)['title'])
        self.assertIn('青果 0 颗',trace.result_summary(report)['detail'])

    def test_detachment_contradiction_is_rejected(self):
        answer = dict(cause='contact_without_detach',action='stop',note='尚未脱离')
        for telemetry in (dict(phase='transport'),dict(phase='approach',receipts=dict(detach_confirmed=True))):
            compiler = Compiler(Backend(answer))
            with self.assertRaisesRegex(CompilationError,'contradicts'):
                compiler.diagnose_failure('A',telemetry,[])
            self.assertFalse(compiler.calls[-1]['valid'])
        compiler = Compiler(Backend(answer))
        self.assertEqual(compiler.diagnose_failure('A',dict(phase='contact_without_detach'),[]),answer)
        trace=DecisionTrace()
        entry=trace.record('RECOVERY_DIAGNOSIS',dict(diagnosis=dict(answer=dict(
            cause='uncertain',action='stop',note='fallback',error='contradicts confirmed detachment'),effective_action='stop')))
        self.assertEqual(entry['title'],'VLM 诊断未通过校验')
        self.assertIn('未被采纳',entry['detail'])

    def tracker_after_release(self, *, outside=False):
        tracker = GripperReceiptTracker('A',1,{'A':np.array([0,0,.5])},np.array([0,0,.5]),.1,.1)
        tracker.step(np.array([0,0,.5]),.03,.02,pad_forces=(1,1),basket_support_n=0)
        tracker.step(np.array([0,0,.5]),.03,.02,pad_forces=(1,1),basket_support_n=0)
        tracker.step(np.array([0,0,.5]),.03,.02,pad_forces=(1,1),basket_support_n=0)
        self.assertTrue(tracker.hold_confirmed)
        tracker.step(np.array([.5 if outside else 0,0,.55]),.03,.035,
                     pad_forces=(0,0),basket_support_n=0,release_clearance_m=.04)
        self.assertTrue(tracker.released)
        self.assertFalse(tracker.released_in_basket)
        return tracker

    def test_landing_must_be_stable_and_is_emitted_once(self):
        tracker = self.tracker_after_release()
        for load in (0,.8,0,.9,.8):
            tracker.observe_basket_load(load)
        self.assertFalse(tracker.released_in_basket)
        tracker.observe_basket_load(.85)
        self.assertTrue(tracker.released_in_basket)
        for _ in range(5):tracker.observe_basket_load(.9)
        self.assertEqual(sum(e['type']=='BASKET_LOAD_CONFIRMED' for e in tracker.events),1)

    def test_outside_release_and_expired_or_lost_receipts_do_not_count(self):
        outside = self.tracker_after_release(outside=True)
        for _ in range(3):outside.observe_basket_load(2)
        self.assertFalse(outside.released_in_basket)
        expired = self.tracker_after_release()
        for _ in range(20):expired.observe_basket_load(0)
        for _ in range(3):expired.observe_basket_load(2)
        self.assertFalse(expired.released_in_basket)
        lost = self.tracker_after_release()
        lost.hold_lost = True
        for _ in range(3):lost.observe_basket_load(2)
        self.assertFalse(lost.released_in_basket)

    def test_harness_accepts_delayed_load_only_with_hold_release_and_detach(self):
        from types import SimpleNamespace
        class World:
            recovery_config=SimpleNamespace(detach=True)
            def __init__(self,kinds):self.kinds=kinds
            def pick(self,*args):
                for i,kind in enumerate(self.kinds):
                    yield dict(type=kind,cycle=1,event_id=f'1/{i}',in_basket=False)
            def home(self):pass
        class Log:
            def append(self,*args,**kwargs):pass
        required=['HOLD_CONFIRMED','DETACH_CONFIRMED','RELEASE','BASKET_LOAD_CONFIRMED']
        for missing in (None,'HOLD_CONFIRMED','DETACH_CONFIRMED','RELEASE'):
            h=Harness(None,World([k for k in required if k!=missing]),Log());h.cycles=1
            _,basket,*_=h.receipt('A')
            self.assertEqual(basket,missing is None)


if __name__=='__main__':unittest.main()
