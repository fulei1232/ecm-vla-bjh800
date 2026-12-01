import json
import unittest
from concurrent.futures import ThreadPoolExecutor

import mujoco as mj
import numpy as np

from viewer import FreeViewer, camera_parameters
from decisions import DecisionTrace, compact
from receipts import GripperReceiptTracker


class ConsoleTests(unittest.TestCase):
    def test_camera_validation(self):
        self.assertEqual(camera_parameters('distance=1.2')['distance'], 1.2)
        for query in ('distance=nan','distance=inf','distance=-1','x=99','elevation=90',
                      'azimuth=2&azimuth=3','x=','width=99999','x='+('0'*600)):
            with self.subTest(query=query), self.assertRaises(ValueError):
                camera_parameters(query)

    def test_live_receipts_and_later_journal_are_deduplicated(self):
        trace = DecisionTrace()
        tracker = GripperReceiptTracker('Apple_004',1,{},np.zeros(3),.2,.2,
            on_event=lambda event:trace.record('EXECUTOR_EVENT',{'event':event}))
        event = tracker._emit('PROGRESS_STALLED',phase='approach',remaining=.1,action='stop')
        self.assertEqual(len(trace.entries),1)
        trace.record('EXECUTOR_EVENT',{'event':event})
        self.assertEqual(len(trace.entries),1)
        self.assertEqual(tracker.events,[event])
        self.assertIn('停止',trace.entries[0]['detail'])

    def test_observed_memory_and_structured_decisions(self):
        trace = DecisionTrace()
        trace.record('MEMORY_INITIALIZED',{'nodes':{'A':dict(id='A',diameter_mm=58.1,ripeness_score=.8,attempts=0,evidence_crop_b64='secret')}})
        trace.record('MEMORY_PATCH',dict(id='A',values={'attempts':1}))
        trace.record('PICK_DISPATCHED',dict(target='A',group=0))
        self.assertIn('58.1',trace.entries[-1]['detail'])
        self.assertIn('第 1 次',trace.entries[-1]['detail'])
        self.assertNotIn('secret',json.dumps([trace.nodes,trace.entries]))
        trace.record('RECOVERY_DIAGNOSIS',dict(diagnosis=dict(answer=dict(action='continue',note='仍有移动'),effective_action='stop')))
        self.assertIn('继续执行',trace.entries[-1]['detail'])
        self.assertIn('停止',trace.entries[-1]['detail'])
        self.assertIsNone(compact(float('inf')))
        spec=dict(groups=[dict(count=1,mode='exact',where=[dict(field='ripeness_score',op='ge',value=.7)],rank=[dict(field='diameter_mm',direction='desc')],ids=[],relax_where=[])],exclude_ids=['B'])
        trace.record('SPEC_ACCEPTED',dict(spec=spec))
        self.assertIn('1 颗',trace.entries[-1]['detail'])
        self.assertIn('保留：B',trace.entries[-1]['detail'])

    def test_orbit_uses_frozen_copy_and_does_not_change_simulation(self):
        model = mj.MjModel.from_xml_string('''<mujoco><visual><global offwidth="640" offheight="480"/></visual>
          <worldbody><light pos="0 0 3"/><geom type="plane" size="3 3 .1" rgba=".3 .4 .5 1"/>
          <camera name="policy" pos="2 0 2"/>
          <body pos=".3 0 .3"><freejoint/><geom type="box" size=".2 .1 .3" rgba="1 0 0 1"/></body>
          <geom type="sphere" pos="-.4 .2 .2" size=".2" rgba="0 1 0 1"/></worldbody></mujoco>''')
        data = mj.MjData(model)
        mj.mj_forward(model,data)
        viewer = FreeViewer()
        try:
            viewer.publish(model,data)
            before, cameras = data.qpos.copy(), model.cam_pos.copy()
            front = camera_parameters('azimuth=30&z=.2')
            side = camera_parameters('azimuth=120&z=.2')
            first = viewer.render(front)
            # Live state changes after publication must not leak into the frame.
            data.qpos[0] += 1
            with ThreadPoolExecutor(max_workers=2) as pool:
                a,b=list(pool.map(viewer.render,[front,side]))
            self.assertEqual(first,a)
            self.assertNotEqual(a[0],b[0])
            np.testing.assert_array_equal(data.qpos,before+np.array([1,0,0,0,0,0,0]))
            np.testing.assert_array_equal(model.cam_pos,cameras)
            viewer.publish(model,data)
            self.assertNotEqual(first[0],viewer.render(front)[0])
            self.assertEqual(viewer.metadata()['frame'],2)
        finally:
            viewer.close()
        self.assertFalse(viewer.thread.is_alive())


if __name__ == '__main__':
    unittest.main()
