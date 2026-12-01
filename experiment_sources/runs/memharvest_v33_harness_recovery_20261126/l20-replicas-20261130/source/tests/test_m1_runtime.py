"""M1 CPU regressions: GPU allocation, routing, observed geometry, pure rollout and traces."""
from contextlib import redirect_stderr, redirect_stdout
from dataclasses import asdict
import io
import inspect
import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch
import numpy as np
import test_seq_physttt_runtime as legacy
import test_depth_noise as depth
import run
import pi05_policy as policy

evaluate, executor = depth.evaluate, legacy.executor
SOURCE = Path(__file__).resolve().parents[1]


class GpuTests(unittest.TestCase):
    def test_busy_gpu5_does_not_block(self):
        self.assertEqual(run.select_gpus({3:43202, 5:30383, 6:45595}), (3,6))

    def test_thresholds_and_fallbacks(self):
        for memory, expected in [({3:17999,5:18000,6:34000},(5,6)),
                                 ({3:34000,5:18000,6:33999},(5,3)),
                                 ({3:18000,5:34000,6:0},(3,5)),
                                 ({3:33999,5:33999,6:33999},None)]:
            self.assertEqual(run.select_gpus(memory), expected)

    def test_distinct_explicit_and_safe(self):
        self.assertEqual(run.select_gpus({3:45000,5:45000,6:45000},'5','3'),(5,3))
        self.assertIsNone(run.select_gpus({6:45000},'6','6'))
        for gpu in (0,1,2,4,7):
            with self.assertRaises(ValueError):
                run.select_gpus({gpu:99999}, str(gpu), '6')

    def test_timeout_and_nvidia_query(self):
        args = run.parse_args([])
        with patch.object(run.subprocess,'check_output',return_value='3, 17000\n5, 15000\n6, 33000') as query, \
             patch.object(run.time,'monotonic',side_effect=[0,601]):
            with self.assertRaises(TimeoutError):
                run.wait_for_gpus(args)
        self.assertIn('--query-gpu=index,memory.free', query.call_args.args[0])

    def test_gpu_metadata_survives_status(self):
        with patch.dict(run.SELECTED_GPUS, dict(vlm_gpu=5,policy_gpu=6),clear=True), patch.object(run,'write') as write:
            run.state('EVALUATING')
        self.assertEqual(write.call_args.args[1]['vlm_gpu'],5)
        self.assertEqual(write.call_args.args[1]['policy_gpu'],6)


class RoutingTests(unittest.TestCase):
    def test_every_counterfactual_reaches_server(self):
        for mode in ('physttt','seq_physttt_v2'):
            for flag in ('--cf-eta-zero','--cf-force-write','--cf-shuffle-w'):
                args=run.parse_args(['--policy-mode',mode,flag])
                cmd=run.policy_command(args,Path('/weights'),Path('/assets'))
                server=policy.parse_args(cmd[3:])
                self.assertTrue(getattr(server,flag[2:].replace('-','_')))

    def test_evaluator_flags_and_isolated_sam(self):
        args=run.parse_args(['--pure-vla','--dump-trace','--isolated-sam3'])
        worker=evaluate.parse_args(run.evaluation_command(args,0,SOURCE)[3:])
        self.assertTrue(worker.pure_vla and worker.dump_trace)
        self.assertEqual(worker.sam_url,'http://127.0.0.1:23859')

    def test_invalid_mode_guard_and_gpu_rejected(self):
        for argv in (['--cf-eta-zero'],['--vlm-gpu','0'],['--vlm-gpu','6','--policy-gpu','6'],
                     ['--policy-mode','seq_physttt_v2','--pure-vla','--neural-close-guard']):
            with redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
                run.parse_args(argv)

    def test_pure_disables_all_recovery_bools(self):
        args=SimpleNamespace(disable=[],pure_vla=True,isolation_mode='depth_aware')
        cfg=asdict(evaluate.recovery_config(args))
        self.assertTrue(all(v is False for v in cfg.values() if type(v) is bool))
        args.pure_vla=False
        self.assertEqual(evaluate.recovery_config(args),executor.RecoveryConfig())

    def test_a5_missing_learned_heads_not_fabricated(self):
        checks=policy.validate_self_check(dict(gamma_vis=1.,p_phase=.2,delta_w_norm=3.,
                                              p_safe_close=None,d_pred=None),partial=True)
        self.assertIsNone(checks['p_safe_close'])
        self.assertIsNone(checks['d_pred'])
        self.assertEqual(checks['delta_w_norm'],3.)


class RolloutTests(unittest.TestCase):
    def test_partial_foreground_keeps_observed_anchor(self):
        helper=legacy.ExecutorTests()
        ex=helper.make_executor()
        with patch('robust_perception.slot_depth_stats',return_value={'target':dict(fg_ratio=.75)}):
            helper.predict(ex)
        self.assertFalse(ex.policy.predict.call_args.kwargs['is_occluded'])
        self.assertIsNotNone(ex.policy.predict.call_args.kwargs['target_center_m'])

    def test_pure_close_reaches_physics_without_guard_or_recovery(self):
        ex=legacy.ExecutorTests().make_executor(guard=False,preclose=False)
        ex.pure_vla=True
        ex.max_pick_steps=5
        ex.recovery_config=evaluate.recovery_config(SimpleNamespace(disable=[],pure_vla=True,isolation_mode='depth_aware'))
        guard=Mock(side_effect=AssertionError('close veto'))
        ex._diagnose=Mock(side_effect=AssertionError('diagnosis'))
        ex.refresh_target=Mock(side_effect=AssertionError('refresh'))
        ex.hold_rest=Mock(side_effect=AssertionError('settle'))
        with patch.object(executor,'contact_readings',return_value=((0.,0.),0.,None)):
            list(ex.pick('target',1,guard))
        self.assertEqual(ex._step_physics.call_count,5)
        guard.assert_not_called()
        ex._run_home_policy.assert_not_called()
        ex._diagnose.assert_not_called()

    def test_pure_ignores_passive_hold_lost_abort(self):
        ex=legacy.ExecutorTests().make_executor(guard=False,preclose=False)
        ex.pure_vla=True
        ex.max_pick_steps=4
        ex.recovery_config=evaluate.recovery_config(SimpleNamespace(disable=[],pure_vla=True,isolation_mode='none'))
        with patch.object(executor,'contact_readings',return_value=((0.,0.),0.,None)), \
             patch.object(executor.GripperReceiptTracker,'step',return_value='hold_lost'):
            list(ex.pick('target',1))
        self.assertEqual(ex._step_physics.call_count,4)
        ex._run_home_policy.assert_not_called()

    def test_pure_orchestrator_only_one_dispatch_no_system2_retry(self):
        ex=Mock()
        ex.initial_observation.return_value=[]
        ex.pick.return_value=iter([dict(type='HOLD_LOST')])
        ex.judge_truth.return_value=dict(basket=[])
        ex.physical_target='physical'
        h=Mock(executor=ex,delivered=[],version=1)
        h.goal.return_value=[dict(delivered=[])]
        h.next_target.return_value=('detected',0)
        with patch.object(evaluate,'Memory'):
            evaluate.run_pure_vla(h,'pick target')
        ex.pick.assert_called_once_with('detected',1,close_guard=None)
        ex.home.assert_not_called()
        ex.refresh_target.assert_not_called()
        h.run.assert_not_called()
        h.compiler.arbitrate.assert_not_called()
        self.assertEqual(h.cycles,1)

    def test_trace_records_command_and_observables_and_writes_json(self):
        ex=evaluate.FullObserved.__new__(evaluate.FullObserved)
        ex.policy=SimpleNamespace(last_skill='S')
        ex.cycle=1
        ex.frames=[{}]
        ex.dump_trace=True
        ex._active_target='target'
        ex._perceived_anchors={'target':(np.array([0.,0.,.5]),.03)}
        ex.data=SimpleNamespace(site_xpos=np.array([[0.,0.,.3]]))
        ex.tcp_site=0
        ex._trace_fg_ratio=.75
        ex._last_self_check=dict(gamma_vis=.2,delta_w_norm=.01,p_safe_close=.6,p_phase=.4,d_pred=.1)
        ex.mechanistic_trace=[]
        with patch.object(evaluate.Observed,'_step_physics'):
            ex._step_physics(np.zeros(7),.013)
        row=ex.mechanistic_trace[0]
        self.assertEqual(set(row),{'step','d_t_m','fg_ratio','gamma_vis','delta_w_norm','p_safe_close','p_phase','d_pred','gripper_cmd'})
        self.assertAlmostEqual(row['d_t_m'],.2)
        self.assertEqual(row['gripper_cmd'],.013)
        with tempfile.TemporaryDirectory(dir=SOURCE/'tests') as d:
            evaluate.dump_mechanistic_trace(Path(d),ex.mechanistic_trace)
            self.assertEqual(json.loads((Path(d)/'mechanistic_trace.json').read_text()),[row])

    def test_evaluator_pure_result_trace_and_resume_separation(self):
        observed=Mock()
        observed.__enter__=Mock(return_value=observed)
        observed.__exit__=Mock(return_value=False)
        observed._perceived_anchors=observed._initial_anchors_before_noise=depth.ANCHORS
        observed.cycle_scores=observed.dispatch_inputs=observed.frames=observed.states=observed.traces=[]
        observed.mechanistic_trace=[dict(step=0,d_t_m=.1,fg_ratio=.8,gamma_vis=None,
            delta_w_norm=None,p_safe_close=None,p_phase=None,d_pred=None,gripper_cmd=.02)]
        observed.recovery_log=[]
        observed.peak_pad_force_n=observed.approach_nontarget_contacts=0
        observed.data=SimpleNamespace(time=60.)
        observed.interaction=SimpleNamespace(targets=['physical'],normals=[[0.,0.]])
        observed.judge_truth.return_value=dict(basket=[],detached=[])
        observed._at_rest.return_value=True
        harness=SimpleNamespace(memory=SimpleNamespace(nodes={}))
        with tempfile.TemporaryDirectory(dir=SOURCE/'tests') as folder:
            root=Path(folder)
            case=dict(id='case',shift_mm=50,scene='scene',seed=1,target='physical',
                reference_dynamic_id='target',center_m=list(depth.ANCHORS['target'][0]),instruction='pick target')
            (root/'plan.json').write_text(json.dumps([case]))
            coll=root/'coll';coll.mkdir()
            (coll/'scenes.json').write_text(json.dumps(dict(scenes=[dict(id='scene',slots=[])])))
            client=Mock()
            client.health.return_value=dict(checkpoint=str(root/'weights'))
            args=evaluate.parse_args(['--root',str(root),'--checkpoint','20000',
                '--expected-checkpoint',str(root/'weights'),'--policy-url','http://unused.invalid',
                '--workers','1','--pure-vla','--dump-trace'])
            observed.recovery_config=evaluate.recovery_config(args)
            with patch.object(evaluate,'COLL',coll), patch.object(evaluate,'FullObserved',return_value=observed) as constructor, \
                 patch.object(evaluate,'Pi05PolicyClient',return_value=client), patch.object(evaluate,'Sam3Client'), \
                 patch.object(evaluate,'OnlinePerceptor'),patch.object(evaluate,'Compiler',return_value=SimpleNamespace(calls=[])), \
                 patch.object(evaluate,'Harness',return_value=harness),patch.object(evaluate.Memory,'replay',return_value={}), \
                 patch.object(evaluate,'run_pure_vla',return_value=dict(success=False,attempts=1,retries=0)) as pure, \
                 redirect_stdout(io.StringIO()):
                evaluate.main(args)
                inspect.signature(executor.VlaOrchardExecutor.__init__).bind(None, *constructor.call_args.args, **constructor.call_args.kwargs)
                row=json.loads((root/'20000/case/result.json').read_text())
                self.assertTrue(row['pure_vla'])
                self.assertEqual(row['report']['retries'],0)
                self.assertEqual(json.loads((root/'20000/case/mechanistic_trace.json').read_text()),
                                 observed.mechanistic_trace)
                pure.assert_called_once()
                args.pure_vla=False
                with self.assertRaisesRegex(ValueError,'Pure VLA'):
                    evaluate.main(args)

    def test_a5_http_partial_telemetry_and_session(self):
        helper=legacy.HttpTests();helper.setUp()
        try:
            checks=dict(gamma_vis=.4,p_safe_close=None,p_phase=.2,d_pred=None,delta_w_norm=.01)
            fake=SimpleNamespace(predict=Mock(return_value=dict(actions=np.zeros((20,8)),self_check=checks)))
            helper.server.RequestHandlerClass=policy.make_policy_handler(fake,policy.mode_metadata('physttt'))
            client=policy.Pi05PolicyClient(helper.url)
            client.health()
            actions=client.predict(helper.rgb,helper.rgb,helper.raw,session_id='a5',reset_memory=True)
            self.assertEqual(actions.shape,(20,8))
            self.assertEqual(client.last_self_check,checks)
            self.assertEqual(fake.predict.call_args.kwargs['session_id'],'a5')
            self.assertTrue(fake.predict.call_args.kwargs['reset_memory'])
        finally:
            helper.tearDown()


if __name__=='__main__':
    unittest.main()
