"""Frozen full-Harness comparison: observed Chinese ID instruction, S/R VLA only."""
import argparse
from dataclasses import asdict
import fcntl
import hashlib
import json
import os
from pathlib import Path
from time import perf_counter
import urllib.request

import numpy as np
from PIL import Image
from generalize import COLL, REPO, Observed, dump, setting_for
from harness.compiler import Compiler
from harness.memory import Journal, Memory
from harness.runtime import Harness
from harness.isolate import isolate
from online_perception import OnlinePerceptor, Sam3Client
from pi05_policy import Pi05PolicyClient
from recovery import RecoveryConfig
from vla_executor import build_non_target_slots


class Backend:
    def generate(self, messages, schema):
        request=urllib.request.Request('http://127.0.0.1:23858',
            data=json.dumps(dict(messages=messages,schema=schema)).encode(),
            headers={'Content-Type':'application/json'})
        with urllib.request.urlopen(request,timeout=240) as response:
            return json.load(response)['raw']


class RecordedJournal(Journal):
    def __init__(self,path,case_id):
        super().__init__(path)
        self.rows=[]
        self.case_id=case_id

    def append(self,kind,**data):
        super().append(kind,**data)
        self.rows.append(dict(type=kind,**data))
        if kind in ('SPEC_ACCEPTED','PICK_DISPATCHED','CLOSE_VETO','VERDICT','SETTLEMENT','EXECUTION_STOPPED','COMPILATION_REJECTED'):
            print(json.dumps(dict(case=self.case_id,event=kind,cycle=data.get('cycle'),
                                  target=data.get('target'),verdict=data.get('verdict'),report=data.get('report')),
                             ensure_ascii=False),flush=True)


class FullObserved(Observed):
    def __init__(self,*args,**kwargs):
        self.cycle_scores=[]
        self.dispatch_inputs=[]
        super().__init__(*args,**kwargs)

    def _step_physics(self,arm_ctrl,jaw_ctrl_m):
        assert self.policy.last_skill in ('S','R'), 'Non-policy control command'
        super()._step_physics(arm_ctrl,jaw_ctrl_m)
        self.frames[-1]['cycle']=self.cycle

    def pick(self,target,cycle,close_guard=None):
        assert close_guard is not None, 'Full Harness close guard is required'
        rgb,depth,wrist,cam=self.render_sensors()
        slots=build_non_target_slots(target,self.setting['slots'],self._perceived_anchors,
                                     radius_padding_m=self.radius_padding_m,stem_extension_m=self.stem_extension_m)
        isolated,opacity=isolate(rgb,depth,cam,slots,depth_kind='z')
        if cycle==1:
            Image.fromarray(rgb).save(self.output/'initial-environment.png')
            Image.fromarray(isolated).save(self.output/'initial-isolated.png')
            Image.fromarray(wrist).save(self.output/'initial-wrist.png')
        self.dispatch_inputs.append(dict(cycle=cycle,target=target,
            isolated_sha256=hashlib.sha256(isolated.tobytes()).hexdigest(),
            wrist_sha256=hashlib.sha256(wrist.tobytes()).hexdigest()))
        start=float(self.data.time)
        yield from super().pick(target,cycle,close_guard)
        trace=self.traces[-1]
        truth=self.judge_truth()
        tid=self.interaction.targets.index(self.physical_target)
        held=bool(max(self.interaction.normals[tid])>=.25)
        self.cycle_scores.append(dict(cycle=cycle,start_time=start,end_time=float(self.data.time),
            trace=asdict(trace),truth=truth,returned_open=self._at_rest(),still_held=held,
            strict_success=bool(self.physical_target in truth['basket'] and trace.released_in_basket
                and self._at_rest() and not held and not trace.timed_out and not trace.vetoed
                and not trace.hold_lost and set(truth['detached'])=={self.physical_target})))


def main(args):
    cases=json.loads((args.root/'plan.json').read_text())
    assert len(cases)==18 and all(c['shift_mm'] in (50,100) for c in cases)
    scenes={s['id']:s for s in json.loads((COLL/'scenes.json').read_text())['scenes']}
    out=args.root/str(args.checkpoint)
    out.mkdir(exist_ok=True)
    policy=Pi05PolicyClient(args.policy_url)
    health=policy.health()
    assert Path(health['checkpoint']).resolve()==args.expected_checkpoint.resolve(), health
    dump(out/f'policy-{args.worker}.json',health)
    original=policy.predict
    policy_calls=[0]
    port=args.policy_url.rsplit(':',1)[-1]
    def predict(*p,**kw):
        policy.last_skill=kw.get('skill')
        policy_calls[0] += 1
        with (args.root/f'policy-{port}.lock').open('a') as lock:
            fcntl.flock(lock,fcntl.LOCK_EX)
            return original(*p,**kw)
    policy.predict=predict
    segmenter=Sam3Client('http://127.0.0.1:23851')
    original_segment=segmenter.segment
    def segment(*p, **kw):
        with (args.root/'sam3.lock').open('a') as lock:
            fcntl.flock(lock, fcntl.LOCK_EX)
            return original_segment(*p, **kw)
    segmenter.segment=segment
    perceptor=OnlinePerceptor(segmenter,use_dynamic_ids=True)
    for index,case in enumerate(cases):
        if index%args.workers!=args.worker:
            continue
        if args.case_id and case['id']!=args.case_id:
            continue
        dest=out/case['id']
        if (dest/'result.json').exists():
            continue
        dest.mkdir(exist_ok=True)
        if (dest/'events.jsonl').exists():
            raise RuntimeError(f'Unfinished run requires explicit preservation before restart: {dest}')
        started=perf_counter()
        policy_calls[0]=0
        setting=setting_for(case,scenes)
        compiler=Compiler(Backend())
        journal=RecordedJournal(dest/'events.jsonl',case['id'])
        with FullObserved(REPO,COLL,setting,policy,perceptor=perceptor,seed=case['seed'],
                          gripper_design='cradle',max_pick_steps=600,max_home_steps=150,
                          execute_steps=4,smooth_alpha=.5,evidence_dir=dest/'evidence',
                          recovery_config=RecoveryConfig(**{k:False for k in args.disable})) as ex:
            ex.output=dest
            ex.physical_target=case['target']
            # Same initial scan as previous test; cached for Harness.run, no true anchor injection.
            initial=ex.initial_observation()
            anchors=dict(ex._perceived_anchors)
            ref=case['reference_dynamic_id']
            expected_error=float(1000*np.linalg.norm(np.array(anchors[ref][0])-case['center_m'])) if ref in anchors else None
            initial_target_matched=expected_error is not None and expected_error<=45
            harness=Harness(compiler,ex,journal)
            try:
                report=harness.run(case['instruction'])
                truth=ex.judge_truth()
            finally:
                journal.close()
            assert Memory.replay(dest/'events.jsonl')==harness.memory.nodes
            traces=[asdict(t) for t in ex.traces]
            last=traces[-1] if traces else {}
            target=case['target']
            tid=ex.interaction.targets.index(target)
            held=bool(max(ex.interaction.normals[tid])>=.25)
            physically_successful=bool(target in truth['basket'] and last.get('released_in_basket')
                and ex._at_rest() and not held and not last.get('timed_out') and not last.get('vetoed')
                and not last.get('hold_lost') and set(truth['detached'])=={target})
            dispatches=[r for r in journal.rows if r['type']=='PICK_DISPATCHED']
            selection_correct=bool(dispatches and initial_target_matched and all(d['target']==ref for d in dispatches))
            row=dict(**case,checkpoint=args.checkpoint,policy=health,elapsed_s=round(perf_counter()-started,2),
                initial_anchors=anchors,initial_target_matched=initial_target_matched,
                initial_anchor_error_mm=expected_error,selection_correct=selection_correct,
                report=report,truth=truth,traces=traces,cycle_scores=ex.cycle_scores,
                vlm_calls=compiler.calls,dispatch_inputs=ex.dispatch_inputs,
                first_attempt_success=bool(ex.cycle_scores and ex.cycle_scores[0]['strict_success']),
                physical_success=physically_successful,
                strict_success=bool(physically_successful and report['success'] and selection_correct),
                wrong_pick=bool(set(truth['basket'])-{target}),
                collateral_detachment=bool(set(truth['detached'])-{target}),
                target_detached=target in truth['detached'],target_in_basket=target in truth['basket'],
                returned_open=ex._at_rest(),still_held=held,
                close_vetoes=sum(r['type']=='CLOSE_VETO' for r in journal.rows),
                arbitrations=sum(r['type']=='ARBITRATION' for r in journal.rows),
                scans=sum(r['type']=='SCAN' for r in journal.rows),
                recovery_config=asdict(ex.recovery_config), recovery_log=ex.recovery_log,
                simulation_s=float(ex.data.time),
                policy_calls=policy_calls[0],
                policy_calls_are_S_or_R=all(f['skill'] in ('S','R') for f in ex.frames))
            dump(dest/'trace.json',ex.frames)
            if ex.states:
                np.savez_compressed(dest/'replay.npz',qpos=np.array([s[0] for s in ex.states]),
                                    eq_active=np.array([s[1] for s in ex.states]),times=np.array([s[2] for s in ex.states]))
            dump(dest/'result.json',row)
            print(json.dumps(dict(done=case['id'],checkpoint=args.checkpoint,
                                  strict_success=row['strict_success'],physical_success=physically_successful,
                                  reported_success=report['success'],attempts=report['attempts'],
                                  retries=report['retries'],wrong=row['wrong_pick'],elapsed_s=row['elapsed_s']),
                             ensure_ascii=False),flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--root',type=Path,required=True)
    p.add_argument('--checkpoint',type=int,required=True)
    p.add_argument('--expected-checkpoint',type=Path,required=True)
    p.add_argument('--case-id')
    p.add_argument('--disable', nargs='*', default=[], choices=[k for k,v in asdict(RecoveryConfig()).items() if type(v) is bool])
    p.add_argument('--policy-url',required=True)
    p.add_argument('--worker',type=int,default=0)
    p.add_argument('--workers',type=int,default=4)
    main(p.parse_args())
