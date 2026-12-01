from collections import Counter
import fcntl
import json
import os
from pathlib import Path
import sys
from unittest.mock import patch
import eval_g0
import vla_executor
from pi05_policy import Pi05PolicyClient

records = json.loads(Path(sys.argv[1]).read_text())
sys.argv = [sys.argv[0], *sys.argv[2:]]
original_predict = Pi05PolicyClient.predict

def predict_sequentially(client, *args, **kwargs):
    with open(os.environ['GRIP_POLICY_LOCK'], 'a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        return original_predict(client, *args, **kwargs)

def plan(scenes, **kwargs):
    settings = {s['id']: s for s in scenes}
    return [dict(trial_index=i, seed=seed, scene_id=scene, layout=settings[scene]['layout'], target=target,
                 slot_key=f'{scene}:{target}', scene=settings[scene])
            for i,(scene,target,seed) in enumerate(records)]

original_judge = vla_executor.VlaOrchardExecutor.judge_truth
def judge_with_diagnostics(robot):
    report = original_judge(robot)
    trace = robot.traces[-1]
    record = dict(
        scene=robot.setting['id'], target=trace.target, seed=robot.seed,
        events=trace.events, truth=report, held=getattr(robot, '_held_grip', None) is not None,
    )
    with open(Path(os.environ['GRIP_POLICY_LOCK']).with_name(f'diagnostics-{os.getpid()}.jsonl'), 'a') as file:
        file.write(json.dumps(record,ensure_ascii=False)+'\n')
    return report
vla_executor.VlaOrchardExecutor.judge_truth = judge_with_diagnostics

Pi05PolicyClient.predict = predict_sequentially
eval_g0.plan_g0_trials = plan
raise SystemExit(eval_g0.main())
