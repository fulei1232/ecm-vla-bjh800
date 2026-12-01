"""Paired pure-policy gripper probes; truth is recorded only for scoring."""

import fcntl
import json
import os
from pathlib import Path
import sys

import numpy as np
import eval_g0
from pi05_policy import Pi05PolicyClient
from vla_executor import VlaOrchardExecutor


records = json.loads(Path(sys.argv[1]).read_text())
sys.argv = [sys.argv[0], *sys.argv[2:]]
out = Path(sys.argv[sys.argv.index('--out') + 1])
original_predict = Pi05PolicyClient.predict


def predict(client, *args, **kwargs):
    client.last_skill = kwargs.get('skill')
    with open(os.environ['GRIP_POLICY_LOCK'], 'a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        return original_predict(client, *args, **kwargs)


class Instrumented(VlaOrchardExecutor):
    def __init__(self, *args, **kwargs):
        kwargs['gripper_design'] = os.environ['GRIP_DESIGN']
        self.observer_frames = []
        super().__init__(*args, **kwargs)

    def _step_physics(self, arm_ctrl, jaw_ctrl_m):
        super()._step_physics(arm_ctrl, jaw_ctrl_m)
        m, d = self.model, self.data
        floor = m.geom('basket_floor')
        floor_top = float(d.geom_xpos[floor.id, 2] + floor.size[2])
        fruit = {}
        for i, name in enumerate(self.interaction.targets):
            g = m.geom(f'{name}_contact')
            radius_z = np.linalg.norm(d.geom_xmat[g.id].reshape(3, 3)[2] * g.size)
            fruit[name] = dict(xyz=d.geom_xpos[g.id].tolist(),
                               floor_clearance_mm=float(1000 * (d.geom_xpos[g.id, 2] - radius_z - floor_top)),
                               pads=self.interaction.normals[i].tolist(),
                               attached=bool(d.eq_active[self.interaction.welds[i]]))
        self.observer_frames.append(dict(t=float(d.time), skill=getattr(self.policy, 'last_skill', None),
                                         jaw_cmd=float(jaw_ctrl_m), jaw_pos=d.qpos[self.jaws].tolist(),
                                         arm_cmd=np.asarray(arm_ctrl).tolist(),
                                         arm_pos=d.qpos[self.arm].tolist(), fruit=fruit))

    def __exit__(self, *exc):
        out.mkdir(parents=True, exist_ok=True)
        (out / f'trace-{self.seed}.json').write_text(json.dumps(self.observer_frames))
        return super().__exit__(*exc)


def plan(scenes, **kwargs):
    settings = {s['id']: s for s in scenes}
    return [dict(trial_index=i, seed=seed, scene_id=scene, layout=settings[scene]['layout'], target=target,
                 slot_key=f'{scene}:{target}', scene=settings[scene])
            for i, (scene, target, seed) in enumerate(records)]


Pi05PolicyClient.predict = predict
eval_g0.VlaOrchardExecutor = Instrumented
eval_g0.plan_g0_trials = plan
raise SystemExit(eval_g0.main())
