"""Independently check saved learner commands and expert final simulator states."""
import json
from concurrent.futures import ProcessPoolExecutor
import numpy as np
from collect_dagger import *

root=REPO/'runs/memharvest_v33_dagger_r1_1000_20261126'
def audit_episode(marker):
    dest=marker.parent
    if (dest/'motion-audit.json').exists():
        return json.loads((dest/'motion-audit.json').read_text())
    case=json.loads((dest/'case.json').read_text())
    with VlaOrchardExecutor(REPO,COLL,case['setting'],None,gripper_design='cradle') as ex, \
            np.load(dest/'expert.npz',allow_pickle=False) as raw, \
            np.load(dest/'learner-prefix.npz',allow_pickle=False) as prefix, \
            np.load(dest/'handoff.npz',allow_pickle=False) as h:
        qpos,eq=raw['qpos'],raw['eq_active']
        assert np.array_equal(qpos[0],h['qpos']) and np.array_equal(raw['qvel'][0],h['qvel'])
        arm,jaw=action_to_ctrl(prefix['action'][-1],prefix['ctrl'][-1,ex.act_arm],smooth_alpha=.5)
        assert np.allclose(h['ctrl'][ex.act_arm],arm,atol=1e-7)
        assert np.allclose(h['ctrl'][ex.act_jaws],jaw,atol=1e-7)
        assert np.isclose(float(h['time_s'])-prefix['time_s'][-1],.1,atol=1e-8)
        intended=ex.model.equality('stem_'+case['target']).id
        assert eq[0,intended] and not eq[-1,intended]
        assert np.all(np.diff(eq[:,intended].astype(int))<=0)
        for slot in case['setting']['slots']:
            if slot['present'] and slot['id']!=case['target']:
                assert eq[:,ex.model.equality('stem_'+slot['id']).id].all()
        ex.data.qpos[:]=qpos[-1]
        ex.data.qvel[:]=raw['qvel'][-1]
        ex.data.eq_active[:]=eq[-1]
        mj.mj_forward(ex.model,ex.data)
        truth=ex.judge_truth()
        assert truth['basket']==[case['target']] and truth['detached']==[case['target']] and ex._at_rest()
        report=dict(episode=case['id'],passed=True,final_truth=truth,
                    learner_command_matches_handoff=True,zero_handoff_state_error=True,no_reweld=True)
        dump(dest/'motion-audit.json',report)
        print('MOTION VERIFIED',case['id'],flush=True)
        return report


if __name__=='__main__':
    with ProcessPoolExecutor(max_workers=8) as pool:
        reports=list(pool.map(audit_episode,sorted(root.glob('episodes/*/accepted.json'))))
    dump(root/'motion-audit.json',dict(episodes=len(reports),passed=all(r['passed'] for r in reports),records=reports))
