"""Read-only instrumentation: preserve policy, scene and termination behavior."""
import sys
import numpy as np
sys.path.insert(0, '/media/fulei/fuleivla/ecm_vla/scripts/harvestmem_v3')
import eval_episode as evaluation

original_snapshot = evaluation._snapshot

def snapshot(u, obs, timestep):
    row = original_snapshot(u, obs, timestep)
    q = u.agent.robot.get_qpos()[0].cpu().numpy()
    v = u.agent.robot.get_qvel()[0].cpu().numpy()
    rest = np.asarray(u.agent.keyframes['rest'].qpos[:7])
    row.update(joint_qpos=q[:7].tolist(), joint_qvel=v[:7].tolist(),
               rest_qpos=rest.tolist(), rest_error_rad=float(abs(q[:7]-rest).max()),
               speed_rad_s=float(abs(v[:7]).max()), finish_streak=int(u.finish_streak),
               grasped=bool(u._grasped()))
    return row

evaluation._snapshot = snapshot

if __name__ == '__main__':
    raise SystemExit(evaluation.main())
