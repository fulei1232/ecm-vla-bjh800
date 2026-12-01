"""A-01: inspect the existing simulator without stepping or loading a policy."""
import json
from pathlib import Path

import numpy as np
from PIL import Image

from eval_episode import make_env


def array(value):
    return value.detach().cpu().numpy() if hasattr(value, "detach") else np.asarray(value)


run = Path('/media/fulei/fuleivla/ecm_vla/runs/hm4_A01_20261119')
env, budget = make_env('count')
try:
    obs, _ = env.reset(seed=4200000)
    u = env.unwrapped
    result = dict(seed=4200000, control_freq=int(u.control_freq),
                  sim_freq=int(u.sim_freq), budget=budget,
                  arm_joint_names=list(u.agent.arm_joint_names),
                  rest_qpos=np.asarray(u.agent.keyframes['rest'].qpos).tolist(),
                  cameras={}, actions_executed=0)
    assert result['control_freq'] > 0
    for name in ('front_camera', 'hand_camera'):
        rgb = array(obs['sensor_data'][name]['rgb'])[0]
        params = {key: array(value)[0] for key, value in obs['sensor_param'][name].items()}
        intrinsic, extrinsic = params['intrinsic_cv'], params['extrinsic_cv']
        assert rgb.ndim == 3 and rgb.shape[-1] == 3
        assert intrinsic.shape == (3, 3) and intrinsic[0, 0] > 0 and intrinsic[1, 1] > 0
        assert extrinsic.shape == (3, 4) and np.isfinite(extrinsic).all()
        assert np.allclose(extrinsic[:, :3] @ extrinsic[:, :3].T, np.eye(3), atol=1e-5)
        image_path = run / 'sensors' / (name + '.png')
        image_path.parent.mkdir(parents=True, exist_ok=True)
        assert not image_path.exists()
        Image.fromarray(rgb.astype(np.uint8)).save(image_path)
        result['cameras'][name] = dict(rgb_shape=list(rgb.shape),
                                      params={key: value.tolist() for key, value in params.items()},
                                      image=str(image_path))
    print('HM4_A01_RESULT=' + json.dumps(result), flush=True)
finally:
    env.close()
