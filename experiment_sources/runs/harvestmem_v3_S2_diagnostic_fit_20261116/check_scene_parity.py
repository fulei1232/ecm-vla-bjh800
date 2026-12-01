"""Pixel/state equality against S1 at t=0..30, before any policy action."""
import hashlib
import json
from pathlib import Path
import sys
import h5py
import numpy as np

ROOT=Path('/media/fulei/fuleivla/ecm_vla')
RUN=ROOT/'runs/harvestmem_v3_S2_diagnostic_fit_20261116'
sys.path[:0]=[str(ROOT),str(ROOT/'src'),str(ROOT/'scripts'),str(ROOT/'scripts/harvestmem_v3')]
from eval_episode import make_env, _front_wrist_state, _instruction_selfcheck

results=[]
for split,ep in [('train',0),('train',1),('dev',200)]:
    seed=(4100000 if split=='train' else 4200000)+16*ep
    folder='train_clean' if split=='train' else 'dev_expert'
    path=ROOT/'results/harvestmem_v3_S1/replays'/folder/'count'/f'ep{ep}_attempt0/demo.h5'
    env,_=make_env('count')
    _instruction_selfcheck()
    obs,_=env.reset(seed=seed)
    u=env.unwrapped
    front,wrist,state=_front_wrist_state(u,obs)
    fixed=np.r_[state[:7],1.0].astype(np.float32)
    differences=[]
    with h5py.File(path,'r') as f:
        group=f[next(k for k in f if k.startswith('episode_'))]
        for t in range(31):
            o=group[f'timestep_{t}/obs']
            expected={'front':np.asarray(o['front_rgb'][()]),'wrist':np.asarray(o['wrist_rgb'][()]),
                      'state':np.r_[o['joint_state'][()],o['gripper_state'][()][:1]].astype(np.float32)}
            actual={'front':front,'wrist':wrist,'state':state}
            diff={k:float(np.max(np.abs(actual[k].astype(float)-v.astype(float)))) for k,v in expected.items()}
            differences.append(diff)
            if t<30:
                obs,*_=env.step(fixed)
                front,wrist,state=_front_wrist_state(u,obs)
    env.close()
    row={'split':split,'episode':ep,'seed':seed,'max_abs':{k:max(d[k] for d in differences) for k in ('front','wrist','state')},'frames':31}
    print(json.dumps(row),flush=True)
    assert all(v==0 for v in row['max_abs'].values()),row
    results.append(row)
(RUN/'scene_parity.json').write_text(json.dumps(results,indent=2))
