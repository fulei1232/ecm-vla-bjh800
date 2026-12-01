"""Replay only a recorded learner handoff to diagnose the offline expert."""
import json
from pathlib import Path
import sys
import mujoco as mj
import numpy as np
from collect_dagger import *

root=REPO/'runs/memharvest_v33_dagger_r1_20261126'
dest=root/'episodes'/sys.argv[1]
case=json.loads((dest/'case.json').read_text())
frozen=json.loads((COLL/'fixed-trajectories.json').read_text())
with VlaOrchardExecutor(REPO,COLL,case['setting'],None,gripper_design='cradle') as ex:
    s=np.load(dest/'handoff.npz',allow_pickle=False)
    mj.mj_setState(ex.model,ex.data,s['integration_state'],int(s['state_spec']))
    mj.mj_forward(ex.model,ex.data)
    for key,field in [('rest','interaction_rest'),('over_time','interaction_over_time'),('bilateral_time','interaction_bilateral_time')]:
        getattr(ex.interaction,key)[:]=s[field]
    try:
        result,raw=expert(ex,case['target'],frozen)
        print(json.dumps(result))
        np.savez_compressed(dest/'debug-expert.npz',**raw)
    except Exception as error:
        print(repr(error))
        print('fruit',ex.data.xpos[ex.model.body(case['target']).id],'tcp',ex.data.site_xpos[ex.tcp_site])
        print('normals',ex.interaction.normals.tolist(),'events',ex.interaction.events)
