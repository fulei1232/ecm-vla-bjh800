"""Fixed feedback length with optional uniform joint-command smoothing."""
import json
import os
from pathlib import Path
import numpy as np
from observe_eval import evaluation
from openpi_client import websocket_client_policy as wcp
from command_smoother import CommandSmoother

chunk=int(os.environ['COUNT_ACTION_CHUNK'])
assert chunk in (4,8)
alpha=float(os.environ.get('COUNT_FILTER_ALPHA','1'))
smoother=CommandSmoother(alpha)
original_infer=wcp.MMEVLAWebsocketClientPolicy.infer
original_reset=wcp.MMEVLAWebsocketClientPolicy.reset

def reset(self,*args,**kwargs):
    smoother.reset()
    return original_reset(self,*args,**kwargs)

def infer(self,obs):
    result=original_infer(self,obs)
    raw=np.asarray(result['actions'])[:chunk].copy()
    result['actions']=raw if alpha==1 else smoother(raw,obs['observation/state'])
    with Path(os.environ['COUNT_FILTER_LOG']).open('a') as f:
        f.write(json.dumps({'raw_actions':raw.tolist(),'executed_actions':result['actions'].tolist(),
            'alpha':alpha,'chunk':chunk,'current_joint_state':np.asarray(obs['observation/state'])[:7].tolist()})+'\n')
    return result

wcp.MMEVLAWebsocketClientPolicy.reset=reset
wcp.MMEVLAWebsocketClientPolicy.infer=infer

if __name__=='__main__':raise SystemExit(evaluation.main())
