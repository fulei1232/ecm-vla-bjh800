"""Fixed feedback length with optional uniform joint-command smoothing."""
import argparse
import json
import os
from pathlib import Path
import numpy as np
from observe_eval import evaluation
from openpi_client import websocket_client_policy as wcp
from command_smoother import CommandSmoother

parser=argparse.ArgumentParser(add_help=False)
parser.add_argument('--checkpoint',type=Path,required=True)
parser.add_argument('--out',type=Path,required=True)
args,_=parser.parse_known_args()
settings=json.loads((args.checkpoint.parent/'execution_config.json').read_text())
if set(settings)!={'chunk','joint_alpha'}:raise ValueError(f'Invalid execution configuration: {settings}')
chunk=settings['chunk'];alpha=settings['joint_alpha']
if type(chunk) is not int or not 1<=chunk<=16:raise ValueError('chunk must be an integer in [1,16]')
if type(alpha) not in (int,float) or not 0<alpha<=1:raise ValueError('joint_alpha must be in (0,1]')
log_path=args.out/'filter_trace.jsonl'
print('Checkpoint execution settings:',settings,flush=True)
smoother=CommandSmoother(alpha)
original_infer=wcp.MMEVLAWebsocketClientPolicy.infer
original_reset=wcp.MMEVLAWebsocketClientPolicy.reset

def reset(self,*args,**kwargs):
    smoother.reset()
    return original_reset(self,*args,**kwargs)

def infer(self,obs):
    result=original_infer(self,obs)
    full_prediction=np.asarray(result['actions']).copy()
    raw=full_prediction[:chunk].copy()
    result['actions']=raw if alpha==1 else smoother(raw,obs['observation/state'])
    with log_path.open('a') as f:
        f.write(json.dumps({'raw_actions':raw.tolist(),'executed_actions':result['actions'].tolist(),
            'alpha':alpha,'chunk':chunk,'current_joint_state':np.asarray(obs['observation/state'])[:7].tolist(),
            'memory_audit':result.get('memory_audit'),'count_readout':result.get('count_readout'),
            'predicted_actions':full_prediction.tolist()})+'\n')
    return result

wcp.MMEVLAWebsocketClientPolicy.reset=reset
wcp.MMEVLAWebsocketClientPolicy.infer=infer

if __name__=='__main__':raise SystemExit(evaluation.main())
