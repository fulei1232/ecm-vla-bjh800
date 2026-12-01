"""Controlled input interventions with identical images, history indices and RNG."""
import argparse
import copy
import json
from pathlib import Path
import sys
import numpy as np
ROOT=Path('/media/fulei/fuleivla/ecm_vla')
sys.path.insert(0,str(ROOT/'scripts/harvestmem_v3'))
from open_loop import _load_replay,reset_replay_history
from openpi_client import websocket_client_policy as wcp

def main():
    p=argparse.ArgumentParser();p.add_argument('--port',type=int,required=True)
    p.add_argument('--context',type=Path,required=True);p.add_argument('--out',type=Path,required=True);a=p.parse_args()
    replay=_load_replay(ROOT/'results/harvestmem_v3_S1/replays/train_clean/count/ep0_attempt0')
    t=297;client=wcp.MMEVLAWebsocketClientPolicy('127.0.0.1',a.port)
    a.context.write_text(json.dumps({'memory':'uniform'}));predictions={};states={}
    for mode in ('base','current_joint3_plus_008','current_joint1_minus_008','history_joint3_plus_008'):
        changed=copy.deepcopy(replay)
        if mode=='history_joint3_plus_008':
            for f in changed['frames']:f['state'][2]+=.08
        reset_replay_history(client,changed,t)
        f=replay['frames'][t];state=f['state'].copy()
        if mode=='current_joint3_plus_008':state[2]+=.08
        if mode=='current_joint1_minus_008':state[0]-=.08
        predictions[mode]=np.asarray(client.infer({'observation/image':f['front'],'observation/wrist_image':f['wrist'],
            'observation/state':state,'prompt':replay['instruction'].lower()})['actions'])
        states[mode]=state
    delta=predictions['current_joint3_plus_008'][:,:7]-predictions['base'][:,:7]
    expected=states['current_joint3_plus_008'][:7]-states['base'][:7]
    joint1_shift=states['current_joint1_minus_008'][0]-states['base'][0]
    joint1_action_shift=predictions['current_joint1_minus_008'][:,0]-predictions['base'][:,0]
    result={'step':t,'current_state_shift_rad':float(expected[2]),
            'relative_action_max_change':float(abs(delta-expected).max()),
            'history_state_action_max_change':float(abs(predictions['history_joint3_plus_008']-predictions['base']).max()),
            'joint3_mean_correction_gain':float(1-np.mean(delta[:,2])/expected[2]),
            'joint1_mean_correction_gain':float(1-np.mean(joint1_action_shift)/joint1_shift),
            'interpretation':'Current state sensitivity after enabling proprioception; history state remains disabled.'}
    a.out.write_text(json.dumps(result,indent=2));print(json.dumps(result),flush=True)
    assert result['relative_action_max_change']>1e-5 and result['history_state_action_max_change']<2e-6

if __name__=='__main__':main()
