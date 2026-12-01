"""Physical action errors by phase, on recorded training observations and full history."""
import argparse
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
    client=wcp.MMEVLAWebsocketClientPolicy('127.0.0.1',a.port)
    a.context.write_text(json.dumps({'memory':'uniform'}));rows=[]
    rest=np.asarray([-1.7306,-.5484,-.0061,2.0666,-.181,.0534,-1.3933])
    for seed in (7,37,87):
        a.context.with_suffix('.seed.json').write_text(json.dumps({'seed':seed}))
        for phase,t in [('start',30),('continue',164),('stop_correct',297),('stop_hold',324)]:
            reset_replay_history(client,replay,t);f=replay['frames'][t]
            obs={'observation/image':f['front'],'observation/wrist_image':f['wrist'],
                 'observation/state':f['state'],'prompt':replay['instruction'].lower()}
            predicted=np.asarray(client.infer(obs)['actions'])[:8]
            expert=np.stack([replay['actions'][i] for i in range(t,t+8)])
            row={'policy_seed':seed,'phase':phase,'timestep':t,
                 'first8_joint_mae_rad':float(abs(predicted[:,:7]-expert[:,:7]).mean()),
                 'first8_joint_max_error_rad':float(abs(predicted[:,:7]-expert[:,:7]).max()),
                 'first8_motion_from_current_rad':float(abs(predicted[:,:7]-f['state'][:7]).mean()),
                 'first8_expert_motion_from_current_rad':float(abs(expert[:,:7]-f['state'][:7]).mean()),
                 'first8_max_rest_target_error_rad':float(abs(predicted[:,:7]-rest).max()),
                 'gripper_sign_match':bool(np.array_equal(predicted[:,7]>0,expert[:,7]>0))}
            if phase=='stop_hold':
                reset_replay_history(client,replay,t);obs['observation/state']=f['state'].copy();obs['observation/state'][2]+=.08
                shifted=np.asarray(client.infer(obs)['actions'])[:8]
                row['absolute_target_change_for_joint3_plus008']=float(abs(shifted[:,:7]-predicted[:,:7]).max())
            rows.append(row)
    a.out.write_text(json.dumps(rows,indent=2));print(json.dumps(rows),flush=True)

if __name__=='__main__':main()
