"""Five phases of the selected layout, each with full history and identical RNG reset."""
import argparse
import json
from pathlib import Path
import sys
import numpy as np

ROOT=Path('/media/fulei/fuleivla/ecm_vla')
sys.path.insert(0,str(ROOT/'scripts/harvestmem_v3'))
from open_loop import _load_replay, reset_replay_history
from openpi_client import websocket_client_policy as wcp


def select_points(replay, gt):
    starts=[x['timestep'] for x in gt if x.get('phase')=='reach' and x.get('n_picked_so_far')==0]
    next_pick=[x['timestep'] for x in gt if x.get('phase')=='reach' and x.get('n_picked_so_far')==1]
    close=[x for x in gt if x.get('phase')=='approach' and x.get('n_picked_so_far')==0]
    stop=[t for t in replay['actions'] if replay['grounded'][t]=='return to rest and hold still']
    points=[('start',min(starts)),('approach',min(close,key=lambda x:x['fruit_distance'])['timestep']),
            ('continue',min(next_pick)),('stop',min(stop)),('hold',max(stop)-15)]
    assert all(t in replay['actions'] for _,t in points)
    return points


def main():
    p=argparse.ArgumentParser()
    p.add_argument('--port',type=int,required=True)
    p.add_argument('--context',type=Path,required=True)
    p.add_argument('--out',type=Path,required=True)
    a=p.parse_args()
    folder=ROOT/'results/harvestmem_v3_S1/replays/train_clean/count/ep0_attempt0'
    replay=_load_replay(folder)
    gt=[json.loads(x) for x in (folder/'demo_gt.jsonl').read_text().splitlines()]
    assert replay['task']=='count'
    a.context.write_text(json.dumps({'memory':'uniform'}))
    client=wcp.MMEVLAWebsocketClientPolicy('127.0.0.1',a.port)
    records=[]
    for label,t in select_points(replay,gt):
        reset_replay_history(client,replay,t)
        f=replay['frames'][t]
        pred=np.asarray(client.infer({'observation/image':f['front'],'observation/wrist_image':f['wrist'],
            'observation/state':f['state'],'prompt':replay['instruction'].lower()})['actions'])[:16]
        expert=np.stack([replay['actions'][i] for i in range(t,t+16) if i in replay['actions']])
        pred=pred[:len(expert)]
        motion=float(np.abs(pred[:,:7]-f['state'][:7]).mean())
        idle=float(np.abs(expert[:,:7]-f['state'][:7]).mean())
        mae=float(np.abs(pred[:,:7]-expert[:,:7]).mean())
        row={'phase':label,'timestep':t,'history_frames':t+1,'model_mae_rad':mae,
             'expert_motion_rad':idle,'predicted_motion_rad':motion,
             'model_over_idle':mae/idle if idle>1e-9 else None,'motion_ratio':motion/idle if idle>1e-9 else None,
             'gripper_mae':float(np.abs(pred[:,7]-expert[:,7]).mean()),
             'prediction':pred.tolist(),'expert':expert.tolist(),'state':f['state'].tolist()}
        records.append(row)
        a.out.write_text(json.dumps({'records':records},indent=2))
        print(json.dumps({k:v for k,v in row.items() if k not in ('prediction','expert','state')}),flush=True)


if __name__=='__main__':main()
