"""Change only packed visual history at exactly the same observation and policy RNG."""
import argparse,json,sys
from pathlib import Path
import numpy as np
ROOT=Path('/media/fulei/fuleivla/ecm_vla')
sys.path.insert(0,str(ROOT/'scripts/harvestmem_v3'))
from open_loop import _load_replay,reset_replay_history
from openpi_client import websocket_client_policy as wcp
from memory_intervention import MODES
p=argparse.ArgumentParser();p.add_argument('--port',type=int,required=True)
p.add_argument('--context',type=Path,required=True);p.add_argument('--control',type=Path,required=True)
p.add_argument('--out',type=Path,required=True);args=p.parse_args()
replay=_load_replay(ROOT/'results/harvestmem_v3_S1/replays/train_clean/count/ep0_attempt0')
client=wcp.MMEVLAWebsocketClientPolicy('127.0.0.1',args.port)
args.context.write_text(json.dumps({'memory':'uniform'}))
rest=np.array([-1.7306,-.5484,-.0061,2.0666,-.181,.0534,-1.3933])
def obs(t):
    f=replay['frames'][t]
    return {'observation/image':f['front'],'observation/wrist_image':f['wrist'],
            'observation/state':f['state'],'prompt':replay['instruction'].lower()}
args.control.write_text(json.dumps({'mode':'full','capture_donor':True}))
reset_replay_history(client,replay,324);client.infer(obs(324))
rows=[]
for seed in (7,37,87):
    args.context.with_suffix('.seed.json').write_text(json.dumps({'seed':seed}))
    for phase,t,count in [('start',30,0),('continue',164,1),('stop_correct',297,2),('stop_hold',324,2)]:
        reset_replay_history(client,replay,t)
        base=None;baseline_audit=None
        for mode in (*MODES,'full_repeat'):
            args.control.write_text(json.dumps({'mode':'full' if mode=='full_repeat' else mode}))
            response=client.infer(obs(t));pred=np.asarray(response['actions']);audit=response['memory_audit']
            if mode=='full':base=pred.copy();baseline_audit=audit
            assert audit['input_hashes']==baseline_audit['input_hashes']
            assert audit['before_hashes']==baseline_audit['before_hashes']
            assert audit['after_hashes']['static_pos_emb']==baseline_audit['after_hashes']['static_pos_emb']
            if mode=='full_repeat' or (mode=='swap_one' and t==164) or (mode=='swap_two' and t==297):
                assert np.array_equal(base,pred),(mode,t)
            expert=np.stack([replay['actions'][i] for i in range(t,t+4)])
            row={'seed':seed,'phase':phase,'step':t,'actual_robot_basket_count':count,'mode':mode,
                 'first4_joint_mae_vs_expert':float(abs(pred[:4,:7]-expert[:,:7]).mean()),
                 'first4_joint_mean_change_vs_full':float(abs(pred[:4,:7]-base[:4,:7]).mean()),
                 'first4_joint_max_change_vs_full':float(abs(pred[:4,:7]-base[:4,:7]).max()),
                 'first4_max_target_rest_error':float(abs(pred[:4,:7]-rest).max()),
                 'first16_joint_max_change_vs_full':float(abs(pred[:16,:7]-base[:16,:7]).max()),
                 'first16_max_target_rest_error':float(abs(pred[:16,:7]-rest).max()),
                 'first4_gripper_signs':(pred[:4,7]>0).tolist(),'actions':pred[:16].tolist(),
                 'audit':audit}
            rows.append(row)
        args.out.write_text(json.dumps(rows,indent=2))
        print(json.dumps({'seed':seed,'phase':phase,'rows':len(rows)}),flush=True)
args.control.unlink()
