"""Follow-up declared after visual-history ablations, before testing temporal coordinates."""
import argparse,json,sys
from pathlib import Path
import numpy as np
ROOT=Path('/media/fulei/fuleivla/ecm_vla')
sys.path.insert(0,str(ROOT/'scripts/harvestmem_v3'))
from open_loop import _load_replay,reset_replay_history
from openpi_client import websocket_client_policy as wcp
p=argparse.ArgumentParser();p.add_argument('--port',type=int,required=True)
p.add_argument('--context',type=Path,required=True);p.add_argument('--control',type=Path,required=True)
p.add_argument('--out',type=Path,required=True);a=p.parse_args()
replay=_load_replay(ROOT/'results/harvestmem_v3_S1/replays/train_clean/count/ep0_attempt0')
client=wcp.MMEVLAWebsocketClientPolicy('127.0.0.1',a.port)
a.context.write_text(json.dumps({'memory':'uniform'}));rows=[]
rest=np.asarray([-1.7306,-.5484,-.0061,2.0666,-.181,.0534,-1.3933])
for seed in (7,37,87):
    a.context.with_suffix('.seed.json').write_text(json.dumps({'seed':seed}))
    for t in (164,297):
        reset_replay_history(client,replay,t);f=replay['frames'][t]
        obs={'observation/image':f['front'],'observation/wrist_image':f['wrist'],
             'observation/state':f['state'],'prompt':replay['instruction'].lower()}
        base_audit=None
        for visual in ('full','tile_current'):
            base=None;visual_hash=None
            for clock in (None,164,297,None):
                a.control.write_text(json.dumps({'visual':visual,'clock':clock}))
                response=client.infer(obs);pred=np.asarray(response['actions']);audit=response['memory_audit']
                if base is None:base=pred.copy();visual_hash=audit['after_hashes']['static_image_emb']
                elif clock is None:assert np.array_equal(base,pred)
                if base_audit is None:base_audit=audit
                assert audit['input_hashes']==base_audit['input_hashes']
                assert audit['before_hashes']==base_audit['before_hashes']
                assert audit['after_hashes']['static_image_emb']==visual_hash
                if clock==t:assert np.array_equal(base,pred)
                row={'seed':seed,'step':t,'visual':visual,'clock':clock,'actions':pred[:16].tolist(),'audit':audit,
                     'first4_target_rest_error':float(abs(pred[:4,:7]-rest).max()),
                     'first4_max_change_vs_original_clock':float(abs(pred[:4,:7]-base[:4,:7]).max())}
                rows.append(row)
        a.out.write_text(json.dumps(rows,indent=2));print(json.dumps({'seed':seed,'step':t,'calls':len(rows)}),flush=True)
a.control.unlink()
