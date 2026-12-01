import hashlib,json
from pathlib import Path
import numpy as np
out=Path(__file__).resolve().parent
def read(path):return json.loads(path.read_text())
p=read(out/'protocol.json');rest=np.array(p['rest']);pred=read(out/'predictions.json');summary={};stepwise={}
def summarize(rows):
    broken=[s['t'] for s in rows if s['pre']['finish_streak']>0 and s['post']['finish_streak']==0]
    return dict(steps=len(rows),last_t=rows[-1]['t'],end_hold=rows[-1]['post']['finish_streak'],max_hold=max(s['post']['finish_streak'] for s in rows),
        first_break=broken[0] if broken else None,last_reason=rows[-1]['reason'],
        last_error=(np.array(rows[-1]['post']['q'][:7])-rest).tolist())
for c in p['cases']:
    capture=read(out/c['id']/'capture.json');data=read(out/c['id']/'branches.json');assert capture['fork']==data['fork']
    start=capture['fork']['facts'];arms={'archived':capture['archived'],**data['branches']}
    summary[c['id']]=dict(start_hold=start['finish_streak'],start_error=(np.array(start['q'][:7])-rest).tolist(),
        branches={a:dict(**summarize(r['steps']),first_window=r['first_window']) for a,r in arms.items()})
    query=c['id'] if c['offset']%16==0 else f"{c['arm']}_907_{c['seed']}_{c['offset']//16*16}"
    table=[]
    for i,s in enumerate(capture['archived']['steps']):
        j=i+c['offset']%16
        table.append(dict(t=s['t'],shared_q_error=(np.array(s['pre']['q'][:7])-rest).tolist(),shared_velocity=s['pre']['qvel'][:7],
            archived_target_error=(np.array(s['raw'][:7])-rest).tolist(),expert_step_target_error=(np.array(s['expert_same_state'][:7])-rest).tolist(),
            gentle_step_target_error=(np.array(s['gentle_same_state'][:7])-rest).tolist(),
            control_recomputed_target_error=(np.array(pred[query]['commands']['control'][j][:7])-rest).tolist(),
            edge_recomputed_target_error=(np.array(pred[query]['commands']['edge'][j][:7])-rest).tolist(),
            archived_post_error=(np.array(s['post']['q'][:7])-rest).tolist(),archived_velocity=s['post']['qvel'][:7],hold=s['post']['finish_streak'],guard=s['guard']))
    stepwise[c['id']]=table
source=Path(p['source']);integrity={a:read(out/f'integrity_{a}.json') for a in ('control','edge')}
for c in p['cases']:
    if c['offset']%16:continue
    archived=read(out/c['id']/'capture.json')['archived']['steps'];commands=pred[c['id']]['commands'][c['arm']]
    difference=np.abs(np.array(commands[:len(archived)])-np.array([s['raw'] for s in archived]))
    pred[c['id']]['reproduction_max_arm_rad']=float(difference[:,:7].max())
    pred[c['id']]['reproduction_max_gripper_unitless']=float(difference[:,7].max())
    original=summary[c['id']]['branches']['archived'];recomputed=summary[c['id']]['branches'][c['arm']]
    pred[c['id']]['same_end_hold']=original['end_hold']==recomputed['end_hold']
    pred[c['id']]['same_first_signal']=(original['first_window'] or {}).get('signal')==(recomputed['first_window'] or {}).get('signal')
for a,w in p['weights'].items():assert hashlib.sha256(Path(w['path']).read_bytes()).hexdigest()==w['sha256']
acceptance={}
for a in ('control','edge'):
    s=read(source/'evals'/f'{a}_400_train_gate/summary.json');assert s['adapter_sha256']==p['weights'][a]['sha256']
    acceptance[a]=s['per_seed']
result=dict(protocol=p,summary=summary,stepwise=stepwise,coverage=read(out/'coverage.json'),integrity=integrity,
    recomputation={key:{k:v for k,v in value.items() if k!='commands'} for key,value in pred.items()},unchanged_checkpoint_acceptance=acceptance,
    no_training=True,no_holdout=True,warning='Model command chunks were generated at aligned query time and then held for16 execution steps. Expert step labels are computed from each archived pre-state. Recomputed model actions differ numerically from archived actions; neither hybrid nor expert forks count toward strict model acceptance.')
(out/'result.json').write_text(json.dumps(result,indent=2))
for c,data in summary.items():
    print(c,'start',data['start_hold'])
    for arm,r in data['branches'].items():print(arm,r['end_hold'],r['max_hold'],r['first_break'],r['steps'],r['first_window'])
