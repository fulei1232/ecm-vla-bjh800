import hashlib,json
from pathlib import Path
import numpy as np
out=Path(__file__).resolve().parent
def read(path):return json.loads(path.read_text())
p=read(out/'protocol.json');rest=np.array(p['rest']);pred=read(out/'predictions.json');summary={};stepwise={}
def summarize(rows):
    broken=[s['t'] for s in rows if s['pre']['finish_streak']>0 and s['post']['finish_streak']==0]
    last=rows[-1]['post'];err=np.array(last['q'][:7])-rest
    return dict(steps=len(rows),last_t=rows[-1]['t'],end_hold=last['finish_streak'],max_hold=max(s['post']['finish_streak'] for s in rows),
        first_break=broken[0] if broken else None,last_reason=rows[-1]['reason'],last_error=err.tolist(),
        last_badq=(np.flatnonzero(abs(err)>.05)+1).tolist(),last_badv=(np.flatnonzero(abs(np.array(last['qvel'][:7]))>.05)+1).tolist(),
        first_eligible=next((s['t'] for s in rows if s['eligible']),None))
for c in p['cases']:
    capture=read(out/c['id']/'capture.json');data=read(out/c['id']/'branches.json');assert capture['fork']==data['fork']
    if (out/c['id']/'extra.json').exists():
        extra=read(out/c['id']/'extra.json');assert extra['fork']==capture['fork'];data['branches'].update(extra['branches'])
    start=capture['fork']['facts'];arms={'archived':capture['archived'],**data['branches']}
    summary[c['id']]=dict(start_hold=start['finish_streak'],start_error=(np.array(start['q'][:7])-rest).tolist(),start_velocity=start['qvel'][:7],
        branches={a:dict(**summarize(r['steps']),first_window=r['first_window']) for a,r in arms.items()})
    for a in ('expert','gentle','hold'):
        if a in summary[c['id']]['branches']:
            x=summary[c['id']]['branches'][a];assert x['end_hold']==40 and x['last_reason']=='finish_signal',(c,a,x)
    key=c['id'] if c['offset']%16==0 else ('control_1239_7_0' if c['offset']==10 else f"{c['arm']}_1239_{c['seed']}_{c['offset']//16*16}")
    table=[]
    for i,s in enumerate(capture['archived']['steps']):
        j=i+c['offset']%16
        table.append(dict(t=s['t'],shared_q_error=(np.array(s['pre']['q'][:7])-rest).tolist(),shared_velocity=s['pre']['qvel'][:7],
            archived_target_error=(np.array(s['raw'][:7])-rest).tolist(),expert_step_target_error=(np.array(s['expert_same_state'][:7])-rest).tolist(),
            gentle_step_target_error=(np.array(s['gentle_same_state'][:7])-rest).tolist(),
            control_target_error=(np.array(pred[key]['commands']['control'][j][:7])-rest).tolist(),rebalanced_target_error=(np.array(pred[key]['commands']['rebalanced'][j][:7])-rest).tolist(),
            archived_post_error=(np.array(s['post']['q'][:7])-rest).tolist(),archived_velocity=s['post']['qvel'][:7],hold=s['post']['finish_streak'],guard=s['guard']))
    stepwise[c['id']]=table
source=Path(p['source']);integrity={a:read(out/f'integrity_{a}.json') for a in ('control','rebalanced')}
for c in p['cases']:
    if c['offset']%16:continue
    archived=read(out/c['id']/'capture.json')['archived']['steps'];commands=pred[c['id']]['commands'][c['arm']]
    diff=np.abs(np.array(commands[:len(archived)])-np.array([s['raw'] for s in archived]))
    pred[c['id']]['reproduction_max_arm_rad']=float(diff[:,:7].max())
    pred[c['id']]['reproduction_max_gripper_unitless']=float(diff[:,7].max())
    original=summary[c['id']]['branches']['archived'];recomputed=summary[c['id']]['branches'][c['arm']]
    pred[c['id']]['same_end_hold']=original['end_hold']==recomputed['end_hold']
for a,w in p['weights'].items():assert hashlib.sha256(Path(w['path']).read_bytes()).hexdigest()==w['sha256']
acceptance={}
for a in ('control','rebalanced'):
    acceptance[a]={}
    for split in ('train','holdout'):
        s=read(source/'evals'/f'{a}_400_{split}_gate/summary.json');assert s['adapter_sha256']==p['weights'][a]['sha256']
        check=read(source/'evals'/f'{a}_400_{split}_gate/server_integrity.json');assert check['no_optimizer'] and check['adapter_memory_unchanged']
        acceptance[a][split]=dict(per_seed=s['per_seed'],protected=[dict(event=x['k10']['event_id'],seed=x['k10']['noise_seed'],strict_pair=x['strict_success'],k9_end=x['k9']['end'],k10_hold=x['k10']['max_finish_streak']) for x in s['pairs'] if x['k10']['event_id'] in (907,917,918)])
result=dict(protocol=p,summary=summary,stepwise=stepwise,coverage=read(out/'coverage.json'),traces=read(out/'traces.json'),integrity=integrity,
    recomputation={key:{k:v for k,v in value.items() if k!='commands'} for key,value in pred.items()},unchanged_checkpoint_acceptance=acceptance,
    no_training=True,warning='Same query/history/noise per fork; model chunks generated once and executed for at most16 steps. Expert labels also tabulated at each archived pre-state. Numerical replay differences are reported. Hybrid/expert branches are diagnostic only and do not replace strict model acceptance. Acceptance numbers are the previous fixed-checkpoint evaluations, not newly rerun full suites.')
(out/'result.json').write_text(json.dumps(result,indent=2))
for c,data in summary.items():
    print(c,'start_hold',data['start_hold'],'J4',round(data['start_error'][3],7))
    for arm,r in data['branches'].items():print(arm,'hold',r['end_hold'],'max',r['max_hold'],'break',r['first_break'],'steps',r['steps'],'badq',r['last_badq'],'badv',r['last_badv'])
