import argparse,hashlib,json,os
from pathlib import Path
from simulation import replay,facts,make_env,guard_v2,GUARD
from common import write_json,sha
import numpy as np
from eval_episode import _front_wrist_state
out=Path(__file__).resolve().parent
protocol=json.loads((out/'protocol.json').read_text())
source=Path(protocol['source'])
spec=json.loads((source/'protocol.json').read_text())
p=argparse.ArgumentParser();p.add_argument('event',type=int);p.add_argument('offset',type=int);arg=p.parse_args()
row=next(r for r in spec['train'] if r['id']==arg.event)
pair=14 if row['id']==917 else 15
case=source/'evals/recovery_400_train_gate/cases'/f'pair_{pair:03d}_k10'
original=json.loads((case/'result.json').read_text())
trace=[json.loads(l) for l in (case/'steps.jsonl').read_text().splitlines()]
assert original['event_id']==row['id'] and original['noise_seed']==37 and original['max_finish_streak']==0
offset=arg.offset;episode_dir=out/f'{arg.event}_{offset}';episode_dir.mkdir(exist_ok=False)
env,_=make_env('count');u=env.unwrapped
def expert(a,b,step):
    delta=b-a;n=max(1,int(np.ceil(abs(delta).max()/.01)))
    return np.r_[a+min(1.,step/n)*delta,1.]
def record(raw,replay_expected=None):
    q=u.agent.robot.get_qpos()[0].cpu().numpy()
    guarded,guard=guard_v2(np.asarray(raw,np.float64),q,GUARD);action=np.asarray(guarded,np.float32)
    obs,_,terminated,truncated,info=env.step(action)
    now=facts(u);q=np.asarray(now['q']);v=np.asarray(now['qvel'])
    pose=bool((abs(q[:7]-rest)<=.05).all());slow=bool((abs(v[:7])<=.05).all());opened=bool((q[7:9]>=.03).all())
    eligible=pose and slow and opened and bool(u.lamp_green) and not bool(u._grasped())
    assert eligible==(now['finish_streak']>0)
    if replay_expected:
        assert np.array_equal(action,np.asarray(replay_expected['executed'],np.float32))
        assert max(abs(q-replay_expected['q']))<1e-6 and max(abs(v-replay_expected['qvel']))<1e-6 and now['finish_streak']==replay_expected['finish_streak']
    return dict(raw=np.asarray(raw).tolist(),executed=action.tolist(),q=now['q'],v=now['qvel'],k=now['k'],hold=now['finish_streak'],pose=pose,slow=slow,opened=opened,grasped=bool(u._grasped()),green=bool(u.lamp_green),clip=bool(guard['guard_clipped']),end=bool(terminated) or bool(truncated),reason=info.get('v2_reason'))
branches={};fork=None
try:
 for mode in protocol['modes']:
    anchor,_,rest,native_obs=replay(env,row);rest=np.asarray(rest[:7],float)
    assert anchor==original['anchor'] and (u.v2_spec.finish_hold_steps,u.v2_spec.rest_joint_tolerance_rad,u.v2_spec.static_velocity_rad_s,u.v2_spec.open_finger_min_m)==(40,.05,.05,.03)
    images=[];states=[]
    if mode=='model':u.get_obs=native_obs
    for i in range(offset):
        executed=np.asarray(trace[i]['executed'],np.float32);obs,_,ended,truncated,_=env.step(executed);assert not bool(ended) and not bool(truncated)
        now=facts(u);assert max(abs(np.asarray(now['q'])-trace[i]['q']))<1e-6 and max(abs(np.asarray(now['qvel'])-trace[i]['qvel']))<1e-6
        if mode=='model':
            front,wrist,state=_front_wrist_state(u,obs);images.append(front);states.append(state)
    u.get_obs=native_obs
    front,wrist,state=_front_wrist_state(u,u.get_obs())
    initial=dict(facts=facts(u),view_sha=hashlib.sha256(front.tobytes()+wrist.tobytes()+state.tobytes()).hexdigest())
    if fork is None:fork=initial
    else:assert initial==fork
    if mode=='model':np.savez_compressed(episode_dir/'frames.npz',front=np.stack(images),wrist=wrist,state=np.stack(states))
    u.get_obs=lambda *a,**k:{}
    start=np.asarray(fork['facts']['q'][:7]);rows=[]
    try:
        limit={'model':len(trace)-offset if offset==16 else 64,'expert':u.v2_spec.budget-u.control_steps}.get(mode,16)
        for i in range(limit):
            expected=trace[offset+i] if mode!='expert' else None
            full=expert(start,rest,i+1)
            if mode=='expert':command=full
            else:
                command=np.asarray(expected['command'],float).copy()
                if mode!='model':
                    for j in protocol['modes'][mode]:command[j-1]=full[j-1]
            qpre=np.asarray(facts(u)['q'][:7])
            step=record(command,expected if mode=='model' else None)
            step['local_expert_next']=expert(qpre,rest,1).tolist()
            rows.append(step)
            if step['end']:break
        if mode=='expert':assert rows[-1]['hold']==40 and rows[-1]['reason']=='finish_signal'
        if mode=='model':assert all(s['hold']==0 for s in rows)
    finally:u.get_obs=native_obs
    branches[mode]=rows
    print(row['id'],offset,mode,len(rows),sum(s['pose'] for s in rows),max(s['hold'] for s in rows),flush=True)
 write_json(episode_dir/'branches.json',dict(event=row['id'],offset=offset,seed=37,rest=rest.tolist(),fork=fork,source_sha=sha(case/'steps.jsonl'),branches=branches))
finally:env.close()
