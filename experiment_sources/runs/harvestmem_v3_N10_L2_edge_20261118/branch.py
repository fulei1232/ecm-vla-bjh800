import hashlib,json,sys
from pathlib import Path
import numpy as np
from simulation import make_env,replay,facts,guard_v2,GUARD
from eval_episode import _front_wrist_state
from common import sha,write_json
out=Path(__file__).resolve().parent;pr=json.loads((out/'protocol.json').read_text())
case=next(c for c in pr['cases'] if c['id']==sys.argv[1]);dest=out/case['id']
src=Path(case['source']);log=src/'steps.jsonl';assert sha(log)==case['sha']
target=json.loads((src/'result.json').read_text());trace=[json.loads(s) for s in log.open()]
cfg=json.loads((Path(pr['l2'])/'protocol.json').read_text());row=next(x for x in cfg['train'] if x['id']==case['event'])
offset=case['offset'];idx=np.array(case['joints'])-1
env,_=make_env('count');u=env.unwrapped
rest=np.asarray(pr['rest']);horizon=16-offset%16
def expert(q,t):
    d=rest-q;n=max(1,int(np.ceil(np.max(np.abs(d))/.01)))
    return np.r_[q+min(1.,t/n)*d,1.]
def run(mode,expected_fork):
    anchor,_,keyframe,original=replay(env,row)
    assert anchor==target['anchor'] and np.array_equal(keyframe[:7],rest)
    assert (u.v2_spec.finish_hold_steps,u.v2_spec.rest_joint_tolerance_rad,u.v2_spec.static_velocity_rad_s,u.v2_spec.open_finger_min_m)==(40,.05,.05,.03)
    capture=mode=='model' and case['cross'];fronts=[];states=[]
    try:
        if capture:u.get_obs=original
        for t in range(offset):
            x=trace[t];obs,_,done,trunc,_=env.step(np.asarray(x['executed'],np.float32));assert not bool(done) and not bool(trunc)
            f=facts(u);assert np.max(abs(np.array(f['q'])-x['q']))<1e-6 and np.max(abs(np.array(f['qvel'])-x['qvel']))<1e-6 and f['finish_streak']==x['finish_streak']
            if capture:
                im,_,state=_front_wrist_state(u,obs);fronts.append(im);states.append(state)
        u.get_obs=original
        im,wrist,state=_front_wrist_state(u,u.get_obs())
        fork=dict(facts=facts(u),image_state_sha=hashlib.sha256(im.tobytes()+wrist.tobytes()+state.tobytes()).hexdigest())
        if expected_fork is not None:assert fork==expected_fork
        if capture:np.savez_compressed(dest/'frames.npz',front=np.stack(fronts),wrist=wrist,state=np.stack(states))
        u.get_obs=lambda *a,**kw:{}
        q0=np.array(fork['facts']['q'][:7]);result=[]
        if mode=='cross':
            data=json.loads((out/'cross_predictions.json').read_text())[case['id']]
            assert data['view_sha']==fork['image_state_sha']
            commands=data['commands']['l1' if case['arm']=='l2' else 'l2']
        for i in range(120 if mode in ('expert','hold_all') else horizon):
            pre=facts(u);q=np.array(pre['q'][:7]);label=expert(q,1);full=expert(q0,i+1)
            if mode=='expert':cmd=full
            elif mode=='hold_all':cmd=np.r_[q0,1.]
            elif mode=='cross':cmd=np.array(commands[i])
            else:
                x=trace[offset+i];cmd=np.array(x['command'])
                if mode=='hold_joint':cmd[idx]=q0[idx]
                if mode=='expert_joint':cmd[idx]=full[idx]
            executed,g=guard_v2(cmd,np.asarray(pre['q']),GUARD);executed=executed.astype(np.float32)
            _,_,done,trunc,info=env.step(executed);f=facts(u);actual=np.array(f['q']);v=np.array(f['qvel'])
            eligible=np.max(abs(actual[:7]-rest))<=.05 and np.max(abs(v[:7]))<=.05 and min(actual[7:9])>=.03 and bool(u.lamp_green) and not bool(u._grasped())
            assert eligible==(f['finish_streak']>0)
            if mode=='model':
                assert np.array_equal(executed,np.array(x['executed'],np.float32)) and np.max(abs(actual-x['q']))<1e-6 and np.max(abs(v-x['qvel']))<1e-6 and f['finish_streak']==x['finish_streak']
            result.append(dict(t=offset+i+1,q_before=pre['q'],v_before=pre['qvel'],raw=cmd.tolist(),command=executed.tolist(),expert_same_state=label.tolist(),
                               q=f['q'],v=f['qvel'],hold=f['finish_streak'],green=bool(u.lamp_green),grasp=bool(u._grasped()),clip=bool(g['guard_clipped']),reason=info.get('v2_reason')))
            if bool(done) or bool(trunc):break
        if mode=='expert':assert result[-1]['hold']==40 and result[-1]['reason']=='finish_signal'
        return fork,result
    finally:u.get_obs=original
try:
    if len(sys.argv)>2:
        prior=json.loads((dest/'branches.json').read_text())
        _,res=run('cross',prior['fork']);write_json(dest/'cross.json',res)
    else:
        fork=None;branches={}
        for name in ('model','expert','hold_joint','expert_joint','hold_all'):
            fork,branches[name]=run(name,fork);steps=branches[name];print(name,len(steps),max(s['hold'] for s in steps),flush=True)
        write_json(dest/'branches.json',dict(case=case,fork=fork,branches=branches))
finally:env.close()
