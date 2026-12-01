import hashlib,json,sys
from pathlib import Path
import numpy as np
from simulation import make_env,replay,facts,guard_v2,GUARD,classify
from eval_episode import _front_wrist_state
from common import write_json,sha
out=Path(__file__).resolve().parent;pr=json.loads((out/'protocol.json').read_text())
case=next(c for c in pr['cases'] if c['id']==sys.argv[1]);dest=out/case['id']
source=Path(case['source']);assert sha(source/'steps.jsonl')==case['sha256']
trace=[json.loads(l) for l in (source/'steps.jsonl').open()];archived=json.loads((source/'result.json').read_text())
registry=json.loads((Path(pr['source'])/'protocol.json').read_text());row=next(r for r in registry['train'] if r['id']==907)
rest=np.array(pr['rest']);offset=case['offset'];horizon=16-offset%16;joint=case['joint']-1
env,_=make_env('count');u=env.unwrapped
exact={}
if offset==0:
    for arm in ('control','edge'):
        root=Path(pr['source'])/'evals'/f'{arm}_400_train_gate';summary=json.loads((root/'summary.json').read_text())
        pair=next(p for p in summary['pairs'] if (p['k10']['event_id'],p['k10']['noise_seed'])==(907,case['seed']))
        assert pair['k10']['anchor']==archived['anchor']
        rows=[json.loads(l) for l in (root/'cases'/f"pair_{pair['pair_id']:03d}_k10/steps.jsonl").open()]
        exact[arm]=[x['command'] for x in rows[:16]]
def expert(q,rate,t=1):
    d=rest-q;n=max(1,int(np.ceil(max(abs(d))/rate)))
    return np.r_[q+min(1.,t/n)*d,1.]
def run(mode,expected=None,pred=None):
    anchor,rest_tcp,rq,original=replay(env,row);assert anchor==archived['anchor']
    assert (u.v2_spec.finish_hold_steps,u.v2_spec.rest_joint_tolerance_rad,u.v2_spec.static_velocity_rad_s,u.v2_spec.open_finger_min_m)==(40,.05,.05,.03)
    capture=mode=='archived' and offset%16==0;images=[];states=[]
    try:
        if capture:u.get_obs=original
        for i in range(offset):
            x=trace[i];obs,_,done,trunc,_=env.step(np.asarray(x['executed'],np.float32));f=facts(u)
            assert not bool(done) and not bool(trunc)
            assert np.max(abs(np.array(f['q'])-x['q']))<1e-6 and np.max(abs(np.array(f['qvel'])-x['qvel']))<1e-6 and f['finish_streak']==x['finish_streak']
            if capture:
                im,_,state=_front_wrist_state(u,obs);images.append(im);states.append(state)
        u.get_obs=original;im,wrist,state=_front_wrist_state(u,u.get_obs())
        fork=dict(facts=facts(u),view_sha=hashlib.sha256(im.tobytes()+wrist.tobytes()+state.tobytes()).hexdigest())
        if expected is not None:assert fork==expected
        if capture:np.savez_compressed(dest/'frames.npz',front=np.asarray(images),state=np.asarray(states),wrist=wrist)
        u.get_obs=lambda *a,**kw:{}
        q0=np.array(fork['facts']['q'][:7]);rows=[];measure=None
        if mode=='hold':assert fork['facts']['finish_streak']>0
        for i in range(180 if mode in ('expert','gentle','hold') else horizon):
            pre=facts(u);q=np.array(pre['q'][:7])
            if mode=='archived':cmd=np.array(trace[offset+i]['command'])
            elif mode in ('exact_control','exact_edge'):cmd=np.array(exact[mode.removeprefix('exact_')][i])
            elif mode in ('exact_edge_joint_control','exact_control_joint_edge'):
                base='edge' if mode=='exact_edge_joint_control' else 'control';other='control' if base=='edge' else 'edge'
                cmd=np.array(exact[base][i]);cmd[joint]=exact[other][i][joint]
            elif mode.startswith('archived_joint_'):
                cmd=np.array(trace[offset+i]['command']);kind=mode.removeprefix('archived_joint_')
                cmd[joint]=q0[joint] if kind=='hold' else expert(q0,.001 if kind=='gentle' else .01,i+1)[joint]
            elif mode in ('expert','gentle'):cmd=expert(q0,.01 if mode=='expert' else .001,i+1)
            elif mode=='hold':cmd=np.r_[q0,1.]
            elif mode in ('control','edge'):cmd=np.array(pred[mode][i])
            elif mode=='control_joint_edge':
                cmd=np.array(pred['control'][i]);cmd[joint]=pred['edge'][i][joint]
            else:
                cmd=np.array(pred['edge'][i])
                if mode=='edge_joint_control':cmd[joint]=pred['control'][i][joint]
                elif mode=='edge_joint_gentle':cmd[joint]=expert(q0,.001,i+1)[joint]
                elif mode=='edge_joint_hold':cmd[joint]=q0[joint]
                elif mode=='edge_joint_expert':cmd[joint]=expert(q0,.01,i+1)[joint]
                else:raise ValueError(mode)
            actual,g=guard_v2(cmd,np.asarray(pre['q']),GUARD);actual=actual.astype(np.float32)
            _,_,done,trunc,info=env.step(actual);f=facts(u)
            eligible=max(abs(np.array(f['q'][:7])-rest))<=.05 and max(abs(np.array(f['qvel'][:7])))<=.05 and min(f['q'][7:9])>=.03 and bool(u.lamp_green) and not bool(u._grasped())
            assert eligible==(f['finish_streak']>0)
            if mode=='archived':
                x=trace[offset+i]
                assert np.array_equal(actual,np.asarray(x['executed'],np.float32)) and max(abs(np.array(f['q'])-x['q']))<1e-6 and max(abs(np.array(f['qvel'])-x['qvel']))<1e-6 and f['finish_streak']==x['finish_streak']
            rows.append(dict(t=offset+i+1,pre=pre,raw=cmd.tolist(),executed=actual.tolist(),expert_same_state=expert(q,.01).tolist(),gentle_same_state=expert(q,.001).tolist(),post=f,eligible=bool(eligible),guard={k:v.item() if isinstance(v,np.generic) else v for k,v in g.items()},reason=info.get('v2_reason')))
            if offset==0 and i+1==16:measure=classify(u,anchor,rest_tcp,rq)
            if bool(done) or bool(trunc):break
        if mode in ('expert','gentle','hold'):assert rows[-1]['post']['finish_streak']==40 and rows[-1]['reason']=='finish_signal'
        return fork,dict(steps=rows,first_window=measure)
    finally:u.get_obs=original
try:
    if len(sys.argv)==2:
        fork,res=run('archived');write_json(dest/'capture.json',dict(case=case,fork=fork,archived=res));print('CAPTURED',case['id'],flush=True)
    else:
        capture=json.loads((dest/'capture.json').read_text());fork=capture['fork']
        key=case['id'] if offset%16==0 else f"{case['arm']}_907_{case['seed']}_{offset//16*16}"
        prediction=json.loads((out/'predictions.json').read_text())[key]
        if offset%16==0:assert prediction['view_sha']==fork['view_sha']
        commands={a:prediction['commands'][a][offset%16:] for a in ('control','edge')}
        modes=['control','edge','expert','gentle','edge_joint_control','control_joint_edge','edge_joint_expert','edge_joint_gentle']
        modes+=['archived_joint_gentle','archived_joint_expert']
        if offset==0:modes+=['exact_control','exact_edge','exact_edge_joint_control','exact_control_joint_edge']
        if fork['facts']['finish_streak']>0:modes+=['hold','edge_joint_hold']
        if fork['facts']['finish_streak']>0:modes+=['archived_joint_hold']
        if offset%16:modes=['control','edge','expert','gentle','hold','archived_joint_gentle','archived_joint_expert','archived_joint_hold']
        branches={}
        for mode in modes:
            _,branches[mode]=run(mode,fork,commands)
            r=branches[mode];print(case['id'],mode,len(r['steps']),max(s['post']['finish_streak'] for s in r['steps']),r['first_window'],flush=True)
        write_json(dest/'branches.json',dict(case=case,fork=fork,branches=branches))
finally:env.close()
