from common import *
from simulation import *
from eval_episode import _front_wrist_state
import argparse
spec=json.loads((RUN/'protocol.json').read_text());p=argparse.ArgumentParser();p.add_argument('index',type=int);args=p.parse_args()
case=spec['cases'][args.index];row=next(x for x in spec['train'] if x['id']==case['event']);kind=case['kind']
assert row['split']=='train' and case['event']==907 and case['offset']%16==0
folder=Path(case['source']);source=folder/'steps.jsonl';assert sha(source)==case['source_sha256']
archive=json.loads((folder/'result.json').read_text());trace=[json.loads(l) for l in source.open()]
env,_=make_env('count');u=env.unwrapped
try:
    anchor,_,rest,original=replay(env,row);assert anchor==archive['anchor'];u.get_obs=original
    assert (u.v2_spec.finish_hold_steps,u.v2_spec.rest_joint_tolerance_rad,u.v2_spec.static_velocity_rad_s,u.v2_spec.open_finger_min_m)==(40,.05,.05,.03)
    im,wr,state=_front_wrist_state(u,u.get_obs());images=[im];wrists=[wr];states=[state]
    for i in range(case['offset']):
        obs,_,done,trunc,_=env.step(np.array(trace[i]['executed'],np.float32));f=facts(u)
        assert not bool(done) and not bool(trunc) and np.max(abs(np.array(f['q'])-trace[i]['q']))<1e-6
        assert np.max(abs(np.array(f['qvel'])-trace[i]['qvel']))<1e-6 and f['finish_streak']==trace[i]['finish_streak']
        im,wr,state=_front_wrist_state(u,obs);images.append(im);wrists.append(wr);states.append(state)
    start=facts(u);q0=np.array(start['q'][:7]);delta=rest[:7]-q0
    steps=max(1,int(np.ceil(np.max(abs(delta))/(.01 if kind=='slow_j1' else .001))))
    j1steps=max(1,int(np.ceil(abs(delta[0])/.001)))
    commands=[];history=[]
    for i in range(240):
        target=q0+min(1.,(i+1)/steps)*delta
        if kind=='slow_j1':target[0]=q0[0]+min(1.,(i+1)/j1steps)*delta[0]
        a,g=guard_v2(np.r_[target,1.],np.array(facts(u)['q']),GUARD);assert not g['guard_clipped']
        obs,_,done,trunc,info=env.step(a.astype(np.float32));f=facts(u)
        if start['finish_streak']>0:assert f['finish_streak']==start['finish_streak']+i+1
        if kind=='slow_j1':assert abs(f['qvel'][0])<=.05
        assert f['k']==anchor['k'] and f['attached']==anchor['attached']
        commands.append(a);history.append(f)
        im,wr,state=_front_wrist_state(u,obs);images.append(im);wrists.append(wr);states.append(state)
        if bool(done) or bool(trunc):break
    assert f['finish_streak']==40 and info.get('v2_reason')=='finish_signal'
    path=RUN/'teachers'/f"{case['event']}_{case['seed']}_{case['offset']}_{kind}.npz"
    np.savez_compressed(path,front=np.stack(images),wrist=np.stack(wrists),state=np.stack(states),commands=np.array(commands,np.float32))
    write_json(path.with_suffix('.json'),dict(**case,start=start,trajectory=history,file_sha=sha(path),native_hold=40,steps=len(commands),max_j1_speed=max(abs(x['qvel'][0]) for x in history)))
    print(case['event'],case['seed'],case['offset'],kind,start['finish_streak'],len(commands),flush=True)
finally:env.close()
