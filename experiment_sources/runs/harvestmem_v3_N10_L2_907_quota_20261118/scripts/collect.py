from common import *
from simulation import *
from eval_episode import _front_wrist_state
import argparse
spec=json.loads((RUN/'protocol.json').read_text())
p=argparse.ArgumentParser();p.add_argument('index',type=int);args=p.parse_args()
case=spec['cases'][args.index];row=next(x for x in spec['train'] if x['id']==case['event'])
assert case['event']==907 and case['offset']%16==0
summary=json.loads((SOURCE/'evals/edge_400_train_gate/summary.json').read_text())
pair=next(p['pair_id'] for p in summary['pairs'] if (p['k10']['event_id'],p['k10']['noise_seed'])==(case['event'],case['seed']))
folder=SOURCE/'evals/edge_400_train_gate/cases'/f'pair_{pair:03d}_k10'
archive=json.loads((folder/'result.json').read_text());source=folder/'steps.jsonl';trace=[json.loads(l) for l in source.open()]
env,_=make_env('count');u=env.unwrapped
try:
 for kind in case['modes']:
    anchor,_,rest,original=replay(env,row);assert anchor==archive['anchor'];u.get_obs=original
    assert (u.v2_spec.finish_hold_steps,u.v2_spec.rest_joint_tolerance_rad,u.v2_spec.static_velocity_rad_s,u.v2_spec.open_finger_min_m)==(40,.05,.05,.03)
    im,wr,state=_front_wrist_state(u,u.get_obs());images=[im];wrists=[wr];states=[state]
    for i in range(case['offset']):
        obs,_,done,trunc,_=env.step(np.array(trace[i]['executed'],np.float32));f=facts(u)
        assert not bool(done) and not bool(trunc) and np.max(abs(np.array(f['q'])-trace[i]['q']))<1e-6
        assert np.max(abs(np.array(f['qvel'])-trace[i]['qvel']))<1e-6 and f['finish_streak']==trace[i]['finish_streak']
        im,wr,state=_front_wrist_state(u,obs);images.append(im);wrists.append(wr);states.append(state)
    start=facts(u);q0=np.array(start['q'][:7]);target=rest[:7] if kind=='gentle' else q0
    if kind=='hold':assert start['finish_streak']>0
    steps=max(1,int(np.ceil(np.max(abs(target-q0))/.001)))
    commands=[];history=[];lowest=start['finish_streak']
    for i in range(200):
        cmd=np.r_[q0+min(1.,(i+1)/steps)*(target-q0),1.]
        a,g=guard_v2(cmd,np.array(facts(u)['q']),GUARD);assert not g['guard_clipped']
        obs,_,done,trunc,info=env.step(a.astype(np.float32));f=facts(u)
        if start['finish_streak']>0:assert f['finish_streak']==start['finish_streak']+i+1
        assert f['k']==anchor['k'] and f['attached']==anchor['attached']
        commands.append(a);history.append(f)
        im,wr,state=_front_wrist_state(u,obs);images.append(im);wrists.append(wr);states.append(state)
        if bool(done) or bool(trunc):break
    assert f['finish_streak']==40 and info.get('v2_reason')=='finish_signal'
    path=RUN/'teachers'/f"{case['event']}_{case['seed']}_{case['offset']}_{kind}.npz"
    np.savez_compressed(path,front=np.stack(images),wrist=np.stack(wrists),state=np.stack(states),commands=np.array(commands,np.float32))
    write_json(path.with_suffix('.json'),dict(**case,kind=kind,start=start,trajectory=history,source_sha=sha(source),file_sha=sha(path),native_hold=40,steps=len(commands)))
    print(case['event'],case['seed'],case['offset'],kind,start['finish_streak'],len(commands),flush=True)
finally:env.close()
