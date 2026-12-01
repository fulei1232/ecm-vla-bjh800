import argparse,pickle
from simulation import *
from eval_episode import _front_wrist_state

p=argparse.ArgumentParser();p.add_argument('--worker',type=int,required=True);args=p.parse_args()
spec=json.loads((RUN/'protocol.json').read_text())
env,_=make_env('count')
try:
    for row in spec['train'][args.worker::4]:
        path=RUN/'teachers'/f"event_{row['id']:04d}.json";assert not path.exists()
        anchor,rest_tcp,rest_q,original=replay(env,row);u=env.unwrapped;u.get_obs=original
        native=u.v2_spec
        assert (native.finish_hold_steps,native.rest_joint_tolerance_rad,native.static_velocity_rad_s,native.open_finger_min_m,native.budget)==(40,.05,.05,.03,2800)
        raw=pickle.loads((DATA/'data'/f"{row['sample_index']}.pkl").read_bytes())
        front,wrist,state=_front_wrist_state(u,u.get_obs())
        assert np.array_equal(front,raw['image']) and np.array_equal(wrist,raw['wrist_image']) and np.max(abs(state-raw['state']))<1e-6
        images=[front];wrists=[wrist];states=[state];trace=[]
        current=np.asarray(anchor['q'][:7]);delta=rest_q[:7]-current;n=max(1,int(np.ceil(np.max(abs(delta))/.01)))
        for i in range(native.budget-anchor['timestep']):
            trace.append(step(env,np.r_[current+min((i+1)/n,1.)*delta,1.]))
            front,wrist,state=_front_wrist_state(u,u.get_obs());images.append(front);wrists.append(wrist);states.append(state)
            if trace[-1]['terminated'] or trace[-1]['truncated']:break
        assert trace[-1]['reason']=='finish_signal' and trace[-1]['feedback']['finish_streak']==40
        assert all(s['feedback']['k']==anchor['k'] and s['feedback']['attached']==anchor['attached'] for s in trace)
        old=json.loads((FROZEN/'teachers'/path.name).read_text())['pair'][1]
        assert old['input_k']==10 and old['anchor']==anchor
        assert [x['command'] for x in trace[:20]]==[x['command'] for x in old['steps']]
        np.savez_compressed(path.with_suffix('.npz'),front=np.stack(images),wrist=np.stack(wrists),state=np.stack(states))
        write_json(path,dict(row=row,anchor=anchor,steps=trace,native_finish=True,first20_exact=True,
            query_offsets=list(range(0,len(trace),16)),frames_sha256=sha(path.with_suffix('.npz'))))
        print('TEACHER',row['id'],len(trace),'native40',flush=True)
finally:env.close()
