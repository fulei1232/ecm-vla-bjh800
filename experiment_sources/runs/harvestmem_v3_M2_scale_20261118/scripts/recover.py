from simulation import *
from eval_episode import _front_wrist_state
import argparse
p=argparse.ArgumentParser();p.add_argument('--worker',type=int,required=True);args=p.parse_args()
spec=json.loads((RUN/'protocol.json').read_text());folder=RUN/'evals/train_deviation_collection'
probe=json.loads((folder/'protocol.json').read_text());env,_=make_env('count')
try:
    for pair in probe['pairs'][args.worker::4]:
        row=pair['row'];source=folder/'cases'/f"pair_{pair['pair_id']:03d}_k{row['N']}"
        trace=[json.loads(x) for x in (source/'steps.jsonl').read_text().splitlines()]
        for offset in (16,32):
            if len(trace)<offset or trace[offset-1]['terminated'] or trace[offset-1]['truncated']:continue
            point=trace[offset-1];err=abs(np.asarray(point['q'][:7])-np.asarray(spec['rest']))
            if not (err.max()>.04 or max(abs(np.asarray(point['qvel'][:7])))>.05):continue
            dest=RUN/'deviations'/f"case_{pair['pair_id']:03d}_{offset:03d}"
            if dest.with_suffix('.json').exists():continue
            anchor,_,rest,original=replay(env,row);u=env.unwrapped;u.get_obs=original
            front,wrist,state=_front_wrist_state(u,u.get_obs());images=[front];wrists=[wrist];states=[state]
            for x in trace[:offset]:
                obs,_,done,trunc,_=env.step(np.asarray(x['executed'],np.float32));f=facts(u)
                assert not bool(done) and not bool(trunc) and np.max(abs(np.asarray(f['q'])-x['q']))<1e-6
                assert np.max(abs(np.asarray(f['qvel'])-x['qvel']))<1e-6 and f['finish_streak']==x['finish_streak']
                front,wrist,state=_front_wrist_state(u,obs);images.append(front);wrists.append(wrist);states.append(state)
            start=facts(u);q=np.asarray(start['q'][:7]);delta=rest[:7]-q
            rate=.001 if start['finish_streak']>0 else .01;n=max(1,int(np.ceil(abs(delta).max()/rate)));steps=[]
            for i in range(u.v2_spec.budget-start['timestep']):
                steps.append(step(env,np.r_[q+min(1.,(i+1)/n)*delta,1.]))
                front,wrist,state=_front_wrist_state(u,u.get_obs());images.append(front);wrists.append(wrist);states.append(state)
                if steps[-1]['terminated'] or steps[-1]['truncated']:break
            valid=steps[-1]['reason']=='finish_signal' and steps[-1]['feedback']['finish_streak']==40
            assert all(x['feedback']['k']==anchor['k'] and x['feedback']['attached']==anchor['attached'] for x in steps)
            np.savez_compressed(dest.with_suffix('.npz'),front=np.stack(images),wrist=np.stack(wrists),state=np.stack(states))
            write_json(dest.with_suffix('.json'),dict(row=row,pair_id=pair['pair_id'],noise_seed=pair['noise_seed'],offset=offset,start=start,steps=steps,native_finish=valid,rate=rate,frames_sha256=sha(dest.with_suffix('.npz')),source=str(source)))
            print('RECOVERY',row['id'],row['N'],pair['noise_seed'],offset,valid,len(steps),flush=True)
finally:env.close()
