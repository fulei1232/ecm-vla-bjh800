"""Expert return/hold labels at actual model states on training layouts only."""
from simulation import *
from eval_episode import _front_wrist_state
import argparse


def select_points(result,trace,n):
    target=result['target_t']
    if target is None:return []
    queries=[q['t'] for q in result['queries'] if q['decision_active'] and q['count_k']==n and q['t']>=target and q['t']<len(trace)]
    if not queries:return []
    chosen={queries[0]:'first_target'}
    for delta in (32,128):
        later=[t for t in queries if t>=target+delta]
        if later:chosen.setdefault(later[0],f'offset_{delta}')
    rest=np.asarray(spec['rest'])[:7]
    edge=[t for t in queries if t not in chosen and .035<=max(abs(np.asarray(trace[t-1]['q'][:7])-rest))<=.08]
    fallback=[t for t in queries if t not in chosen and t>=target+64]
    if edge or fallback:chosen[(edge or fallback)[0]]='edge' if edge else 'offset_64'
    return sorted(chosen.items())


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--worker',type=int,required=True);args=p.parse_args()
    spec=json.loads((RUN/'protocol.json').read_text());folder=RUN/'evals/collection';collection=json.loads((folder/'protocol.json').read_text())
    env,_=make_env('count')
    try:
        for pair in collection['pairs'][args.worker::4]:
            row=pair['row'];assert row['split']=='train'
            source=folder/'cases'/f"pair_{pair['pair_id']:03d}_k0"
            result=json.loads((source/'result.json').read_text());trace=[json.loads(x) for x in (source/'steps.jsonl').read_text().splitlines()]
            selected=select_points(result,trace,row['N'])
            write_json(RUN/'teachers'/f"selection_{pair['pair_id']:03d}.json",dict(pair=pair,points=selected,collection_end=result['end']))
            for t,phase in selected:
                dest=RUN/'teachers'/f"case_{pair['pair_id']:03d}_{t:04d}"
                assert not dest.with_suffix('.json').exists()
                env.reset(seed=row['seed']);u=env.unwrapped;original=u.get_obs;u.get_obs=lambda *a,**kw:{}
                try:
                    for x in trace[:t]:
                        _,_,done,trunc,_=env.step(np.asarray(x['executed'],np.float32));assert not bool(done) and not bool(trunc)
                    start=facts(u);expected=trace[t-1]
                    assert start['k']==row['N'] and start['timestep']==t
                    assert np.max(abs(np.asarray(start['q'])-expected['q']))<1e-6
                    assert np.max(abs(np.asarray(start['qvel'])-expected['qvel']))<1e-6
                    assert start['finish_streak']==expected['finish_streak']
                finally:u.get_obs=original
                front,wrist,state=_front_wrist_state(u,u.get_obs());images=[front];wrists=[wrist];states=[state]
                q=np.asarray(start['q'][:7]);delta=np.asarray(spec['rest'][:7])-q
                rate=.001 if start['finish_streak']>0 else .01
                ramp=max(1,int(np.ceil(abs(delta).max()/rate)));steps=[]
                for i in range(min(300,u.v2_spec.budget-t)):
                    steps.append(step(env,np.r_[q+min(1.,(i+1)/ramp)*delta,1.]))
                    front,wrist,state=_front_wrist_state(u,u.get_obs());images.append(front);wrists.append(wrist);states.append(state)
                    if steps[-1]['terminated'] or steps[-1]['truncated']:break
                valid=bool(steps) and steps[-1]['reason']=='finish_signal' and steps[-1]['feedback']['finish_streak']==40
                assert all(x['feedback']['k']==start['k'] and x['feedback']['attached']==start['attached'] for x in steps)
                np.savez_compressed(dest.with_suffix('.npz'),front=np.stack(images),wrist=np.stack(wrists),state=np.stack(states))
                teacher=steps[0]['command'][:7];actual=trace[t]['executed'][:7]
                write_json(dest.with_suffix('.json'),dict(row=row,pair_id=pair['pair_id'],noise_seed=pair['noise_seed'],start_t=t,phase=phase,start=start,steps=steps,
                    native_finish=valid,rate=rate,frames_sha256=sha(dest.with_suffix('.npz')),source=str(source),prompt=result['prompt'],
                    first_same_state_commands=dict(model=actual,expert=teacher,error=[a-b for a,b in zip(actual,teacher)])))
                print('NATIVE_TEACHER',pair['pair_id'],row['N'],t,phase,valid,len(steps),flush=True)
    finally:env.close()
