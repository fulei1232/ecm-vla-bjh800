import argparse
from simulation import *
from eval_episode import _front_wrist_state
spec=json.loads((RUN/'protocol.json').read_text())
parser=argparse.ArgumentParser();parser.add_argument('case',type=int);case=spec['cases'][parser.parse_args().case]
row=next(r for r in spec['train'] if r['id']==case['event'])
source=LAST/'evals/full_coverage_1600_train_gate/cases'/f"pair_{case['pair']:03d}_k10"
old=json.loads((source/'result.json').read_text())
trace=[json.loads(l) for l in (source/'steps.jsonl').read_text().splitlines()]
env,_=make_env('count')
try:
    for offset in spec['source_offsets']:
        anchor,_,rest,original=replay(env,row);u=env.unwrapped;u.get_obs=original
        assert anchor==old['anchor'] and old['noise_seed']==case['seed'] and not old['strict_success']
        front,wrist,state=_front_wrist_state(u,u.get_obs());images=[front];states=[state]
        for item in trace[:offset]:
            obs,_,ended,trunc,_=env.step(np.asarray(item['executed'],np.float32))
            front,wrist,state=_front_wrist_state(u,obs);images.append(front);states.append(state)
            now=facts(u)
            assert not bool(ended) and not bool(trunc) and np.max(abs(np.asarray(now['q'])-item['q']))<1e-6
            assert np.max(abs(np.asarray(now['qvel'])-item['qvel']))<1e-6 and now['finish_streak']==item['finish_streak']
        current=np.asarray(now['q'][:7]);delta=rest[:7]-current;n=max(1,int(np.ceil(np.max(abs(delta))/.01)))
        commands=[]
        for i in range(u.v2_spec.budget-now['timestep']):
            step_result=step(env,np.r_[current+min((i+1)/n,1.)*delta,1.])
            commands.append(step_result['command'])
            assert step_result['feedback']['k']==anchor['k'] and step_result['feedback']['attached']==anchor['attached']
            if step_result['terminated'] or step_result['truncated']:break
        assert step_result['reason']=='finish_signal' and step_result['feedback']['finish_streak']==40
        path=RUN/'teachers'/f"case_{case['pair']:02d}_{offset:02d}.npz"
        np.savez_compressed(path,front=np.stack(images),state=np.stack(states),wrist=wrist,commands=np.asarray(commands[:20],np.float32))
        write_json(path.with_suffix('.json'),dict(**case,offset=offset,source_sha=sha(source/'steps.jsonl'),file_sha=sha(path),expert_steps=len(commands),native_hold=40))
        print(case,offset,len(commands),flush=True)
finally:env.close()
