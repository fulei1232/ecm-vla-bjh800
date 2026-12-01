"""Oracle substitutions identify errors; these are never model acceptance scores."""
import argparse
from simulation import *

p=argparse.ArgumentParser();p.add_argument('--shard',type=int,required=True);args=p.parse_args()
teacher=json.loads((PARENT/'teachers/event_0907.json').read_text())
row=teacher['row'];expert=np.asarray([s['command'] for s in teacher['pair'][1]['steps'][:16]])
cases=[json.loads(l) for p in (PARENT/'results').glob('lr400_train_execution_*.jsonl') for l in p.read_text().splitlines()]
seeds={c['noise_seed']:c for c in cases if c['event_id']==907 and c['input_k']==10}
original=np.asarray([s['command'] for s in seeds[37]['steps']]);seed7=np.asarray([s['command'] for s in seeds[7]['steps']])
variants={'repeat_original37':original.copy(),'expert_j5':original.copy(),
          'seed7_j2':original.copy(),'seed7_j4':original.copy(),'seed7_j2_j4':original.copy(),
          'seed7_j5':original.copy()}
variants['expert_j5'][:,4]=expert[:,4]
for name,joints in [('seed7_j2',[1]),('seed7_j4',[3]),('seed7_j2_j4',[1,3]),('seed7_j5',[4])]:
    variants[name][:,joints]=seed7[:,joints]
env,_=make_env('count')
try:
    for i,(name,commands) in enumerate(variants.items()):
        if i%3!=args.shard:continue
        result=execute(env,row,commands)
        assert result['anchor']==teacher['pair'][1]['anchor']
        if name=='repeat_original37':assert result['steps']==seeds[37]['steps']
        result.update(variant=name,diagnostic_only=True,not_acceptance=True,event_id=907)
        write_json(RUN/'diagnostics'/f'{name}.json',result)
        print(name,result['signal'],result['away_m'],result['near_rest'],flush=True)
finally:env.close()
