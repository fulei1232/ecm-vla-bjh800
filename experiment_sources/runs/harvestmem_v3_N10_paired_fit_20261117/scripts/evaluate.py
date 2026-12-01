"""Execute cached predictions only; no live model call or complete episode."""
import argparse
from simulation import *
p=argparse.ArgumentParser();p.add_argument('--variant',required=True);p.add_argument('--shard',type=int,default=0)
p.add_argument('--shards',type=int,default=4);args=p.parse_args()
meta=json.loads((RUN/'results'/f'{args.variant}_predictions.json').read_text())
data=np.load(RUN/'results'/f'{args.variant}_predictions.npz')
out=RUN/'results'/f'{args.variant}_execution_{args.shard}.jsonl'
assert not out.exists(),out
env,_=make_env('count')
try:
    with out.open('w') as f:
        for req in meta['requests'][args.shard::args.shards]:
            result=execute(env,req['row'],data['commands'][req['request_id']])
            result.update(request_id=req['request_id'],event_id=req['row']['id'],physical_k=req['row']['k'],
                input_k=req['input_k'],noise_seed=req['noise_seed'],expected=req['expected'])
            f.write(json.dumps(result)+'\n');f.flush()
            print('EXECUTE',args.variant,req['request_id'],result['signal'],flush=True)
finally:env.close()
