import argparse
from simulation import *

parser = argparse.ArgumentParser()
parser.add_argument('--worker', type=int, default=0)
parser.add_argument('--workers', type=int, default=4)
parser.add_argument('--mode', choices=['number','marker'], required=True)
parser.add_argument('--stage', choices=['probe','closed','smoke'], required=True)
parser.add_argument('--dest', required=True)
args = parser.parse_args()
spec = json.loads((RUN/'protocol.json').read_text())
rows = spec['probe'] if args.stage=='probe' else spec['evaluation'] if args.stage=='closed' else spec['training'][:1]
dest = RUN/'evals'/args.dest/args.stage
dest.mkdir(parents=True,exist_ok=True)
trial = Trial()


def front_frame(t):
    im = trial.images[t]
    return mark(im,trial.centers[t][row['number']-1]) if args.mode=='marker' else im


try:
    for row in rows[args.worker::args.workers]:
        path = dest/f"case_{row['id']:05d}.json"
        if path.exists():
            continue
        trial.reset(row)
        if args.stage=='probe':
            teacher = json.loads((RUN/'probes'/f"case_{row['id']:05d}.json").read_text())
            assert trial.initial_hash==teacher['initial_sha256'], 'Teacher and model initial inputs differ'
            assert trial.initial==teacher['initial'], 'Teacher and model initial physical state differs'
        rpc(args.mode,op='reset',worker=args.worker,noise_seed=row['noise_seed'],
            images=[front_frame(t) for t in range(31)],states=trial.states[:31])
        sent = 30
        budget = 16 if args.stage in ('probe','smoke') else spec['evaluation_budget']
        while len(trial.trace)-30<budget:
            t = len(trial.trace)
            obs = {'observation/image':front_frame(t),'observation/wrist_image':trial.wrists[t],
                'observation/state':trial.states[t],'prompt':prompt(row['number'],args.mode)}
            reply = rpc(args.mode,op='infer',worker=args.worker,t=t,obs=obs,
                images=[front_frame(i) for i in range(sent+1,t+1)],states=trial.states[sent+1:t+1])
            assert reply['history_last_t']==t
            sent = t
            for action in reply['actions'][:16]:
                step = trial.step(action)
                if trial.delivered or step['terminated'] or step['truncated'] or len(trial.trace)-30>=budget:
                    break
            if trial.delivered or step['terminated'] or step['truncated']:
                break
        result = trial.result()
        if result['specified_in_basket']:
            reason = 'success'
        elif any(v and i!=trial.target for i,v in enumerate(result['final']['detached'])):
            reason = 'wrong_fruit'
        elif not result['correct_picked']:
            reason = 'no_pick'
        elif result['final']['reason']=='robot_drop':
            reason = 'drop'
        else:
            reason = 'picked_but_not_basket'
        result.update(row=row,mode=args.mode,stage=args.stage,planner_calls=0,failure_reason=reason)
        write_json(path,result)
        # Keep one image pair per fruit to inspect the numbered/marked input contract.
        if row['repetition']==0:
            from PIL import Image
            Image.fromarray(front_frame(30)).save(dest/f"layout{row['layout']}_target{row['number']}.png")
        print('EVAL',args.stage,row['id'],result['correct_picked'],result['specified_in_basket'],reason,result['steps'],flush=True)
finally:
    trial.close()
