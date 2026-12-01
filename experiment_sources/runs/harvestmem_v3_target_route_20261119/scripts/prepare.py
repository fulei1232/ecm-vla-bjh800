import argparse
import pickle
from model_io import *

parser = argparse.ArgumentParser()
parser.add_argument('--mode', choices=['number','marker'], required=True)
parser.add_argument('--limit', type=int)
args = parser.parse_args()
spec = json.loads((RUN/'protocol.json').read_text())
model, policy, output = build_policy()
samples, records = [], []
rows = spec['training'][:args.limit] if args.limit else spec['training']
for row in rows:
    stem = RUN/'teachers'/f"case_{row['id']:05d}"
    meta = json.loads(stem.with_suffix('.json').read_text())
    if not meta['usable']:
        continue
    path = stem.with_suffix('.npz')
    assert sha(path) == meta['frames_sha256']
    with np.load(path) as frames:
        front, wrist, states, actions, phases, centers = [frames[k] for k in ('front','wrist','state','commands','phase','centers')]
    assert len(front) == len(actions)+1
    if args.mode == 'marker':
        front = np.stack([mark(im, c[row['number']-1]) for im,c in zip(front,centers)])
    p = session(policy, row['noise_seed'])
    boundaries = np.flatnonzero(phases[1:] != phases[:-1])+1
    points = sorted(set(range(30,len(actions),16)) | {int(x) for x in boundaries if x>=30})
    for t in points:
        add_frames(p, front[p.step_idx+1:t+1], states[p.step_idx+1:t+1])
        assert p.step_idx == t and max(p.mem_buffer._history_feats) == t
        valid = min(20, len(actions)-t)
        target = actions[t:t+20]
        target = np.concatenate([target, np.repeat(target[-1:], 20-valid, 0)])
        obs = {'observation/image':front[t], 'observation/wrist_image':wrist[t],
            'observation/state':states[t], 'prompt':prompt(row['number'],args.mode), 'actions':target.copy()}
        sample = p._input_transform(p._prepare_history(obs))
        physical = output(dict(state=np.asarray(sample['state']).copy(), actions=np.asarray(sample['actions']).copy()))['actions']
        assert np.max(abs(physical-target)) < 1e-5
        # Histories are gathered only up to t even though the recording contains later frames.
        samples.append(sample)
        records.append(dict(case=row['id'], layout=row['layout'], number=row['number'], t=t,
            valid=valid, initial=t==30, phase=str(phases[t]), geometry_seed=row['geometry_seed']))
    print('PREPARE', args.mode, row['id'], len(samples), flush=True)
assert samples
suffix = '_smoke' if args.limit else ''
dest = RUN/'samples'/f'{args.mode}{suffix}.pkl'
with dest.with_suffix('.tmp').open('wb') as f:
    pickle.dump(dict(samples=samples, records=records), f, protocol=5)
dest.with_suffix('.tmp').replace(dest)
write_json(dest.with_suffix('.json'), dict(samples=len(samples), trajectories=len({r['case'] for r in records}),
    sha256=sha(dest), records=records, mode=args.mode, causal=True,
    source_checkpoint=str(CHECKPOINT), base_history=(CHECKPOINT.parent/'history_config.txt').read_text()))
print('BANK_READY', str(dest), dest.stat().st_size, flush=True)
