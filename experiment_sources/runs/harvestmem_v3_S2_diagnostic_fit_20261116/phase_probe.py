"""Real policy probe at expert start/approach/return/hold states, full raw history."""
import argparse
import json
from pathlib import Path
import sys
import numpy as np

ROOT = Path('/media/fulei/fuleivla/ecm_vla')
sys.path.insert(0, str(ROOT / 'scripts/harvestmem_v3'))
from open_loop import _load_replay, append_replay_history
from openpi_client import websocket_client_policy as wcp


def points(replay, gt):
    valid = sorted(replay['actions'])
    picked = {'start': 30}
    # pick_index is always 0 in these replays, including later picks.
    # Use the recorded basket count to select the first approach only.
    approach = [r for r in gt if r['timestep'] in replay['actions'] and r.get('phase') == 'approach' and r.get('n_picked_so_far') == 0]
    if approach:
        picked['approach'] = min(approach, key=lambda r: r.get('fruit_distance', 10))['timestep']
    returns = [t for t in valid if replay['grounded'][t] == 'return to rest and hold still']
    if returns and replay['task'] == 'count':
        picked['return'] = returns[0]
        picked['hold'] = max(returns[0], valid[-1] - 15)
    return sorted(picked.items(), key=lambda item: item[1])


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--port', type=int, required=True)
    p.add_argument('--task', required=True)
    p.add_argument('--context', type=Path, required=True)
    p.add_argument('--out', type=Path, required=True)
    a = p.parse_args()
    client = wcp.MMEVLAWebsocketClientPolicy('127.0.0.1', a.port)
    a.context.write_text(json.dumps({'memory': 'uniform'}))
    records = []
    for split, ep in [('train', 0), ('train', 1), ('dev', 200)]:
        folder = 'train_clean' if split == 'train' else 'dev_expert'
        path = ROOT / 'results/harvestmem_v3_S1/replays' / folder / a.task / f'ep{ep}_attempt0'
        r = _load_replay(path)
        gt = [json.loads(x) for x in (path / 'demo_gt.jsonl').read_text().splitlines()]
        assert client.reset()['reset_finished']
        next_frame = 0
        for phase, t in points(r, gt):
            if next_frame <= t:
                append_replay_history(client, r, next_frame, t)
                next_frame = t + 1
            f = r['frames'][t]
            pred = np.asarray(client.infer({'observation/image': f['front'], 'observation/wrist_image': f['wrist'],
                'observation/state': f['state'], 'prompt': r['instruction'].lower()})['actions'])[:16]
            expert = np.stack([r['actions'][i] for i in range(t, t + 16) if i in r['actions']])
            pred = pred[:len(expert)]
            delta, target = pred[:, :7] - f['state'][:7], expert[:, :7] - f['state'][:7]
            idle = float(np.abs(target).mean())
            model_mae = float(np.abs(pred[:, :7] - expert[:, :7]).mean())
            row = {'task': a.task, 'split': split, 'episode': ep, 'phase': phase, 'timestep': t,
                'history_frames': t + 1, 'expert_phase': gt[t].get('phase'),
                'expert_distance_m': gt[t].get('fruit_distance'),
                'expert_motion_rad': idle, 'predicted_motion_rad': float(np.abs(delta).mean()),
                'model_mae_rad': model_mae, 'model_over_idle': model_mae / idle if idle > 1e-9 else None,
                'motion_ratio': float(np.abs(delta).mean()) / idle if idle > 1e-9 else None,
                'direction_cosine': float(np.sum(delta * target) / (np.linalg.norm(delta) * np.linalg.norm(target)))
                    if np.linalg.norm(delta) * np.linalg.norm(target) > 1e-9 else None,
                'gripper_mae': float(np.abs(pred[:, 7] - expert[:, 7]).mean()),
                'prediction': pred.tolist(), 'expert': expert.tolist(), 'state': f['state'].tolist()}
            records.append(row)
            a.out.write_text(json.dumps({'records': records}, indent=2))
            print(json.dumps({k:v for k,v in row.items() if k not in ('prediction','expert','state')}), flush=True)


if __name__ == '__main__':
    main()
