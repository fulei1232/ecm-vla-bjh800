"""Expert-prefix intervention, not an autonomous task-success benchmark."""
import argparse
import json
from pathlib import Path
import sys
import time
import traceback
import numpy as np

ROOT = Path('/media/fulei/fuleivla/ecm_vla')
sys.path.insert(0, str(ROOT / 'scripts/harvestmem_v3'))
from eval_episode import Episode
from open_loop import _load_replay
from phase_probe import points
from openpi_client import websocket_client_policy as wcp
from utils import pack_buffer


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--port', type=int, required=True)
    p.add_argument('--task', required=True)
    p.add_argument('--point', choices=('approach', 'return'), required=True)
    p.add_argument('--context', type=Path, required=True)
    p.add_argument('--out', type=Path, required=True)
    a = p.parse_args()
    path = ROOT / 'results/harvestmem_v3_S1/replays/train_clean' / a.task / 'ep0_attempt0'
    replay = _load_replay(path)
    gt = [json.loads(x) for x in (path / 'demo_gt.jsonl').read_text().splitlines()]
    start = dict(points(replay, gt))[a.point]
    episode = Episode(a.task, 0, 'k0', a.out, split='train')
    episode.enforce_stop = False
    result = {'task': a.task, 'episode': 0, 'intervention': 'expert_prefix', 'point': a.point,
              'policy_start_step': start, 'outcome': 'error', 'error': ''}
    started = time.monotonic()
    try:
        front, wrist, state = episode.reset()
        images, states = [front], [state]
        fixed = np.r_[state[:7], 1.0].astype(np.float32)
        for t in range(start):
            action = fixed if t < 30 else replay['actions'][t]
            front, wrist, state, stop, outcome, _ = episode.step(action, guard=False)
            episode.write_action(action, 'expert_prefix', step=t)
            images.append(front); states.append(state)
            if stop: raise RuntimeError(f'expert prefix terminated at {t}: {outcome}')
        expected = replay['frames'][start]['state']
        state_error = float(np.max(np.abs(state[:7] - expected[:7])))
        result['prefix_joint_max_error_rad'] = state_error
        result['prefix_tcp_error_m'] = float(np.linalg.norm(np.asarray(episode._current_tcp()) - gt[start]['tcp_pos']))
        result['n_at_handoff'] = int(episode.u.in_basket().sum())
        result['N'] = int(episode.u.layout.n_pick)
        if state_error > 0.03 or result['prefix_tcp_error_m'] > 0.02:
            raise RuntimeError('expert prefix did not reproduce the recorded handoff state')
        client = wcp.MMEVLAWebsocketClientPolicy('127.0.0.1', a.port)
        a.context.write_text(json.dumps({'memory': 'uniform'}))
        assert client.reset()['reset_finished']
        for first in range(0, len(images), 64):
            client.add_buffer(pack_buffer(images[first:first+64], states[first:first+64], 30 if first == 0 else 0))
        pending_images, pending_states = [], []
        limit = min(episode.budget, start + (240 if a.point == 'return' else 500))
        while episode.last_outcome == 'ongoing' and episode.u.control_steps < limit:
            if pending_images:
                client.add_buffer(pack_buffer(pending_images, pending_states, 0))
            prediction = client.infer({'observation/image': front, 'observation/wrist_image': wrist,
                'observation/state': state, 'prompt': episode.instruction.lower()})
            pending_images, pending_states = [], []
            for action in np.asarray(prediction['actions'])[:16]:
                t = int(episode.u.control_steps)
                labels = {'oracle_phase': episode.latest_oracle.phase, 'oracle_subgoal': episode.latest_oracle.subgoal,
                          'oracle_target_slot': episode.latest_oracle.target_slot}
                front, wrist, state, stop, outcome, clipping = episode.step(action, guard=True)
                episode.write_action(action, 'policy', step=t, **labels, **clipping)
                pending_images.append(front); pending_states.append(state)
                if stop or episode.u.control_steps >= limit: break
        result.update(outcome=episode.last_outcome, steps=int(episode.u.control_steps),
                      n_in_basket=int(episode.u.in_basket().sum()),
                      reason=episode.last_info.get('v2_reason'), diagnostic_limit=limit,
                      planner_calls=0, enforce_stop=False)
    except BaseException:
        result['error'] = traceback.format_exc()
    finally:
        episode.close()
        result['wall_s'] = time.monotonic() - started
        a.out.mkdir(parents=True, exist_ok=True)
        (a.out / 'result.json').write_text(json.dumps(result, indent=2))
        print(json.dumps(result), flush=True)
    return int(bool(result['error']))


if __name__ == '__main__':
    raise SystemExit(main())
