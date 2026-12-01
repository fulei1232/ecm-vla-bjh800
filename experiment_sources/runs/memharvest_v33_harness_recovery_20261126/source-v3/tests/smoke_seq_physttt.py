"""Real A6 HTTP smoke; only creates files below source-v3 and closes its own server."""
import hashlib
import json
from pathlib import Path
import sys
from threading import Thread
from time import perf_counter
import urllib.request

import numpy as np

SOURCE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(SOURCE/'runtime'))
import pi05_policy as runtime


def main():
    args = runtime.parse_args()
    assert args.policy_mode == 'seq_physttt'
    model = runtime.Pi05LocalPolicy(args.checkpoint, args.assets, num_steps=args.num_steps,
        compilation_cache=args.compilation_cache, policy_mode=args.policy_mode, geo_stats_path=args.geo_stats)
    initial = model._initial_memory.copy()
    np.testing.assert_array_equal(initial, np.asarray(model.model.reset_memory(1)))
    inputs = []
    sample = model._sample_seq
    def record(*a):
        inputs.append(np.asarray(a[4]).copy())
        return sample(*a)
    model._sample_seq = record
    rgb = np.full((256, 256, 3), 128, np.uint8)
    wrist = rgb.copy()
    wrist[:, 64:192, 0] = 180
    norm = json.loads((args.assets/'norm_stats.json').read_text())['norm_stats']['state']
    state = np.asarray(norm['mean'], np.float32)
    geo = model.geo_stats
    fields = dict(target_center_m=geo['center_mean'], target_radius_m=geo['radius_mean'],
                  neighbors=[], prev_state_8=state.tolist(), is_occluded=False, contact_active=False)
    model.predict(rgb, wrist, state, session_id='warmup', reset_memory=True, **fields)
    model._session_memory.pop('warmup')
    metadata = dict(checkpoint=str(args.checkpoint), assets=str(args.assets),
                    action_horizon=20, num_steps=args.num_steps, **runtime.mode_metadata(args.policy_mode))
    server = runtime.ThreadingHTTPServer((args.host, args.port), runtime.make_policy_handler(model, metadata))
    thread = Thread(target=server.serve_forever, daemon=True)
    thread.start()
    client = runtime.Pi05PolicyClient(f'http://{args.host}:{args.port}', timeout_s=120)
    report = dict(health=client.health(), gpu=5, port=args.port, inputs='synthetic RGB, encoder state, observed-anchor fields; no GT')
    samples, weights = [], []
    try:
        def infer(reset=False, occluded=False):
            obs = dict(fields)
            if occluded:
                obs.update(target_center_m=None, target_radius_m=None, is_occluded=True)
            payload = dict(env_rgb=(np.zeros_like(rgb) if occluded else rgb).tolist(),
                wrist_rgb=wrist.tolist(), state=state.tolist(), session_id='smoke-a6', reset_memory=reset, seed=17, **obs)
            started = perf_counter()
            request = urllib.request.Request(client.base_url+'/infer', data=json.dumps(payload).encode(),
                                             headers={'Content-Type': 'application/json'})
            with urllib.request.urlopen(request, timeout=120) as response:
                result = json.load(response)
            result['roundtrip_ms'] = 1000*(perf_counter()-started)
            actions = np.asarray(result['actions'])
            assert actions.shape == (20, 8) and np.isfinite(actions).all()
            assert set(result['self_check']) == set(runtime.SELF_CHECK_FIELDS)
            runtime.validate_self_check(result['self_check'])
            samples.append(result)
            weights.append(model._session_memory['smoke-a6'].copy())
            return result

        infer(reset=True)
        np.testing.assert_array_equal(inputs[-1], initial)
        infer()
        np.testing.assert_array_equal(inputs[-1], weights[0])
        infer(occluded=True)
        np.testing.assert_array_equal(inputs[-1], weights[1])
        assert not np.array_equal(weights[0], weights[1])
        assert not np.array_equal(weights[1], weights[2])
        # Also verify the training model's reset method itself, before taking another frame.
        exact_reset = np.asarray(model.model.reset_memory(1, model._jnp.asarray(weights[-1]), model._jnp.asarray([True])))
        np.testing.assert_array_equal(exact_reset, initial)
        infer(reset=True)
        np.testing.assert_array_equal(inputs[-1], initial)
        np.testing.assert_array_equal(weights[0], weights[3])
        np.testing.assert_array_equal(samples[0]['actions'], samples[3]['actions'])
        assert samples[0]['self_check'] == samples[3]['self_check']
        other = client.predict(rgb, wrist, state, session_id='independent-worker', reset_memory=True, seed=17, **fields)
        np.testing.assert_array_equal(other, np.asarray(samples[0]['actions'], np.float32))
        np.testing.assert_array_equal(model._session_memory['independent-worker'], weights[0])
        np.testing.assert_array_equal(model._session_memory['smoke-a6'], weights[3])
        report.update(action_shape=[20, 8], all_finite=True,
            self_check=[s['self_check'] for s in samples[:3]],
            latency_ms=[round(1000*s['latency_s'], 3) for s in samples],
            roundtrip_ms=[round(s['roundtrip_ms'], 3) for s in samples],
            memory=dict(shape=list(initial.shape), w0_sha256=hashlib.sha256(initial.tobytes()).hexdigest(),
                step_sha256=[hashlib.sha256(w.tobytes()).hexdigest() for w in weights],
                delta_l2=[float(np.linalg.norm((b-a).astype(np.float64))) for a,b in zip([initial]+weights,weights)],
                carried_previous_exact=True, reset_input_w0_exact=True, model_reset_exact=True,
                replay_memory_actions_self_check_exact=True, independent_session_exact=True))
        (SOURCE/'tests/seq-physttt-smoke.json').write_text(json.dumps(report, indent=2)+'\n')
        print(json.dumps(report, ensure_ascii=False), flush=True)
    finally:
        server.shutdown()
        server.server_close()
        thread.join()


if __name__ == '__main__':
    main()
