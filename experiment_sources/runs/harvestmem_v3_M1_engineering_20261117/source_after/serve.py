#!/usr/bin/env python3
"""Policy server for the overnight R12 diagnosis: the official MME-VLA server with the memory selector
chosen per episode from a context file written by the client before reset.

  memory=uniform  checkpoint-declared frame count/time index; legacy fallback is 16 frames/order
  memory=ka       event_keyframes.select(frames=16, events=12, per_event=release) on the any_hanging distance,
                  read from the client's per-frame trace (simulator geometry, same signal as training)
  memory=none     only the current frame

Usage: serve.py --checkpoint <dir> --port <p> --context <file>
"""
import argparse
import dataclasses
import json
import os
from pathlib import Path
import importlib.util
import sys

import numpy as np

ECM = Path('/media/fulei/fuleivla/ecm_vla')
POLICY = Path('/media/fulei/fuleivla/acm_vla/vendor/robomme_policy_learning')
sys.path[:0] = [str(ECM / 'src')]
from memory_management import event_keyframes as ek  # noqa: E402
from memory_management.policy_adapter import install_temporal_index  # noqa: E402

KA = ek.KeyframeConfig(frames=16, events=12, radius=0.03, tol=0.005, per_event='release')


def sampling_settings(checkpoint):
    path = Path(checkpoint).parent / 'memory_sampling.json'
    settings = json.loads(path.read_text()) if path.exists() else {'frames': 16, 'temporal_index': 'order'}
    if type(settings['frames']) is not int or not 1 <= settings['frames'] <= 32:
        raise ValueError(f'Invalid memory frame budget: {settings}')
    if settings['temporal_index'] not in ('absolute', 'order'):
        raise ValueError(f'Invalid temporal index: {settings}')
    return settings


def model_input_settings(checkpoint):
    path = Path(checkpoint).parent / 'model_input_config.json'
    if not path.exists():
        return None  # Legacy checkpoints retain their original state-blind input contract.
    settings = json.loads(path.read_text())
    if set(settings) != {'discrete_state_input', 'max_token_len'}:
        raise ValueError(f'Invalid model input settings: {settings}')
    if type(settings['discrete_state_input']) is not bool:
        raise ValueError('discrete_state_input must be a boolean')
    if type(settings['max_token_len']) is not int or settings['max_token_len'] <= 0:
        raise ValueError('max_token_len must be a positive integer')
    return settings



def action_sampling_settings(checkpoint):
    path = Path(checkpoint).parent / 'action_sampling.json'
    if not path.exists():
        return {'noise': 'per_query'}
    settings = json.loads(path.read_text())
    if set(settings) != {'noise'} or settings['noise'] not in ('per_query', 'per_episode'):
        raise ValueError(f'Invalid action sampling settings: {settings}')
    return settings

def main():
    p = argparse.ArgumentParser()
    p.add_argument('--checkpoint', required=True)
    p.add_argument('--port', type=int, required=True)
    p.add_argument('--context', type=Path, required=True)
    p.add_argument('--count-condition-zero', action='store_true',
                   help='M1 opt-in: attach a zero-initialized count condition; no parameter updates')
    a = p.parse_args()
    if a.count_condition_zero:
        # The interpreter's editable install may point to another experimental vendor copy.
        sys.path[:0] = [str(POLICY / 'src'), str(POLICY / 'examples/robomme'),
                       str(POLICY / 'packages/openpi-client/src')]
    sampling = sampling_settings(a.checkpoint)
    model_input = model_input_settings(a.checkpoint)
    action_sampling = action_sampling_settings(a.checkpoint)
    print('Checkpoint action sampling:', action_sampling, flush=True)
    from memory_management import action_representation
    action_mode = action_representation.load(a.checkpoint)
    print("Checkpoint action representation:", action_mode, flush=True)
    print('Checkpoint memory sampling:', sampling, flush=True)
    print('Checkpoint model input:', model_input, flush=True)
    spec = importlib.util.spec_from_file_location('official_server_entry', POLICY / 'scripts/serve_policy.py')
    entry = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = entry
    spec.loader.exec_module(entry)
    factory = entry.create_policy

    def instrument(args):
        if model_input is None and action_mode == 'delta_joint':
            policy = factory(args)
        else:
            config = entry._config.get_config(args.policy.config)
            config = dataclasses.replace(config, model=dataclasses.replace(config.model, **(model_input or {})),
                                         data=action_representation.configure(config.data, action_mode))
            policy = entry._policy_config.create_trained_policy(
                config, args.policy.dir, default_prompt=args.default_prompt, seed=args.seed)
        if action_sampling['noise'] == 'per_episode':
            import jax
            original_infer = policy.infer
            def infer(obs):
                # Keep one sampling latent per episode; observations and history still update.
                policy._rng = jax.random.key(policy._seed)
                return original_infer(obs)
            policy.infer = infer
        state = {'memory': 'uniform', 'trace': None}
        if a.count_condition_zero:
            import inspect
            expected = POLICY / 'src/mme_vla_suite/models/integration/history_pi0.py'
            if Path(inspect.getfile(type(policy._model))).resolve() != expected.resolve():
                raise RuntimeError('M1 count condition requires the audited K0 model source')
            from memory_management.count_condition import install_count_condition
            from openpi.shared import nnx_utils
            install_count_condition(policy._model)
            policy._sample_actions = nnx_utils.module_jit(policy._model.sample_actions)
        original_reset = policy.reset

        def read_distances(n):
            rows = [json.loads(x) for x in Path(state['trace']).read_text().splitlines() if x.strip()]
            if len(rows) < n:
                raise RuntimeError(f'trace has {len(rows)} rows, need {n}')
            return np.asarray([r['distance'] for r in rows[:n]], dtype=np.float64)

        def install_selector():
            buffer = policy.mem_buffer

            def indices(step_idx, token_budget, token_per_image):
                t = int(step_idx)
                if state['memory'] == 'none':
                    return [t]
                if state['memory'] == 'ka':
                    frames, _ = ek.select(read_distances(t + 1), t, KA)
                    return frames
                frames, _ = ek.select(np.full(t + 1, 10.0), t, ek.KeyframeConfig(frames=sampling['frames'], events=0))
                return frames

            buffer.get_frame_sampling_indices = indices

        def reset():
            if a.context.exists():
                state.update(json.loads(a.context.read_text()))
            result = original_reset()  # The temporal wrapper is re-applied to the new buffer.
            install_selector()
            return result

        policy.reset = reset
        install_temporal_index(policy, sampling['temporal_index'])
        install_selector()
        if os.environ.get('E4B_PROBE_DIR'):
            from harvestmem_v3.e4b_inference_probe import install_probe
            install_probe(policy, os.environ['E4B_PROBE_DIR'])
        return policy

    entry.create_policy = instrument
    entry.main(entry.Args(seed=7, port=a.port,
                          policy=entry.Checkpoint(config='mme_vla_suite', dir=a.checkpoint)))


if __name__ == '__main__':
    main()
