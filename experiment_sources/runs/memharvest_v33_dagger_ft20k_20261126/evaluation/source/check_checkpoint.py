"""Load the first fine-tuned checkpoint in the exact downstream inference path."""
import json
import sys
from pathlib import Path
import numpy as np
from evaluate_after_training import ROOT, SOURCE, FORMAL, VENDOR, environment, start, wait_ready, health, cleanup, write

sys.path.insert(0, str(SOURCE / 'runtime'))
from pi05_policy import Pi05PolicyClient

assert json.loads((ROOT / 'train/last-checkpoint.json').read_text())['step'] >= 100
checkpoint = ROOT / 'train/checkpoints/100'
assert (checkpoint / '_CHECKPOINT_METADATA').exists()
assert (ROOT / 'train/assets/norm_stats.json').read_bytes() == (FORMAL / 'formal-h800/assets/norm_stats.json').read_bytes()
env = environment() | dict(CUDA_VISIBLE_DEVICES='6', JAX_PLATFORMS='cuda', XLA_PYTHON_CLIENT_MEM_FRACTION='.70',
    PYTHONPATH=f'{VENDOR}/src:{VENDOR}/packages/openpi-client/src',
    OPENPI_DATA_HOME='/media/fulei/fuleivla/acm_vla/cache/openpi', HF_HUB_OFFLINE='1')
try:
    child = start([str(VENDOR / '.venv/bin/python'), '-u', str(SOURCE / 'runtime/pi05_policy.py'), 'serve',
        '--checkpoint', str(checkpoint), '--assets', str(ROOT / 'train/assets'),
        '--compilation-cache', str(ROOT / 'evaluation/jax_cache'), '--host', '127.0.0.1', '--port', '23857'],
        env, ROOT / 'checkpoint-smoke-policy.log')
    wait_ready(child, 23857)
    assert health(23857)['checkpoint'] == str(checkpoint)
    policy, baseline = Pi05PolicyClient('http://127.0.0.1:23857'), Pi05PolicyClient('http://127.0.0.1:23850')
    records = json.loads((ROOT / 'prepared/validated.json').read_text())['records']
    checks = []
    for group in ('D', 'S', 'R'):
        record = next(r for r in records if r['sampling_group'] == group)
        frames = np.load(ROOT / 'prepared' / (record['episode'] + '.rgb.npy'), mmap_mode='r', allow_pickle=False)
        motion = np.load(ROOT / 'prepared' / (record['episode'] + '.motion.npy'), mmap_mode='r', allow_pickle=False)
        index = min(10, len(motion) - 1)
        args = (frames[index, 0], frames[index, 1], motion[index, 0])
        new = policy.predict(*args, skill=record['kind'], seed=2026)
        old = baseline.predict(*args, skill=record['kind'], seed=2026)
        assert new.shape == (20, 8) and np.isfinite(new).all()
        checks.append(dict(group=group, episode=record['episode'], skill=record['kind'],
                           max_action_difference_from_base=float(np.abs(new - old).max())))
    assert any(r['max_action_difference_from_base'] > 1e-7 for r in checks)
    write(ROOT / 'checkpoint-smoke.json', dict(passed=True, checkpoint=str(checkpoint), checks=checks,
                                             inference_only=True, not_a_success_rate_evaluation=True))
    print(json.dumps(checks))
finally:
    cleanup()
