from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from types import SimpleNamespace
import json
import numpy as np
import jax
import jax.numpy as jnp
from flax import nnx
import train_physttt_rel_pi05 as train
import phys_ttt_pi0 as phys

root = Path(__file__).resolve().parents[1]
manifest = json.loads((root / 'experiment.json').read_text())
variant = manifest['variant']
config = phys.PhysTTTPi0Config(pi05=True, action_horizon=20, max_token_len=64,
    use_physttt=variant != 'rel_only', use_rel_prefix=True, use_ph_fm=True,
    **({'disable_vis_gate': True} if variant == 'nogate' else {}))
abstract = nnx.eval_shape(lambda: config.create(jax.random.key(20261127)))
_, state = nnx.split(abstract, nnx.Param)
params = state.to_pure_dict()
count = sum(x.size for x in jax.tree.leaves(params))
ttt_keys = ('rel_enc', 'ttt_q', 'ttt_k', 'ttt_v', 'ttt_w0', 'ttt_phase_proj', 'ttt_out_adarms')
ttt_count = sum(x.size for k in ttt_keys for x in jax.tree.leaves(params.get(k, {})))
prefix_count = sum(x.size for k in ('rel_prefix_in', 'rel_prefix_out') for x in jax.tree.leaves(params[k]))
assert prefix_count > 0
if variant == 'rel_only':
    assert ttt_count == 0 and all(k not in params for k in ttt_keys)
    full = nnx.eval_shape(lambda: phys.PhysTTTPi0Config(pi05=True, action_horizon=20,
                             max_token_len=64).create(jax.random.key(20261127)))
    _, full_state = nnx.split(full, nnx.Param)
    full_params = full_state.to_pure_dict()
    removed = sum(x.size for k in ttt_keys for x in jax.tree.leaves(full_params[k]))
    assert sum(x.size for x in jax.tree.leaves(full_params)) - count == removed
    assert 340000 <= removed <= 370000, removed
else:
    removed = 0
    assert 340000 <= ttt_count <= 370000, ttt_count
if variant == 'nogate':
    s = np.zeros((4, 32), np.float32)
    s[:, 12] = [1, 1, 1, 0]
    s[:, 27] = [0, 0.05, 0.9, 0.7]
    obs = SimpleNamespace(state=jnp.asarray(s))
    gate = phys.PhysTTTPi0._build_rel_features(SimpleNamespace(disable_vis_gate=True), obs)[2]
    np.testing.assert_array_equal(gate[:, 0], s[:, 12])
    original_gate = phys.PhysTTTPi0._build_rel_features(SimpleNamespace(disable_vis_gate=False), obs)[2]
    np.testing.assert_allclose(original_gate[:, 0], s[:, 12] * s[:, 27])
dataset = object.__new__(train.Batches)
dataset.center_jitter_m = 0.005
dataset.radius_jitter_m = 0.002
dataset.arm_occlusion_prob = 0.0
dataset.neighbor_drop_prob = 0.1
dataset.geo_stats = json.loads((root / 'train/assets/geo_stats.json').read_text())
anchors = json.loads((root / 'physttt_anchors.json').read_text())
info = next(v for v in anchors.values() if v.get('center_m') is not None)
dataset.physttt_anchors = {'test': info}
dataset.records = [{'episode': 'test', 'kind': 'S'}]
motion = np.zeros((2, 2, 8), np.float32)
motion[:, 0, 7] = 0.6
motion[1, 0, 0] = 0.01
dataset.motion = [motion]
dataset.options = (np.zeros((2, 8), np.float32), np.ones((2, 8), np.float32))
dataset.encoder = SimpleNamespace(tokenize=lambda *_: (np.zeros(64, np.int32), np.zeros(64, bool)))
dataset.sample_pairs = lambda *_: [(0, 1)]
dataset.read_frame = lambda _: np.zeros((2, 2, 2, 3), np.float32)
original_encode = train.encode_physttt_state
seen = {}
def capture(*args, **kwargs):
    seen.clear()
    seen.update(kwargs)
    return original_encode(*args, **kwargs)
train.encode_physttt_state = capture
counts = dict(low=0, strong=0, dropout=0)
with ThreadPoolExecutor(max_workers=1) as dataset.frame_workers:
    clean = np.asarray(dataset.batch(0, 1, 20261127, augment=False)[0].state)[0, 0]
    assert seen['rng'] is None and seen['center_jitter_m'] == 0.0
    assert np.any(clean[8:29]) and np.any(clean[29:32])
    for step in range(1000 if variant == 'noiseaug' else 10):
        packed = np.asarray(dataset.batch(step, 1, 20261127, augment=True)[0].state)[0, 0]
        np.testing.assert_array_equal(packed[:8], clean[:8])
        np.testing.assert_array_equal(packed[29:32], clean[29:32])
        sigma = seen['center_jitter_m']
        if not np.any(packed[8:29]):
            assert variant == 'noiseaug'
            counts['dropout'] += 1
        elif sigma == 0.005:
            counts['low'] += 1
        else:
            assert variant == 'noiseaug' and 0.012 <= sigma <= 0.028
            counts['strong'] += 1
    clean_again = np.asarray(dataset.batch(999, 1, 20261127, augment=False)[0].state)[0, 0]
    np.testing.assert_array_equal(clean_again, clean)
if variant == 'noiseaug':
    assert 430 <= counts['low'] <= 570, counts
    assert 330 <= counts['strong'] <= 470, counts
    assert 60 <= counts['dropout'] <= 140, counts
micro = manifest['micro_batch']
physical = ((train.BATCH_SIZE + micro - 1) // micro) * micro
valid = np.arange(physical) < train.BATCH_SIZE
assert physical % manifest['devices'] == 0 and micro % manifest['devices'] == 0
assert valid.sum() == 64 and sum(train.MIX.values()) == 64
report = dict(status='PASSED', variant=variant, trainable_parameters=count,
              physttt_parameters=ttt_count, rel_prefix_parameters=prefix_count,
              removed_parameters=removed, noise_counts=counts,
              effective_batch=int(valid.sum()), physical_batch=physical)
(root / 'self-check.json').write_text(json.dumps(report, indent=2) + '\n')
print(json.dumps(report))
