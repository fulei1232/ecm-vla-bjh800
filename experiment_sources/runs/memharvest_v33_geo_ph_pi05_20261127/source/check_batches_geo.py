"""Assert mixture proportions, 3D geo_state parity, occlusion bounds, and recomputed norm_stats."""
from collections import Counter
import json
from pathlib import Path
import numpy as np
from openpi.shared import normalize
from geo_pi0 import encode_geo_state
from train_geo_ph_pi05 import Batches, MIX, PROMPTS
from pi05_policy import load_norm_stats, normalize_state, unnormalize_actions

scope = Path('/media/fulei/fuleivla/ecm_vla/runs/memharvest_v33_geo_ph_pi05_20261127')
prepared = Path('/media/fulei/fuleivla/ecm_vla/runs/memharvest_v33_dagger_ft20k_20261126/prepared')
new_assets = scope / 'train/assets'
new_assets.mkdir(parents=True, exist_ok=True)

records = json.loads((prepared / 'validated.json').read_text())['records']
geo_anchors = json.loads((scope / 'geo_anchors.json').read_text())
geo_stats = json.loads((new_assets / 'geo_stats.json').read_text())

data = Batches(prepared, records, geo_anchors, geo_stats, use_geo_adarms=True, arm_occlusion_prob=0.30)
normalize.save(new_assets, data.stats)
stats = load_norm_stats(new_assets)

for step in range(100):
    pairs = data.sample_pairs(step, 33, 42)
    assert len(pairs) == 66 and pairs[64:] == pairs[:2]
    assert Counter(records[i]['sampling_group'] for i, _ in pairs[:64]) == MIX
    assert pairs == data.sample_pairs(step, 33, 42)

for step in (0, 17, 99):
    obs, actions, valid = data.batch(step, 33, 42, augment=False)
    assert valid.shape == (2, 33) and valid.sum() == 64 and not valid.ravel()[64:].any()
    assert obs.images['base_0_rgb'].shape == obs.images['left_wrist_0_rgb'].shape == (2, 33, 256, 256, 3)
    assert np.isfinite(actions).all() and np.isfinite(obs.state).all()
    for j, (index, frame) in enumerate(data.sample_pairs(step, 33, 42)):
        rec = records[index]
        motion = data.motion[index]
        s8 = normalize_state(motion[frame, 0], stats)
        info = geo_anchors[rec['episode']]
        expected_s32 = encode_geo_state(s8, info['center_m'], info['radius_m'], rec['kind'], geo_stats)
        assert np.array_equal(obs.state.reshape(66, 32)[j], expected_s32)
        if rec['kind'] == 'R':
            assert obs.state.reshape(66, 32)[j, 12] == 0.0
        else:
            assert obs.state.reshape(66, 32)[j, 12] == 1.0
        tail = np.minimum(frame + np.arange(20), len(motion) - 1)
        recovered = unnormalize_actions(actions.reshape(66, 20, 32)[j], stats)
        assert np.allclose(recovered, motion[tail, 1], atol=1e-6)
        tokens, mask = data.encoder.tokenize(PROMPTS[rec['kind']], s8)
        assert np.array_equal(tokens, obs.tokenized_prompt.reshape(66, 64)[j])
        assert np.array_equal(mask, obs.tokenized_prompt_mask.reshape(66, 64)[j])

# Check augmented batch stays finite and wrist camera is untouched by asymmetric occlusion.
obs_aug, _, _ = data.batch(0, 33, 42, augment=True)
obs_clean, _, _ = data.batch(0, 33, 42, augment=False)
assert np.isfinite(obs_aug.state).all()
assert np.array_equal(obs_aug.images['left_wrist_0_rgb'], obs_clean.images['left_wrist_0_rgb'])
assert not np.array_equal(obs_aug.images['base_0_rgb'], obs_clean.images['base_0_rgb'])

report = dict(passed=True, mixture_batches_checked=100, actual_batches_checked=3,
              sampling_per_batch=MIX, geo_adarms_state_parity=True,
              asymmetric_arm_occlusion_verified=True, recomputed_normalization=True)
(scope / 'batch-check.json').write_text(json.dumps(report, indent=2) + '\n')
data.frame_workers.shutdown()
print(json.dumps(report, indent=2))
