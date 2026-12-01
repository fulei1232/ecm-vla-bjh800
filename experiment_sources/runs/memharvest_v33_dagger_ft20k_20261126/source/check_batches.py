"""Assert mixture proportions, inference parity and padding on actual saved data."""
from collections import Counter
import json
from pathlib import Path
import numpy as np
from train_pi05_dagger import Batches, MIX, PROMPTS
from pi05_policy import load_norm_stats, normalize_state, unnormalize_actions

root = Path('/media/fulei/fuleivla/ecm_vla/runs/memharvest_v33_dagger_ft20k_20261126')
assets = root.parent / 'memharvest_v33_pi05_20261124/formal-h800/assets'
records = json.loads((root / 'prepared/validated.json').read_text())['records']
data = Batches(root / 'prepared', records, assets)
stats = load_norm_stats(assets)
for step in range(100):
    pairs = data.sample_pairs(step, 33, 42)
    assert len(pairs) == 66 and pairs[64:] == pairs[:2]
    assert Counter(records[i]['sampling_group'] for i, _ in pairs[:64]) == MIX
    assert pairs == data.sample_pairs(step, 33, 42)
for step in (0, 17, 99):
    obs, actions, valid = data.batch(step, 33, 42)
    assert valid.shape == (2, 33) and valid.sum() == 64 and not valid.ravel()[64:].any()
    assert obs.images['base_0_rgb'].shape == obs.images['left_wrist_0_rgb'].shape == (2, 33, 256, 256, 3)
    assert np.isfinite(actions).all() and np.isfinite(obs.state).all()
    for j, (index, frame) in enumerate(data.sample_pairs(step, 33, 42)):
        motion = data.motion[index]
        state = normalize_state(motion[frame, 0], stats)
        assert np.array_equal(obs.state.reshape(66, 32)[j, :8], state)
        tail = np.minimum(frame + np.arange(20), len(motion) - 1)
        recovered = unnormalize_actions(actions.reshape(66, 20, 32)[j], stats)
        assert np.allclose(recovered, motion[tail, 1], atol=1e-6)
        tokens, mask = data.encoder.tokenize(PROMPTS[records[index]['kind']], state)
        assert np.array_equal(tokens, obs.tokenized_prompt.reshape(66, 64)[j])
        assert np.array_equal(mask, obs.tokenized_prompt_mask.reshape(66, 64)[j])
report = dict(passed=True, mixture_batches_checked=100, actual_batches_checked=3,
              sampling_per_batch=MIX, inherited_normalization=True, inference_preprocessing_matches=True)
(root / 'batch-check.json').write_text(json.dumps(report, indent=2) + '\n')
data.frame_workers.shutdown()
print(json.dumps(report))
