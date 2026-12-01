"""Assert mixture proportions, recomputed norm_stats, inference parity and padding on actual saved data."""
from collections import Counter
import json
from pathlib import Path
import numpy as np
from openpi.shared import normalize
from train_pi05_dagger_scratch import Batches, MIX, PROMPTS
from pi05_policy import load_norm_stats, normalize_state, unnormalize_actions

scope = Path('/media/fulei/fuleivla/ecm_vla/runs/memharvest_v33_dagger_scratch20k_20261127')
prepared = Path('/media/fulei/fuleivla/ecm_vla/runs/memharvest_v33_dagger_ft20k_20261126/prepared')
old_assets = Path('/media/fulei/fuleivla/ecm_vla/runs/memharvest_v33_pi05_20261124/formal-h800/assets')
new_assets = scope / 'train/assets'
new_assets.mkdir(parents=True, exist_ok=True)

records = json.loads((prepared / 'validated.json').read_text())['records']
data = Batches(prepared, records)
normalize.save(new_assets, data.stats)

new_norm = normalize.load(new_assets)
old_norm = normalize.load(old_assets)
diff = {}
for k in ('state', 'actions'):
    diff[k] = dict(
        q01_old=old_norm[k].q01.tolist(),
        q01_new=new_norm[k].q01.tolist(),
        q01_max_abs_diff=float(np.max(np.abs(new_norm[k].q01 - old_norm[k].q01))),
        q99_old=old_norm[k].q99.tolist(),
        q99_new=new_norm[k].q99.tolist(),
        q99_max_abs_diff=float(np.max(np.abs(new_norm[k].q99 - old_norm[k].q99))),
    )
(scope / 'norm_stats_diff.json').write_text(json.dumps(diff, indent=2) + '\n')

stats = load_norm_stats(new_assets)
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
              sampling_per_batch=MIX, recomputed_normalization=True, inference_preprocessing_matches=True,
              state_q01_max_diff=diff['state']['q01_max_abs_diff'],
              state_q99_max_diff=diff['state']['q99_max_abs_diff'],
              actions_q01_max_diff=diff['actions']['q01_max_abs_diff'],
              actions_q99_max_diff=diff['actions']['q99_max_abs_diff'])
(scope / 'batch-check.json').write_text(json.dumps(report, indent=2) + '\n')
data.frame_workers.shutdown()
print(json.dumps(report, indent=2))
