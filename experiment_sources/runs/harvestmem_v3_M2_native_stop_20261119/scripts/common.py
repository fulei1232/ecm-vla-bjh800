"""Shared audited K0 input/output contract for the two L1 experiments."""
import dataclasses
import hashlib
import json
import os
from pathlib import Path
import sys

ROOT = Path('/media/fulei/fuleivla/ecm_vla')
VENDOR = ROOT.parent / 'acm_vla/vendor/robomme_policy_learning'
PREVIOUS = ROOT / 'runs/harvestmem_v3_L1_readout_20261117'
PARENT = ROOT / 'runs/harvestmem_v3_N10_paired_fit_20261117'
LAST = ROOT / 'runs/harvestmem_v3_N10_fullstop_20261117'
PRIOR = ROOT / 'runs/harvestmem_v3_N10_recovery_20261118'
CONTROL = ROOT / 'runs/harvestmem_v3_N10_joint_feedback_20261118'
PREV_L2 = ROOT / 'runs/harvestmem_v3_N10_L2_20261118'
EDGE = ROOT / 'runs/harvestmem_v3_N10_L2_edge_train_20261118'
SOURCE = ROOT / 'runs/harvestmem_v3_N10_L2_907_quota_20261118'
BASELINE = ROOT / 'runs/harvestmem_v3_N10_L2_coverage_20261118'
RUN = ROOT / 'runs/harvestmem_v3_M2_native_stop_20261119'
CLOSED = ROOT / 'runs/harvestmem_v3_N10_closedloop_20261117'
FROZEN = ROOT / 'runs/harvestmem_v3_N10_stop907_20261117'
ENGINEERING = ROOT / 'runs/harvestmem_v3_M1_engineering_20261117'
M0 = ROOT / 'runs/harvestmem_v3_M0_readonly_20261117'
CHECKPOINT = VENDOR / 'runs/harvestmem_v3_S2_20261111/k0/ckpt/mme_vla_suite/k0/11999'
DATA = ROOT / 'data/harvestmem_v3_dataset_20261110'
sys.path[:0] = [str(VENDOR / 'src'), str(VENDOR / 'examples/robomme'),
               str(VENDOR / 'packages/openpi-client/src'), str(ROOT / 'src'),
               str(ROOT / 'scripts/harvestmem_v3'), str(ROOT)]


def write_json(path, value):
    path = Path(path)
    tmp = path.with_suffix(path.suffix + '.tmp')
    tmp.write_text(json.dumps(value, ensure_ascii=False, indent=2))
    tmp.replace(path)


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def data_contract():
    from mme_vla_suite.training import config as configs
    from mme_vla_suite.training.dataset import RoboMMEDataset
    from mme_vla_suite.models.config.utils import get_history_config
    from openpi.training import checkpoints
    from openpi import transforms
    from memory_management.count_condition import count_data_config
    cfg = configs.get_config('mme_vla_suite')
    cfg = dataclasses.replace(cfg,
        model=dataclasses.replace(cfg.model, use_history=True,
            history_config=(CHECKPOINT.parent / 'history_config.txt').read_text()),
        data=dataclasses.replace(cfg.data, assets=configs.AssetsConfig(
            assets_dir=str(DATA / 'assets'), asset_id='robomme')))
    dc = cfg.data.create(cfg.assets_dirs, cfg.model)
    norm = checkpoints.load_norm_stats(CHECKPOINT / 'assets', dc.asset_id)
    dc = dataclasses.replace(dc, norm_stats=norm)
    ds = RoboMMEDataset(str(DATA), dc, get_history_config(cfg.model.history_config), 20)
    output = transforms.compose([*dc.model_transforms.outputs,
        transforms.Unnormalize(norm, use_quantiles=dc.use_quantile_norm),
        *dc.data_transforms.outputs])
    assert cfg.model.discrete_state_input is False
    return cfg, count_data_config(dc), ds, output


def event_rows():
    episodes = json.loads((DATA / 'meta/episodes.json').read_text())
    layouts = {x['global_episode']: x for x in json.loads((M0 / 'layout_split.json').read_text())['rows']}
    rows = []
    for item in json.loads((ENGINEERING / 'release_expert_replay.json').read_text()):
        ep = item['episode']
        assert 0 <= ep < 200 and ep != 232
        meta, layout = episodes[ep], layouts[ep]
        for k, pair in enumerate(item['pairs'], 1):
            t = pair['trigger']
            rows.append(dict(id=len(rows), episode=ep, t=t, k=k, N=meta['n_pick'],
                label='stop' if k == meta['n_pick'] else 'continue', split=layout['split'],
                sample_index=meta['first_sample'] + t - meta['exec_start_idx'],
                layout_sha256=layout['layout_sha256'], seed=layout['actual_layout_seed']))
    assert len(rows) == 1294
    assert sum(r['split'] == 'train' for r in rows) == 1040
    return rows


def base_hash(model):
    import jax
    import numpy as np
    from flax import nnx
    params = nnx.state(model, nnx.Param).to_pure_dict()
    params.pop('count_condition', None)
    h = hashlib.sha256()
    count = 0
    for path, value in jax.tree_util.tree_flatten_with_path(params)[0]:
        value = np.asarray(value)
        h.update(str(path).encode())
        h.update(value.tobytes())
        count += value.size
    return dict(sha256=h.hexdigest(), parameters=count)


def save_adapter(path, state):
    import numpy as np
    params = state.to_pure_dict()['count_condition']
    np.savez(path, **{f'{layer}/{key}': np.asarray(value)
                     for layer, values in params.items() for key, value in values.items()})


def load_adapter(model, path):
    import numpy as np
    from flax import nnx
    from memory_management.count_condition import l1_trainable_filter
    state = nnx.state(model, l1_trainable_filter())
    expected = state.to_pure_dict()
    with np.load(path) as arrays:
        assert set(arrays.files) == {f'{layer}/{key}' for layer, vals in expected['count_condition'].items() for key in vals}
        for layer, values in expected['count_condition'].items():
            for key, value in values.items():
                new = arrays[f'{layer}/{key}']
                assert new.shape == value.shape and np.isfinite(new).all()
                values[key] = new
    state.replace_by_pure_dict(expected)
    nnx.update(model, state)

EXPERIMENT = RUN
if os.environ.get('NATIVE_STOP_ARM'):
    RUN = Path(os.environ['NATIVE_STOP_ARM'])
if os.environ.get('FULLSTOP_EVAL_DIR'):
    RUN = Path(os.environ['FULLSTOP_EVAL_DIR'])
SOCKET = Path('/tmp') / ('n10-fullstop-'+hashlib.sha256(str(RUN).encode()).hexdigest()[:20]+'.sock')
