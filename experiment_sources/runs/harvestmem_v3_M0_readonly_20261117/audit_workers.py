"""Reconstruct old parent-only K0/NM patch under real spawn; CPU, no model."""
import os
os.environ['CUDA_VISIBLE_DEVICES'] = ''
os.environ['JAX_PLATFORMS'] = 'cpu'
os.environ['PYTHONDONTWRITEBYTECODE'] = '1'
import argparse
import hashlib
import importlib.util
import json
from pathlib import Path
import sys
from types import SimpleNamespace

import numpy as np
import torch

ROOT = Path('/media/fulei/fuleivla/ecm_vla')
OUT = ROOT/'runs/harvestmem_v3_M0_readonly_20261117'
VENDOR = Path('/media/fulei/fuleivla/acm_vla/vendor/robomme_policy_learning')
sys.path[:0] = [str(VENDOR/'src'), str(ROOT/'src'), str(ROOT/'scripts/harvestmem_v3')]
from mme_vla_suite.training.dataset import RoboMMEDataset
from mme_vla_suite.models.config.utils import get_history_config
from openpi.training import data_loader


def identity(x):
    return x


def load_module(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


def fingerprint(row):
    return {k: {'shape': list(np.asarray(row[k]).shape), 'sha256': hashlib.sha256(np.ascontiguousarray(row[k]).tobytes()).hexdigest()}
            for k in ['static_image_emb', 'static_pos_emb', 'static_state_emb', 'static_mask', 'state', 'actions']}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--arm', choices=['k0','nm'], required=True)
    args = parser.parse_args()
    os.chdir(VENDOR)  # The official history-config loader resolves paths from the policy checkout.
    torch.set_num_threads(2)
    backup = ROOT/'runs/harvestmem_v3_S2_count_pipeline_20261116/source_before_worker_fix/scripts'
    base = load_module('finetune_event_keyframes', backup/'finetune_event_keyframes.py')
    old = load_module('m0_old_s2', backup/'harvestmem_v3/s2_train.py')
    dataset = ROOT/'data/harvestmem_v3_dataset_20261110'
    old.install_uniform_memory(dataset, 'order')
    if args.arm == 'nm':
        old.install_no_memory('order')
    # Dataset needs normalization only. Avoid creating unrelated tokenizers/model transforms.
    stats = json.loads((dataset/'assets/robomme/norm_stats.json').read_text())['norm_stats']
    dc = SimpleNamespace(norm_stats={key: SimpleNamespace(**{n:np.asarray(v) for n,v in value.items()})
                                    for key,value in stats.items()}, use_quantile_norm=False)
    history = get_history_config('perceptual-framesamp-modul.yaml')
    ds = RoboMMEDataset(str(dataset), dc, history, 20)
    # Actual S2 episode 0 indices: execution starts at t=30; no weighted diagnostic dataset.
    times = [30, 164, 297]
    indices = [t-30 for t in times]
    parent = [ds[i] for i in indices]
    for t, row in zip(times, parent):
        assert row['epis_idx'].item() == 0 and row['step_idx'].item() == t
    loader = torch.utils.data.DataLoader(torch.utils.data.Subset(ds, indices), batch_size=None,
                                       num_workers=1, multiprocessing_context='spawn', collate_fn=identity,
                                       worker_init_fn=data_loader._worker_init_fn)
    child = list(loader)
    # An independent unpatched class method in the parent produces the same official default contract.
    fresh = load_module('m0_default_dataset', VENDOR/'src/mme_vla_suite/training/dataset.py')
    RoboMMEDataset.prepare_frame_sampling = fresh.RoboMMEDataset.prepare_frame_sampling
    default = [ds[i] for i in indices]
    base.install_sampler(old.ek.KeyframeConfig(frames=32,events=0,radius=.03,tol=.005), dataset, 'absolute')
    uniform32 = [ds[i] for i in indices]
    records = []
    for t, pa, ch, de, se in zip(times, parent, child, default, uniform32):
        fp, fc, fd = fingerprint(pa), fingerprint(ch), fingerprint(de)
        fs = fingerprint(se)
        records.append({'timestep': t, 'parent_valid_tokens': int(pa['static_mask'].sum()),
                        'worker_valid_tokens': int(ch['static_mask'].sum()),
                        'default_valid_tokens': int(de['static_mask'].sum()),
                        'parent_worker_mismatches': [k for k in fp if fp[k]!=fc[k]],
                        'worker_default_mismatches': [k for k in fc if fc[k]!=fd[k]],
                        'worker_uniform32_absolute_mismatches': [k for k in fc if fc[k]!=fs[k]],
                        'parent_prompt': pa['prompt'], 'worker_prompt': ch['prompt'],
                        'parent': fp, 'worker': fc, 'default': fd, 'uniform32_absolute': fs})
    result = {'arm': args.arm, 'kind': 'reconstruction from saved pre-fix sampler code plus retained official dataset/spawn code; not a captured historical batch',
              'old_entry_path': str(backup/'harvestmem_v3/s2_train.py'),
              'dataset_module': sys.modules['mme_vla_suite.training.dataset'].__file__,
              'data_loader_module': data_loader.__file__, 'no_model_loaded': True, 'optimizer_updates': 0,
              'gpu_visible': os.environ['CUDA_VISIBLE_DEVICES'], 'records': records}
    (OUT/f'worker_reconstruction_{args.arm}.json').write_text(json.dumps(result, indent=2))
    assert all(not r['worker_default_mismatches'] for r in records)
    assert all(not r['worker_uniform32_absolute_mismatches'] for r in records)
    assert [r['worker_valid_tokens'] for r in records] == [496,512,512]
    assert all(r['parent_prompt']==r['worker_prompt'] for r in records)
    print(json.dumps({k:v for k,v in result.items() if k!='records'},indent=2))
    print([(r['timestep'],r['parent_valid_tokens'],r['worker_valid_tokens'],r['worker_default_mismatches']) for r in records])


if __name__ == '__main__':
    main()
