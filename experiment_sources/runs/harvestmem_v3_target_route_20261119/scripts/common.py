"""Isolated target-selection experiment; the existing Count runs stay intact."""
import hashlib
import json
import os
from pathlib import Path
import sys

ROOT = Path('/media/fulei/fuleivla/ecm_vla')
VENDOR = ROOT.parent / 'acm_vla/vendor/robomme_policy_learning'
RUN = ROOT / 'runs/harvestmem_v3_target_route_20261119'
CHECKPOINT = VENDOR / 'runs/harvestmem_v3_S2_20261111/k0/ckpt/mme_vla_suite/k0/11999'
DATA = ROOT / 'data/harvestmem_v3_dataset_20261110'
SIM = ROOT.parent / 'robomme_benchmark/.venv/bin/python'
JAX = ROOT.parent / 'adaptive_evidence_acquisition_20261009/vendor/robomme_policy_learning/.venv/bin/python'
sys.path[:0] = list(map(str, [VENDOR/'src', VENDOR/'examples/robomme',
    VENDOR/'packages/openpi-client/src', ROOT/'src', ROOT/'scripts', ROOT/'scripts/harvestmem_v3', ROOT]))


def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + '.tmp')
    tmp.write_text(json.dumps(value, ensure_ascii=False, indent=2))
    tmp.replace(path)


def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for block in iter(lambda: f.read(8 << 20), b''):
            h.update(block)
    return h.hexdigest()


def prompt(number, mode='number'):
    if mode == 'marker':
        return 'pick the fruit marked by the cyan ring and put it into the basket'
    assert mode == 'number' and 1 <= number <= 6
    return f'pick fruit number {number}, counting from left to right in the initial front view, and put it into the basket'


def mark(image, center):
    import numpy as np
    image = np.asarray(image).copy()
    x, y, pixels = center
    if pixels >= 4:
        yy, xx = np.ogrid[:image.shape[0], :image.shape[1]]
        radius = max(9., min(18., (pixels / np.pi) ** .5 + 5.))
        ring = abs(np.sqrt((xx-x)**2 + (yy-y)**2) - radius) <= 1.5
        image[ring] = [0, 255, 255]
    return image


def socket_path(mode):
    return Path('/tmp') / f'harvestmem-target-route-20261119-{mode}.sock'


def rpc(mode, **request):
    from multiprocessing.connection import Client
    with Client(str(socket_path(mode)), family='AF_UNIX', authkey=b'target-route-local') as c:
        c.send(request)
        reply = c.recv()
    if not reply['ok']:
        raise RuntimeError(reply['error'])
    return reply['result']


def data_contract():
    import dataclasses
    from mme_vla_suite.training import config as configs
    from openpi.training import checkpoints
    from openpi import transforms
    cfg = configs.get_config('mme_vla_suite')
    cfg = dataclasses.replace(cfg,
        model=dataclasses.replace(cfg.model, use_history=True,
            history_config=(CHECKPOINT.parent/'history_config.txt').read_text()),
        data=dataclasses.replace(cfg.data, assets=configs.AssetsConfig(
            assets_dir=str(DATA/'assets'), asset_id='robomme')))
    dc = cfg.data.create(cfg.assets_dirs, cfg.model)
    norm = checkpoints.load_norm_stats(CHECKPOINT/'assets', dc.asset_id)
    dc = dataclasses.replace(dc, norm_stats=norm)
    output = transforms.compose([*dc.model_transforms.outputs,
        transforms.Unnormalize(norm, use_quantiles=dc.use_quantile_norm), *dc.data_transforms.outputs])
    assert cfg.model.discrete_state_input is False
    return cfg, dc, output
