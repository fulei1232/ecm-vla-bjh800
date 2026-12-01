"""Regression: the real spawn DataLoader must retain the configured history sampler."""
import argparse
import hashlib
import json
from pathlib import Path
import sys
import numpy as np
import torch

ROOT=Path('/media/fulei/fuleivla/ecm_vla')
RUN=ROOT/'runs/harvestmem_v3_S2_count_stop_20261116'
sys.path[:0]=[str(ROOT/'scripts'),str(ROOT/'src')]
import finetune_event_keyframes as train
from memory_management import event_keyframes as ek
from mme_vla_suite.training.dataset import RoboMMEDataset
from mme_vla_suite.models.config.utils import get_history_config
from openpi.training import data_loader


def identity(x):return x


def digest(row):
    return {k:{'shape':list(np.asarray(row[k]).shape),'sha256':hashlib.sha256(np.ascontiguousarray(row[k]).tobytes()).hexdigest()}
            for k in ('static_image_emb','static_pos_emb','static_state_emb','static_mask','actions')}


def main():
    p=argparse.ArgumentParser();p.add_argument('--label',required=True)
    p.add_argument('--arm',choices=('base','k0','sg','nm','no_memory'),default='base');a=p.parse_args()
    old=ROOT/'runs/harvestmem_v3_S2_count_stop_20261116'
    spec=json.loads((old/'spec.json').read_text())
    train.install_sampler(ek.KeyframeConfig(**spec['sampler']),spec['dataset'],spec['temporal_index'])
    if a.arm in ('k0','sg','nm'):
        sys.path.insert(0,str(ROOT/'scripts/harvestmem_v3'))
        import s2_train
        s2_train.configure_dataset(a.arm,Path(spec['dataset']),spec['temporal_index'])
    elif a.arm=='no_memory':
        sys.path.insert(0,str(ROOT/'scripts/overnight_r12'))
        import finetune_variant
        finetune_variant.configure_dataset({**spec,'variant':'no_memory'})
    cfg=train.train_config(spec);dc=cfg.data.create(cfg.assets_dirs,cfg.model)
    ds=RoboMMEDataset(spec['dataset'],dc,get_history_config(cfg.model.history_config),20)
    weights=json.loads((old/'dataset/meta/source_indices.json').read_text())
    indices=[next(i for i,(idx,_) in enumerate(weights) if idx==t-30) for t in (30,164,297,324)]
    parent=[ds[i] for i in indices]
    loader=torch.utils.data.DataLoader(torch.utils.data.Subset(ds,indices),batch_size=None,num_workers=1,
         multiprocessing_context='spawn',collate_fn=identity,worker_init_fn=data_loader._worker_init_fn)
    children=list(loader)
    rows=[]
    for t,pa,ch in zip((30,164,297,324),parent,children):
        dpa,dch=digest(pa),digest(ch)
        rows.append({'timestep':t,'parent_valid_tokens':int(pa['static_mask'].sum()),
            'worker_valid_tokens':int(ch['static_mask'].sum()),'mismatched_fields':[k for k in dpa if dpa[k]!=dch[k]],
            'parent_prompt':pa['prompt'],'worker_prompt':ch['prompt'],'parent':dpa,'worker':dch})
    (RUN/f'worker_sampler_{a.label}.json').write_text(json.dumps(rows,indent=2))
    print(json.dumps(rows,indent=2),flush=True)
    if a.label!='before':
        assert all(not row['mismatched_fields'] and row['parent_prompt']==row['worker_prompt'] for row in rows)


if __name__=='__main__':main()
