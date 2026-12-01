"""Training-only noisy action references; absolute action targets remain unchanged."""
import functools
import json
from pathlib import Path
import sys
import numpy as np
ROOT=Path('/media/fulei/fuleivla/ecm_vla')
sys.path[:0]=[str(ROOT/'scripts'),str(ROOT/'src')]
import finetune_event_keyframes as train
from memory_management import event_keyframes as ek
from mme_vla_suite.training.dataset import RoboMMEDataset

_original_getitem=RoboMMEDataset.__getitem__

def clean_aliases(dataset):
    first={}
    for index,(source,_) in enumerate(json.loads((Path(dataset)/'meta/source_indices.json').read_text())):
        first.setdefault(source,index)
    return set(first.values())

def shifted_state(state,index,settings,low,high):
    rng=np.random.default_rng(np.random.SeedSequence([settings['seed'],int(index)]))
    out=state.copy()
    if rng.random()<settings['probability']:
        noise=np.clip(rng.normal(0,settings['sigma_rad'],7),-settings['clip_rad'],settings['clip_rad'])
        out[:7]=np.clip(out[:7]+noise,low+1e-5,high-1e-5)
    return out

def configure(spec):
    train.install_sampler(ek.KeyframeConfig(**spec['sampler']),spec['dataset'],spec['temporal_index'])
    settings=spec['state_reference_augmentation']
    assert 0<=settings['probability']<=1 and 0<settings['sigma_rad']<=settings['clip_rad']
    stats=json.loads((Path(spec['assets_dir'])/'robomme/norm_stats.json').read_text())['norm_stats']['state']
    low=np.asarray(stats['q01'])[:7];high=np.asarray(stats['q99'])[:7]
    clean=clean_aliases(spec['dataset'])
    def getitem(self,index):
        row=_original_getitem(self,index)
        # DeltaActions runs after this hook, so the relative target shifts with the
        # reference. Images, all historical features and absolute goals are untouched.
        if index not in clean:
            row['state']=shifted_state(row['state'],index,settings,low,high)
        return row
    RoboMMEDataset.__getitem__=getitem
    train.install_worker_setup(functools.partial(configure,spec))
