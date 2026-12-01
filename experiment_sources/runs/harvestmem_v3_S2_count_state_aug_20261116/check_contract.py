"""Real spawned training inputs retain current state, all prompt tokens and history."""
import copy
import dataclasses
import hashlib
import importlib.util
import json
from pathlib import Path
import sys
import tempfile
import numpy as np
import torch
ROOT=Path('/media/fulei/fuleivla/ecm_vla')
RUN=ROOT/'runs/harvestmem_v3_S2_count_state_aug_20261116'
sys.path[:0]=[str(ROOT/'scripts'),str(ROOT/'src')]
import state_reference_augmentation as augmentation
import finetune_event_keyframes as train
from memory_management import event_keyframes as ek
from mme_vla_suite.training.dataset import RoboMMEDataset
from mme_vla_suite.models.config.utils import get_history_config
from openpi.training import data_loader
from openpi import transforms

def identity(x):return x
def digest(row):
    return {k:hashlib.sha256(np.ascontiguousarray(v).tobytes()).hexdigest() for k,v in row.items() if isinstance(v,np.ndarray)}

def main():
    spec=json.loads((RUN/'spec.json').read_text());cfg=train.train_config(spec)
    assert cfg.model.discrete_state_input is True and cfg.model.max_token_len==128
    augmentation.configure(spec)
    dc=cfg.data.create(cfg.assets_dirs,cfg.model)
    original=json.loads((ROOT/'data/harvestmem_v3_dataset_20261110/assets/robomme/norm_stats.json').read_text())
    updated=json.loads((Path(spec['assets_dir'])/'robomme/norm_stats.json').read_text())
    assert original['norm_stats']['actions']==updated['norm_stats']['actions']
    reference=np.asarray([-1.7306,-.5484,-.0061,2.0666,-.181,.0534,-1.3933])
    lo=np.asarray(dc.norm_stats['state'].q01)[:7];hi=np.asarray(dc.norm_stats['state'].q99)[:7]
    def bins(q):return np.floor((np.clip((q-lo)/(hi-lo+1e-6)*2-1,-1,1)+1)*128).astype(int)
    assert np.all(bins(reference)!=bins(reference-.08)) and np.all(bins(reference)!=bins(reference+.08))
    ds=RoboMMEDataset(spec['dataset'],dc,get_history_config(cfg.model.history_config),20)
    tx=data_loader.transform_dataset(ds,dc)
    weights=json.loads((Path(spec['dataset'])/'meta/source_indices.json').read_text())
    points=[30,164,297,324]
    clean=augmentation.clean_aliases(spec['dataset'])
    settings=spec['state_reference_augmentation']
    indices=[next(i for i,(old,_) in enumerate(weights) if old==t-30 and i not in clean and
        np.random.default_rng(np.random.SeedSequence([settings['seed'],i])).random()<settings['probability']) for t in points]
    parent=[tx[i] for i in indices]
    loader=torch.utils.data.DataLoader(torch.utils.data.Subset(tx,indices),batch_size=None,num_workers=1,
        multiprocessing_context='spawn',collate_fn=identity,worker_init_fn=data_loader._worker_init_fn)
    children=list(loader);rows=[]
    for t,a,b in zip(points,parent,children):
        da,db=digest(a),digest(b)
        assert da==db,(t,[k for k in da if da[k]!=db[k]])
        row={'timestep':t,'mismatched_fields':[],'prompt_tokens':int(a['tokenized_prompt_mask'].sum()),
             'prompt_capacity':len(a['tokenized_prompt']),'history_tokens':int(a['static_mask'].sum()),'hashes':da}
        assert row['prompt_tokens']<128 and row['prompt_tokens']>64
        output=transforms.compose([*dc.model_transforms.outputs,transforms.Unnormalize(dc.norm_stats,use_quantiles=True),*dc.data_transforms.outputs])
        recovered=output({'state':a['state'].copy(),'actions':a['actions'].copy()})['actions']
        row['action_roundtrip_max_error']=float(abs(recovered-ds[indices[points.index(t)]]['actions']).max())
        assert row['action_roundtrip_max_error']<1e-6
        raw=augmentation._original_getitem(ds,indices[points.index(t)])
        augmented=ds[indices[points.index(t)]]
        shift=augmented['state']-raw['state']
        assert 0<float(abs(shift[:7]).max())<=.100001 and shift[7]==0
        for key in ('actions','image','wrist_image','static_image_emb','static_pos_emb','static_state_emb','static_mask'):
            assert np.array_equal(raw[key],augmented[key]),key
        relative_before=raw['actions'][:,:7]-raw['state'][:7]
        relative_after=augmented['actions'][:,:7]-augmented['state'][:7]
        row['relative_label_shift_error']=float(abs(relative_after-relative_before+shift[:7]).max())
        assert row['relative_label_shift_error']<1e-6
        row['reference_shift_rad']=shift[:7].tolist()
        row['original_targets_images_history_preserved']=True
        rows.append(row)
    # Serialization roundtrip before any checkpoint can be saved.
    module_spec=importlib.util.spec_from_file_location('state_contract_serve',ROOT/'scripts/overnight_r12/serve.py')
    serve=importlib.util.module_from_spec(module_spec);module_spec.loader.exec_module(serve)
    with tempfile.TemporaryDirectory() as temporary:
        path=Path(temporary);fake=type('C',(),{'checkpoint_dir':path,'model':cfg.model})()
        train.save_sampling_config(fake,ek.KeyframeConfig(**spec['sampler']),spec['temporal_index'])
        assert serve.model_input_settings(path/'399')==spec['model_input']
        assert serve.sampling_settings(path/'399')['frames']==32
        (path/'model_input_config.json').write_text('{"discrete_state_input": "true", "max_token_len":128}')
        try:serve.model_input_settings(path/'399')
        except ValueError:pass
        else:raise AssertionError('invalid boolean accepted')
    (RUN/'contract_regression.json').write_text(json.dumps(rows,indent=2));print(json.dumps(rows),flush=True)

if __name__=='__main__':main()
