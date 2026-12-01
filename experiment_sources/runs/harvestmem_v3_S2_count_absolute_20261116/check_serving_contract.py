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
RUN=ROOT/'runs/harvestmem_v3_S2_count_absolute_20261116'
sys.path[:0]=[str(ROOT/'scripts'),str(ROOT/'src')]
import finetune_event_keyframes as train
from memory_management import event_keyframes as ek, action_representation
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
    train.install_sampler(ek.KeyframeConfig(**spec['sampler']),spec['dataset'],spec['temporal_index'])
    dc=cfg.data.create(cfg.assets_dirs,cfg.model)
    original=json.loads((ROOT/'data/harvestmem_v3_dataset_20261110/assets/robomme/norm_stats.json').read_text())
    updated=json.loads((RUN/'assets/robomme/norm_stats.json').read_text())
    assert original['norm_stats']['actions']!=updated['norm_stats']['actions']
    assert not any(isinstance(t,transforms.DeltaActions) for t in dc.data_transforms.inputs)
    assert not any(isinstance(t,transforms.AbsoluteActions) for t in dc.data_transforms.outputs)
    reference=np.asarray([-1.7306,-.5484,-.0061,2.0666,-.181,.0534,-1.3933])
    lo=np.asarray(dc.norm_stats['state'].q01)[:7];hi=np.asarray(dc.norm_stats['state'].q99)[:7]
    def bins(q):return np.floor((np.clip((q-lo)/(hi-lo+1e-6)*2-1,-1,1)+1)*128).astype(int)
    assert np.all(bins(reference)!=bins(reference-.08)) and np.all(bins(reference)!=bins(reference+.08))
    ds=RoboMMEDataset(spec['dataset'],dc,get_history_config(cfg.model.history_config),20)
    tx=data_loader.transform_dataset(ds,dc)
    weights=json.loads((Path(spec['dataset'])/'meta/source_indices.json').read_text())
    points=[30,164,297,324];indices=[next(i for i,(old,_) in enumerate(weights) if old==t-30) for t in points]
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
        changed=output({'state':a['state'].copy()+.1,'actions':a['actions'].copy()})['actions']
        row['output_shift_from_reference_change']=float(abs(changed-recovered).max())
        assert row['output_shift_from_reference_change']==0
        rows.append(row)
    # Serialization roundtrip before any checkpoint can be saved.
    module_spec=importlib.util.spec_from_file_location('state_contract_serve',ROOT/'scripts/overnight_r12/serve.py')
    serve=importlib.util.module_from_spec(module_spec);module_spec.loader.exec_module(serve)
    with tempfile.TemporaryDirectory() as temporary:
        path=Path(temporary);fake=type('C',(),{'checkpoint_dir':path,'model':cfg.model,'data':cfg.data})()
        train.save_sampling_config(fake,ek.KeyframeConfig(**spec['sampler']),spec['temporal_index'])
        assert action_representation.load(path/'399')=='absolute_joint'
        (path/'action_representation.json').write_text('{"mode":"invalid"}')
        try:action_representation.load(path/'399')
        except ValueError:pass
        else:raise AssertionError('invalid action mode accepted')
        (path/'action_representation.json').unlink()
        assert action_representation.load(path/'399')=='delta_joint'
        assert serve.model_input_settings(path/'399')==spec['model_input']
        assert serve.sampling_settings(path/'399')['frames']==32
        (path/'model_input_config.json').write_text('{"discrete_state_input": "true", "max_token_len":128}')
        try:serve.model_input_settings(path/'399')
        except ValueError:pass
        else:raise AssertionError('invalid boolean accepted')
    baseline=json.loads((RUN/'contract_regression.json').read_text())
    assert rows==baseline,'serving repository transforms differ from training repository'
    (RUN/'serving_contract_regression.json').write_text(json.dumps(rows,indent=2));print(json.dumps(rows),flush=True)

if __name__=='__main__':main()
