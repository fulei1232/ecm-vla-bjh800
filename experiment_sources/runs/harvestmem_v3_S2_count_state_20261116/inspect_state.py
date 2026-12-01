"""Verify state visibility and token capacity without changing any weights."""
import copy
import dataclasses
import json
from pathlib import Path
import sys
import numpy as np
ROOT=Path('/media/fulei/fuleivla/ecm_vla')
RUN=ROOT/'runs/harvestmem_v3_S2_count_state_20261116'
sys.path[:0]=[str(ROOT/'scripts'),str(ROOT/'src')]
import finetune_event_keyframes as train
from memory_management import event_keyframes as ek
from mme_vla_suite.training.dataset import RoboMMEDataset
from mme_vla_suite.models.config.utils import get_history_config
from openpi.training.data_loader import transform_dataset

def main():
    old=ROOT/'runs/harvestmem_v3_S2_count_stop_20261116'
    spec=json.loads((old/'spec.json').read_text());cfg=train.train_config(spec)
    train.install_sampler(ek.KeyframeConfig(**spec['sampler']),spec['dataset'],spec['temporal_index'])
    weighted=json.loads((old/'dataset/meta/source_indices.json').read_text())
    index=next(i for i,(old,_) in enumerate(weighted) if old==297-30)
    results=[]
    for state_on,length in [(False,64),(True,64),(True,128)]:
        config=dataclasses.replace(cfg,model=dataclasses.replace(cfg.model,discrete_state_input=state_on,max_token_len=length))
        dc=config.data.create(config.assets_dirs,config.model)
        ds=RoboMMEDataset(spec['dataset'],dc,get_history_config(config.model.history_config),20)
        raw=ds[index]
        from openpi import transforms
        tx=transforms.compose([*dc.repack_transforms.inputs,*dc.data_transforms.inputs,
                              transforms.Normalize(dc.norm_stats,use_quantiles=True),*dc.model_transforms.inputs])
        shifted=copy.deepcopy(raw);shifted['state'][2]+=.08
        a,b=tx(copy.deepcopy(raw)),tx(shifted)
        tok=next(t for t in dc.model_transforms.inputs if hasattr(t,'tokenizer'))
        full=dataclasses.replace(tok,tokenizer=type(tok.tokenizer)(512))(transforms.compose(
            [*dc.repack_transforms.inputs,*dc.data_transforms.inputs,transforms.Normalize(dc.norm_stats,use_quantiles=True)])(copy.deepcopy(raw)))
        row={'discrete_state_input':state_on,'max_token_len':length,'pi05':config.model.pi05,
             'history_uses_state':bool(ds.history_config.use_state_emb),'full_prompt_tokens':int(full['tokenized_prompt_mask'].sum()),
             'retained_tokens':int(a['tokenized_prompt_mask'].sum()),
             'changed_prompt_token_positions':np.flatnonzero(a['tokenized_prompt']!=b['tokenized_prompt']).tolist(),
             'state_perturbation_rad':.08,'normalization_bin_rad':float((dc.norm_stats['state'].q99[2]-dc.norm_stats['state'].q01[2])/256)}
        results.append(row)
        if not state_on:assert not row['changed_prompt_token_positions']
        if state_on and length==128:
            assert row['changed_prompt_token_positions'] and row['full_prompt_tokens']<=length
    (RUN/'state_contract_inspection.json').write_text(json.dumps(results,indent=2));print(json.dumps(results),flush=True)

if __name__=='__main__':main()
