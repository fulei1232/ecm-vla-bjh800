import os
os.environ['CUDA_VISIBLE_DEVICES']='';os.environ['JAX_PLATFORMS']='cpu'
import sys,json,dataclasses,types,hashlib
from pathlib import Path
import numpy as np
import jax,jax.numpy as jnp
ROOT=Path('/media/fulei/fuleivla/ecm_vla');OUT=ROOT/'runs/harvestmem_v3_M1_engineering_20261117';V=ROOT.parent/'acm_vla/vendor/robomme_policy_learning';CK=V/'runs/harvestmem_v3_S2_20261111/k0/ckpt/mme_vla_suite/k0/11999';DATA=ROOT/'data/harvestmem_v3_dataset_20261110'
from mme_vla_suite.training import config as configs
from mme_vla_suite.training.dataset import RoboMMEDataset
from mme_vla_suite.models.config.utils import get_history_config
from mme_vla_suite.policies.policy import MME_VLA_Policy
from mme_vla_suite.models.integration.history_observation import HistAugObservation,preprocess_observation
from openpi.training.data_loader import transform_dataset
from openpi import transforms
from openpi.training import checkpoints
from memory_management.count_condition import count_data_config
cfg=configs.get_config('mme_vla_suite');cfg=dataclasses.replace(cfg,model=dataclasses.replace(cfg.model,history_config=(CK.parent/'history_config.txt').read_text(),use_history=True),data=dataclasses.replace(cfg.data,assets=configs.AssetsConfig(assets_dir=str(DATA/'assets'),asset_id='robomme')))
dc=cfg.data.create(cfg.assets_dirs,cfg.model);norm=checkpoints.load_norm_stats(CK/'assets',dc.asset_id);dc=dataclasses.replace(dc,norm_stats=norm);ds=RoboMMEDataset(str(DATA),dc,get_history_config(cfg.model.history_config),20);raw=ds[163-30]
class Rows:
 def __len__(self):return 3
 def __getitem__(self,i):return {**raw,'count_k':np.int32(i+1),'decision_active':np.bool_(i!=2)}
rows=Rows();newdc=count_data_config(dc);tx=transform_dataset(rows,newdc);sample=tx[0];checks={}
assert sample['count_k']==1 and sample['decision_active'];checks['training_repack_preserves_labels']=True
plain=transform_dataset(ds,dc)[163-30]
for k in plain:
 a,b=jax.tree.leaves(plain[k]),jax.tree.leaves(sample[k]);assert all(np.array_equal(x,y) for x,y in zip(a,b)),k
checks['default_training_tensors_unchanged']=True
# Exercise actual server input validation, history preparation, transforms, batching, and output transforms.
# The vision/history buffer and sampler are fixed tensor fixtures; learned forward is separately GPU tested.
p=object.__new__(MME_VLA_Policy);p._model=types.SimpleNamespace(count_condition=object());p.config=get_history_config(cfg.model.history_config);p.state_norm_stats=norm['state'];p.use_quantiles=dc.use_quantile_norm;p.step_idx=163;p._rng=jax.random.key(7);p._sample_kwargs={}
stat=norm['state'];state_raw=(raw['static_state_emb']+1)*.5*(stat.q99-stat.q01+1e-6)+stat.q01 if dc.use_quantile_norm else raw['static_state_emb']*(stat.std+1e-6)+stat.mean
p.mem_buffer=types.SimpleNamespace(_history_feats=[0],default_history_feats_gather_fn=None,prepare_frame_sampling=lambda *a:(raw['static_image_emb'],raw['static_pos_emb'],state_raw,raw['static_mask']))
p._input_transform=transforms.compose([*dc.data_transforms.inputs,transforms.Normalize(norm,use_quantiles=dc.use_quantile_norm),*dc.model_transforms.inputs]);p._output_transform=transforms.compose([*dc.model_transforms.outputs,transforms.Unnormalize(norm,use_quantiles=dc.use_quantile_norm),*dc.data_transforms.outputs])
observed=[]
def sampler(rng,obs,**kw):observed.append(obs);return jnp.zeros((1,20,32))
p._sample_actions=sampler
request={'observation/image':raw['image'],'observation/wrist_image':raw['wrist_image'],'observation/state':raw['state'],'prompt':raw['prompt'],'count_k':1,'decision_active':True}
a=p.infer(request);b=p.infer({**request,'count_k':2});assert int(observed[0].count_k[0])==1 and int(observed[1].count_k[0])==2
for x,y in zip(jax.tree.leaves(observed[0].replace(count_k=None)),jax.tree.leaves(observed[1].replace(count_k=None))):assert np.array_equal(x,y)
checks['server_k_only_changes_count_leaf']=True
for train in [False,True]:
 pp=preprocess_observation(jax.random.key(4),observed[0],train=train);assert int(pp.count_k[0])==1 and bool(pp.decision_active[0])
checks['preprocess_preserves_count_and_gate']=True
batch=jax.tree.map(lambda x:jnp.asarray(x)[None],sample);training_obs=HistAugObservation.from_dict(batch);diffs={}
for name in training_obs.__dataclass_fields__:
 x,y=getattr(training_obs,name),getattr(observed[0],name)
 if x is None or y is None:assert x is y;continue
 leaves=list(zip(jax.tree.leaves(x),jax.tree.leaves(y)));diffs[name]=max([float(np.max(abs(np.asarray(a,float)-np.asarray(b,float)))) for a,b in leaves] or [0.])
 assert diffs[name]<1e-5,(name,diffs[name])
checks['training_server_observation_parity']=True
for extra in [{'count_k':1.5},{'count_k':-1},{'count_k':11},{'decision_active':1}]:
 try:p.infer({**request,**extra})
 except ValueError:pass
 else:raise AssertionError(extra)
for missing in ['count_k','decision_active']:
 req={k:v for k,v in request.items() if k!=missing}
 try:p.infer(req)
 except ValueError:pass
 else:raise AssertionError(missing)
checks['server_invalid_missing_count_rejected']=True
assert a['count_audit_normalized_first4']==np.zeros((4,8)).tolist();checks['server_first4_pre_unnormalization_audit']=True
(OUT/'input_accept.json').write_text(json.dumps({'checks':checks,'train_server_max_abs_by_field':diffs,'scope':'real training transforms and real policy.infer boundary with fixed history/sampler fixtures; GPU forward validated separately'},indent=2));print('INPUT_ACCEPT_COMPLETE',checks,flush=True)
