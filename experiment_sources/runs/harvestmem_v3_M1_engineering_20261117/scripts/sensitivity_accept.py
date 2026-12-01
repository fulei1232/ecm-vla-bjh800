"""Temporary synthetic nonzero branch: decision k=1 vs k=2 signal test, no learning."""
import dataclasses,json
from pathlib import Path
import numpy as np,jax,jax.numpy as jnp
from flax import nnx
from mme_vla_suite.training import config as configs
from mme_vla_suite.training.dataset import RoboMMEDataset
from mme_vla_suite.models.config.utils import get_history_config
from mme_vla_suite.models.integration.history_observation import HistAugObservation
from openpi.training.data_loader import transform_dataset
from openpi.training import checkpoints
from openpi.models import model as model_lib
from openpi import transforms
from openpi.shared import nnx_utils
from memory_management.count_condition import install_count_condition,count_data_config
ROOT=Path('/media/fulei/fuleivla/ecm_vla');OUT=ROOT/'runs/harvestmem_v3_M1_engineering_20261117';V=ROOT.parent/'acm_vla/vendor/robomme_policy_learning';CK=V/'runs/harvestmem_v3_S2_20261111/k0/ckpt/mme_vla_suite/k0/11999';DATA=ROOT/'data/harvestmem_v3_dataset_20261110'
cfg=configs.get_config('mme_vla_suite');cfg=dataclasses.replace(cfg,model=dataclasses.replace(cfg.model,history_config=(CK.parent/'history_config.txt').read_text(),use_history=True),data=dataclasses.replace(cfg.data,assets=configs.AssetsConfig(assets_dir=str(DATA/'assets'),asset_id='robomme')))
dc=cfg.data.create(cfg.assets_dirs,cfg.model);dc=dataclasses.replace(dc,norm_stats=checkpoints.load_norm_stats(CK/'assets',dc.asset_id));ds=RoboMMEDataset(str(DATA),dc,get_history_config(cfg.model.history_config),20)
class Rows:
 def __len__(self):return 4
 def __getitem__(self,i):return {**ds[[163,163,296,296][i]-30],'count_k':np.int32([1,2,1,2][i]),'decision_active':np.bool_(True)}
tx=transform_dataset(Rows(),count_data_config(dc));batch=jax.tree.map(lambda *xs:jnp.asarray(np.stack(xs)),*[tx[i] for i in range(4)]);obs=HistAugObservation.from_dict(batch)
model=cfg.model.load(model_lib.restore_params(CK/'params',dtype=jnp.bfloat16));model.eval();install_count_condition(model);model.count_condition.output.kernel.value=jax.random.normal(jax.random.key(101),model.count_condition.output.kernel.value.shape)*.01
sample=nnx_utils.module_jit(model.sample_actions);noise=jnp.repeat(jax.random.normal(jax.random.key(7),(1,20,32)),4,0);pred=np.asarray(sample(jax.random.key(41),obs,noise=noise));output=transforms.compose([*dc.model_transforms.outputs,transforms.Unnormalize(dc.norm_stats,use_quantiles=dc.use_quantile_norm),*dc.data_transforms.outputs]);physical=np.stack([output({'state':np.asarray(obs.state[i]).copy(),'actions':pred[i].copy()})['actions'] for i in range(4)])
result={'optimizer_updates':0,'kind':'temporary random output weights, connectivity only, no semantic continue/stop claim','cases':[]}
for a,b,t in [(0,1,163),(2,3,296)]:
 d=float(np.max(abs(physical[a,:4]-physical[b,:4])));assert d>0;result['cases'].append({'t':t,'N':2,'k_pair':[1,2],'normalized_first4_max_abs':float(np.max(abs(pred[a,:4,:8]-pred[b,:4,:8]))),'absolute_first4_max_abs':d})
np.savez(OUT/'synthetic_decision_actions.npz',times=np.array([163,163,296,296]),k=np.array([1,2,1,2]),normalized=pred,actions=physical)
(OUT/'sensitivity_accept.json').write_text(json.dumps(result,indent=2));print('SENSITIVITY_ACCEPT',result,flush=True)
