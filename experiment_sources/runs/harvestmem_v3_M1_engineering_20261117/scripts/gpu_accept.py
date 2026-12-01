"""M1 no-update model acceptance. No optimizer exists in this script."""
import os,time,json,dataclasses,inspect,textwrap,types,hashlib
from pathlib import Path
import numpy as np
import jax,jax.numpy as jnp
from flax import nnx
from mme_vla_suite.training import config as configs
from mme_vla_suite.training.dataset import RoboMMEDataset
from mme_vla_suite.models.config.utils import get_history_config
from mme_vla_suite.models.integration.history_observation import HistAugObservation
from mme_vla_suite.models.integration import history_pi0
from openpi.training import checkpoints
from openpi.models import model as model_lib
from openpi.shared import nnx_utils
from openpi import transforms
from openpi.training.data_loader import transform_dataset
from memory_management.count_condition import install_count_condition,l1_trainable_filter
from memory_management.count_decision import validate_count_inputs
ROOT=Path('/media/fulei/fuleivla/ecm_vla');OUT=ROOT/'runs/harvestmem_v3_M1_engineering_20261117';V=ROOT.parent/'acm_vla/vendor/robomme_policy_learning';CK=V/'runs/harvestmem_v3_S2_20261111/k0/ckpt/mme_vla_suite/k0/11999';DATA=ROOT/'data/harvestmem_v3_dataset_20261110'
R={'optimizer_updates':0,'checkpoint':str(CK),'devices':list(map(str,jax.devices())),'module':history_pi0.__file__,'checks':{},'timings':{},'points':[]}
def save(): (OUT/'gpu_accept.json').write_text(json.dumps(R,indent=2));print('CHECKPOINT',list(R['checks']),flush=True)
def host(x):return jax.tree.map(lambda a:np.asarray(a) if hasattr(a,'shape') else a,x)
def equal(name,a,b):
 la,ta=jax.tree.flatten(host(a));lb,tb=jax.tree.flatten(host(b));ok=ta==tb and all(np.array_equal(x,y) for x,y in zip(la,lb));diff=max([float(np.max(np.abs(np.asarray(x,float)-np.asarray(y,float)))) for x,y in zip(la,lb) if np.asarray(x).size] or [0.]);R['checks'][name]={'exact':bool(ok),'max_abs':diff};save();assert ok,(name,diff)
def timed(name,fn,*a,**kw):
 t=time.monotonic();r=fn(*a,**kw);jax.block_until_ready(r);R['timings'][name]=time.monotonic()-t;print('TIMING',name,R['timings'][name],flush=True);return r

def prefix_method(self,obs):
 obs=history_pi0.preprocess_observation(None,obs,train=False)
 tok,mask,ar,_,_=self.embed_prefix(obs);attn=history_pi0.make_attn_mask(mask,ar);pos=jnp.cumsum(mask,axis=1)-1
 _,cache=self.PaliGemma.llm([tok,None],mask=attn,positions=pos)
 return cache

def base_hash(model):
 d=nnx.state(model,nnx.Param).to_pure_dict();d.pop('count_condition',None);h=hashlib.sha256();count=0
 for path,x in jax.tree_util.tree_flatten_with_path(d)[0]:
  a=np.asarray(x);h.update(str(path).encode());h.update(a.tobytes());count+=a.size
 return {'sha256':h.hexdigest(),'parameters':count}

cfg=configs.get_config('mme_vla_suite');cfg=dataclasses.replace(cfg,model=dataclasses.replace(cfg.model,history_config=(CK.parent/'history_config.txt').read_text(),use_history=True),data=dataclasses.replace(cfg.data,assets=configs.AssetsConfig(assets_dir=str(DATA/'assets'),asset_id='robomme')))
dc=cfg.data.create(cfg.assets_dirs,cfg.model);norm=checkpoints.load_norm_stats(CK/'assets',dc.asset_id);dc=dataclasses.replace(dc,norm_stats=norm)
ds=RoboMMEDataset(str(DATA),dc,get_history_config(cfg.model.history_config),20);tx=transform_dataset(ds,dc)
output=transforms.compose([*dc.model_transforms.outputs,transforms.Unnormalize(norm,use_quantiles=dc.use_quantile_norm),*dc.data_transforms.outputs])
points=[(30,'start',0,False),(85,'approach',0,False),(116,'carry',0,False),(154,'release',0,False),(163,'continue',1,True),(296,'stop',2,True)]
raws=[];samples=[]
for t,phase,k,active in points:
 raw=ds[t-30];sample=tx[t-30];raws.append(raw);samples.append(sample)
 recovered=output({'state':sample['state'].copy(),'actions':sample['actions'].copy()})['actions'];assert np.max(abs(recovered-raw['actions']))<1e-6
 R['points'].append({'t':t,'phase':phase,'k':k,'active':active,'valid_history_tokens':int(raw['static_mask'].sum()),'normalization_roundtrip_max':float(np.max(abs(recovered-raw['actions'])))})
batch=jax.tree.map(lambda *xs:jnp.asarray(np.stack(xs)),*samples);obs=HistAugObservation.from_dict(batch);actions=batch['actions'];rng=jax.random.key(41);noise=jnp.repeat(jax.random.normal(jax.random.key(7),(1,20,32)),len(points),0)
R['normalization_quantiles']=dc.use_quantile_norm;R['contract']={'frames':32,'temporal':'absolute','action':'delta_joint','horizon':20,'execute_max':16,'discrete_state':cfg.model.discrete_state_input};save()
model=timed('load_model',cfg.model.load,model_lib.restore_params(CK/'params',dtype=jnp.bfloat16));model.eval()
R['parameter_shapes']={str(p):list(x.shape) for p,x in jax.tree_util.tree_flatten_with_path(nnx.state(model,nnx.Param).to_pure_dict())[0] if ('norm' in str(p) and '_1' in str(p)) or ('lora' in str(p))};R['base_before']=base_hash(model);print('MODEL_LOADED',flush=True)
sample=nnx_utils.module_jit(model.sample_actions);loss=nnx_utils.module_jit(model.compute_loss,static_argnames=('train',));prefix=nnx_utils.module_jit(types.MethodType(prefix_method,model))
pred0=host(timed('base_infer_compile',sample,rng,obs,noise=noise));loss0={str(mode):host(timed('base_loss_'+str(mode),loss,rng,obs,actions,train=mode)) for mode in [False,True]};cache0=host(timed('base_prefix_cache',prefix,obs))
# Baseline tensors saved before adapter installation.
np.savez(OUT/'base_tensors.npz',prediction=pred0,noise=np.asarray(noise),actions=np.asarray(actions))
install_count_condition(model);k,active=validate_count_inputs(np.array([p[2] for p in points]),np.array([p[3] for p in points]));conditioned=obs.replace(count_k=jnp.asarray(k),decision_active=jnp.asarray(active))
params=nnx.state(model,l1_trainable_filter()).to_pure_dict();R['l1_parameters']=sum(x.size for x in jax.tree.leaves(params));assert R['l1_parameters']>0 and set(params)=={'count_condition'}
sample=nnx_utils.module_jit(model.sample_actions);loss=nnx_utils.module_jit(model.compute_loss,static_argnames=('train',));prefix=nnx_utils.module_jit(types.MethodType(prefix_method,model))
predz=host(timed('zero_infer_compile',sample,rng,conditioned,noise=noise));equal('zero_all_actions',pred0,predz)
for mode in [False,True]:equal('zero_loss_'+str(mode),loss0[str(mode)],timed('zero_loss_'+str(mode),loss,rng,conditioned,actions,train=mode))
equal('zero_prefix_kv',cache0,prefix(conditioned))
# Independent count variations under zero output must also remain exactly identical.
changed=conditioned.replace(count_k=jnp.array([10,4,6,9,2,1],jnp.int32),decision_active=jnp.ones(len(points),bool));equal('zero_any_count',pred0,sample(rng,changed,noise=noise))
physical=[]
for i,(p,raw) in enumerate(zip(points,raws)):
 a=output({'state':np.asarray(obs.state[i]).copy(),'actions':pred0[i].copy()})['actions'];b=output({'state':np.asarray(obs.state[i]).copy(),'actions':predz[i].copy()})['actions'];assert np.array_equal(a,b)
 R['points'][i].update(normalized_first4=predz[i,:4,:8].tolist(),absolute_first4=b[:4,:8].tolist());physical.append(a)
np.savez(OUT/'paired_actions.npz',times=np.array([p[0] for p in points]),baseline=np.asarray(physical),zero=np.asarray(physical),normalized_baseline=pred0,normalized_zero=predz)
save()
# Full training loss gradient, only adapter params are differentiable. No optimizer and no update.
one=jax.tree.map(lambda x:x[4:5] if x is not None else None,conditioned);act=actions[4:5]
def loss_fn(m,key,o,a):return m.compute_loss(key,o,a,train=True)[0].mean()
@nnx.jit
def grad_fn(m,key,o,a):return nnx.value_and_grad(loss_fn,argnums=nnx.DiffState(0,l1_trainable_filter()))(m,key,o,a)
v,g=timed('l1_forward_backward_compile_b1',grad_fn,model,rng,one,act)
for i in range(3):v,g=timed('l1_forward_backward_b1_'+str(i),grad_fn,model,rng,one,act)
gp=g.to_pure_dict();gn={str(path):float(jnp.linalg.norm(x)) for path,x in jax.tree_util.tree_flatten_with_path(gp)[0]};R['gradient_norms_zero']=gn;assert all(np.isfinite(list(gn.values())));assert any(v>0 for p,v in gn.items() if "output" in p);assert all(v==0 for p,v in gn.items() if 'output' not in p);save()
# Explicit temporary nonzero probe, never saved as a trained checkpoint. Tests signal connectivity and gate.
original_output=model.count_condition.output.kernel.value.copy();model.count_condition.output.kernel.value=jax.random.normal(jax.random.key(101),original_output.shape)*.01
# module_jit captures a frozen parameter snapshot: rebuild after deliberate probe assignment.
sample=nnx_utils.module_jit(model.sample_actions);prefix=nnx_utils.module_jit(types.MethodType(prefix_method,model))
nonzero=host(timed('synthetic_nonzero_infer',sample,rng,changed,noise=noise));off=changed.replace(decision_active=jnp.zeros(len(points),bool));equal('nonzero_gate_off_actions',pred0,sample(rng,off,noise=noise));equal('nonzero_prefix_kv',cache0,prefix(changed))
R['synthetic_count_action_first4_max']=float(np.max(np.abs(nonzero[:,:4,:8]-pred0[:,:4,:8])))
# k-only intervention with same active gate, observations/noise, including decision front four.
a=conditioned.replace(decision_active=jnp.ones(len(points),bool));nonzero_a=host(sample(rng,a,noise=noise));R['synthetic_k_intervention_first4_max']=float(np.max(np.abs(nonzero_a[:,:4,:8]-nonzero[:,:4,:8])));assert R['synthetic_k_intervention_first4_max']>0
v,g=grad_fn(model,rng,one,act);gp=g.to_pure_dict();R['gradient_norms_synthetic']={str(p):float(jnp.linalg.norm(x)) for p,x in jax.tree_util.tree_flatten_with_path(gp)[0]};assert all(v>0 for v in R['gradient_norms_synthetic'].values())
# All ten suffix times receive the exact same learned residual (float addition rounding allowed).
embed=nnx_utils.module_jit(model.embed_suffix);errs=[]
for t in np.linspace(1,.1,10):
 ca=embed(one,noise[4:5],jnp.array([t]))[-1];cb=embed(one.replace(decision_active=jnp.zeros(1,bool)),noise[4:5],jnp.array([t]))[-1];res=model.count_condition(one.count_k,one.decision_active);errs.append(float(jnp.max(abs(ca-cb-res))))
R['ten_denoise_steps_residual_add_rounding_max']=max(errs);assert max(errs)<2e-6
model.count_condition.output.kernel.value=original_output;sample=nnx_utils.module_jit(model.sample_actions);equal('restored_zero_actions',pred0,sample(rng,conditioned,noise=noise));R['base_after']=base_hash(model);assert R['base_before']==R['base_after']
# No-update per-device batch four timing for a future four-A100 global batch sixteen budget.
b4=jax.tree.map(lambda x:jnp.repeat(x,4,axis=0) if x is not None else None,one);a4=jnp.repeat(act,4,axis=0)
for i in range(4):timed('l1_forward_backward_b4_'+str(i),grad_fn,model,rng,b4,a4)
R['base_after_timing']=base_hash(model);assert R['base_before']==R['base_after_timing']
R['completed']=True;save();print('GPU_ACCEPT_COMPLETE',flush=True)
