"""Frozen-backbone paired fitting, with independent pre-registered diagnostic arms."""
import os
os.environ.setdefault('XLA_PYTHON_CLIENT_MEM_FRACTION','.75')
import argparse
import time
from model_io import *
import jax
import jax.numpy as jnp
from flax import nnx
import optax
from jax.sharding import Mesh,NamedSharding,PartitionSpec as P
from openpi.models import model as model_lib
from openpi.shared import nnx_utils
from openpi.training.optimizer import AdamW,CosineDecaySchedule
from mme_vla_suite.models.integration.history_observation import HistAugObservation
from memory_management.count_condition import install_count_condition,l1_trainable_filter

p=argparse.ArgumentParser();p.add_argument('--stage',required=True);args=p.parse_args()
spec=json.loads((RUN/'protocol.json').read_text())
arm=next(s for s in spec['stages'] if s['name']==args.stage)
assert not (RUN/'results'/f"{args.stage}_training.json").exists()
for previous in spec['stages'][:spec['stages'].index(arm)]:
    assert not json.loads((RUN/'results'/f"{previous['name']}_train_metrics.json").read_text())['passed']
assert len(jax.devices())==spec['devices']
cfg,output,rows,samples=samples_for('train')
values=jax.tree.map(lambda *v:np.stack(v),*samples)
assert len(samples)==16
model=cfg.model.load(model_lib.restore_params(CHECKPOINT/'params',dtype=jnp.bfloat16))
before=base_hash(model)
assert before['sha256']=='4ce4e8a80df1897d8257e510a03d3d4b9dad9237e3b5091c46728695d4ccf20c'
install_count_condition(model,seed=spec['seed']);load_adapter(model,Path(spec['initial_checkpoint']));model.eval()
obs0=HistAugObservation.from_dict(jax.tree.map(lambda v:jnp.asarray(v[:4]),values))
noise=jnp.repeat(jax.random.normal(jax.random.key(7),(1,20,32)),4,0)
off=dataclasses.replace(obs0,decision_active=jnp.zeros(4,bool))
original_sample=nnx_utils.module_jit(model.sample_actions)
original_off=np.asarray(original_sample(jax.random.key(7),off,noise=noise))
if arm['position']=='action_tokens':inject_at_tokens(model)
sample=nnx_utils.module_jit(model.sample_actions)
assert np.array_equal(original_off,np.asarray(sample(jax.random.key(7),off,noise=noise)))
if args.stage=='paired400':
    zero_mae=predictions(model,samples,rows,output,spec['seeds'],'zero_train')
    write_json(RUN/'results/zero_train_fit.json',dict(MAE8=zero_mae))
original_loss=nnx_utils.module_jit(model.compute_loss,static_argnames=('train',))
reference_loss=np.asarray(original_loss(jax.random.key(999),obs0,jnp.asarray(values['actions'][:4]),train=False)[0])
expose_loss_components(model)
component_loss=nnx_utils.module_jit(model.compute_loss,static_argnames=('train',))
components=component_loss(jax.random.key(999),obs0,jnp.asarray(values['actions'][:4]),train=False)[0]
assert np.allclose(np.asarray(components.mean(-1)),reference_loss,rtol=1e-6,atol=1e-8)
model.train()
graph,params,frozen=nnx.split(model,l1_trainable_filter(),...)
assert sum(x.size for x in jax.tree.leaves(params))==69024
save_adapter(RUN/'checkpoints'/f'{args.stage}_step000.npz',params)
del model
schedule=CosineDecaySchedule(warmup_steps=20,peak_lr=arm['peak_lr'],decay_steps=arm['steps'],decay_lr=arm['peak_lr']*.1).create()
optimizer=AdamW().create(schedule);optstate=optimizer.init(params)
mesh=Mesh(np.asarray(jax.devices()),('batch',));rep=NamedSharding(mesh,P());shard=NamedSharding(mesh,P('batch'))
params,frozen,optstate=[jax.device_put(v,rep) for v in [params,frozen,optstate]]
batch=jax.device_put(values,shard);obs=HistAugObservation.from_dict(batch);actions=batch['actions']
def step(params,frozen,optstate,key,obs,actions):
    m=nnx.merge(graph,params,frozen)
    def loss_fn(m):
        errors=m.compute_loss(key,obs,actions,train=True)[0]
        dims=jnp.arange(actions.shape[-1]);times=jnp.arange(actions.shape[-2])
        joint_weights=(dims<8)[None,:]*jnp.where((obs.count_k==10)[:,None]&(dims==4)[None,:],8.,1.)
        weights=joint_weights[:,None,:]*jnp.where(times<16,1.,.25)[None,:,None]
        return ((errors*weights).sum((1,2))/weights.sum((1,2))).mean()
    loss,grad=nnx.value_and_grad(loss_fn,argnums=nnx.DiffState(0,l1_trainable_filter()))(m)
    updates,optstate=optimizer.update(grad,optstate,params)
    return optax.apply_updates(params,updates),optstate,dict(loss=loss,gradient_norm=optax.global_norm(grad),update_norm=optax.global_norm(updates))
compiled=jax.jit(step,in_shardings=(rep,rep,rep,rep,shard,shard),out_shardings=(rep,rep,rep))
log=[];start=time.monotonic()
for i in range(arm['steps']):
    key=jax.device_put(jax.random.fold_in(jax.random.key(spec['seed']),i),rep)
    params,optstate,metrics=compiled(params,frozen,optstate,key,obs,actions)
    jax.block_until_ready(metrics);metrics={k:float(v) for k,v in metrics.items()}
    assert all(np.isfinite(list(metrics.values())))
    metrics.update(step=i+1,lr=float(schedule(i)),elapsed_s=time.monotonic()-start);log.append(metrics)
    if i==0 or (i+1)%50==0:
        print('STEP',args.stage,json.dumps(metrics),flush=True)
        write_json(RUN/'logs'/f'{args.stage}_progress.json',log)
    if (i+1)%400==0:save_adapter(RUN/'checkpoints'/f'{args.stage}_step{i+1:04d}.npz',params)
model=nnx.merge(graph,params,frozen);model.eval()
after=base_hash(model);assert before==after
off_sample=nnx_utils.module_jit(model.sample_actions)
assert np.array_equal(original_off,np.asarray(off_sample(jax.random.key(7),off,noise=noise)))
mae=predictions(model,samples,rows,output,spec['seeds'],args.stage+'_train')
residual=np.asarray(model.count_condition(jnp.asarray([9,10]),jnp.ones(2,bool)))
for item in json.loads((RUN/'protected.json').read_text()):assert sha(item['path'])==item['sha256']
write_json(RUN/'results'/f'{args.stage}_training.json',dict(arm=arm,updates=len(log),train_ids=[r['id'] for r in rows],
    base_before=before,base_after=after,gate_off_exact=True,loss_component_equivalence=True,initial_checkpoint=spec['initial_checkpoint'],MAE8=mae,residual_norms=np.linalg.norm(residual,axis=1).tolist(),
    residual_difference_norm=float(np.linalg.norm(residual[1]-residual[0])),protocol_sha256=sha(RUN/'protocol.json'),log=log))
print('TRAIN_COMPLETE',args.stage,'MAE8',mae,flush=True)
