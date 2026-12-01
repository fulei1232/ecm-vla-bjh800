import argparse
import pickle
import time
from model_io import *
import optax
from jax.sharding import Mesh, NamedSharding, PartitionSpec as P
from openpi.shared import nnx_utils
from openpi.training.optimizer import AdamW, CosineDecaySchedule
from mme_vla_suite.models.integration.history_observation import HistAugObservation

parser = argparse.ArgumentParser()
parser.add_argument('--mode', choices=['number','marker'], required=True)
parser.add_argument('--smoke', action='store_true')
args = parser.parse_args()
spec = json.loads((RUN/'protocol.json').read_text())
suffix = '_smoke' if args.smoke else ''
name = args.mode+suffix
bank_path = RUN/'samples'/f'{name}.pkl'
audit = json.loads(bank_path.with_suffix('.json').read_text())
assert sha(bank_path) == audit['sha256']
with bank_path.open('rb') as f:
    bank = pickle.load(f)
samples, records = bank['samples'], bank['records']
assert {r['geometry_seed'] for r in records}.isdisjoint({r['geometry_seed'] for r in spec['evaluation']+spec['probe']})
groups = sorted({(r['layout'],r['number']) for r in records})
if not args.smoke:
    assert len(groups) == sum(spec['slots']), 'No training target may silently disappear'
pools = {g:{initial:np.asarray([i for i,r in enumerate(records)
    if (r['layout'],r['number'])==g and r['initial']==initial]) for initial in (True,False)} for g in groups}
assert all(len(ids)>0 for p in pools.values() for ids in p.values())
def indices_for(step):
    rng = np.random.default_rng([spec['train_seed'],step])
    # Equal target probability; four initial reach samples in every 16-sample update.
    chosen = [groups[(step*16+j)%len(groups)] for j in range(16)]
    return [int(rng.choice(pools[g][j<4])) for j,g in enumerate(chosen)]
def batch_for(indices):
    batch = jax.tree.map(lambda *v:np.stack(v), *[samples[i] for i in indices])
    valid = np.asarray([[t<records[i]['valid'] for t in range(20)] for i in indices], np.float32)
    return batch, valid

model, policy, output = build_policy()
model.eval()
first, valid0 = batch_for(indices_for(0))
obs0 = HistAugObservation.from_dict(jax.tree.map(lambda v:jnp.asarray(v[:1]), first))
loss0 = nnx_utils.module_jit(model.compute_loss, static_argnames=('train',))
reference = np.asarray(loss0(jax.random.key(991), obs0, jnp.asarray(first['actions'][:1]), train=False)[0])
expose_loss_components(model)
loss1 = nnx_utils.module_jit(model.compute_loss, static_argnames=('train',))
assert np.allclose(np.asarray(loss1(jax.random.key(991), obs0, jnp.asarray(first['actions'][:1]), train=False)[0]).mean(-1),reference,rtol=1e-6,atol=1e-8)
del policy, loss0, loss1
model.train()
graph, selected, frozen = nnx.split(model, train_filter(), ...)
named = leaves(selected)
assert any('/attn/' in k or 'q_einsum_1' in k for k in named), list(named)
assert any('mlp_1' in k for k in named), list(named)
assert all(not k.startswith(('PaliGemma/img/','mem_encoder/')) for k in named)
write_json(RUN/'logs'/f'{name}_trainable.json',dict(parameters=sum(v.size for v in named.values()),
    leaves={k:list(v.shape) for k,v in named.items()}, frozen_leaves=len(jax.tree.leaves(frozen))))
dtypes = jax.tree.map(lambda v:v.dtype, selected)
params = jax.tree.map(lambda v:v.astype(jnp.float32), selected)
def cast(master):
    return jax.tree.map(lambda v,d:v.astype(d), master,dtypes)
del model, selected, named
total = 2 if args.smoke else spec['updates']
schedule = CosineDecaySchedule(warmup_steps=spec['warmup_steps'], peak_lr=spec['peak_lr'],
    decay_steps=spec['updates'], decay_lr=spec['peak_lr']*.1).create()
optimizer = AdamW().create(schedule)
optstate = optimizer.init(params)
mesh = Mesh(np.asarray(jax.devices()), ('batch',))
rep, shard = NamedSharding(mesh,P()), NamedSharding(mesh,P('batch'))
params, frozen, optstate = [jax.device_put(v,rep) for v in (params,frozen,optstate)]
def step(params, frozen, optstate, key, obs, actions, valid):
    def loss_fn(master):
        m = nnx.merge(graph,cast(master),frozen)
        errors = m.compute_loss(key,obs,actions,train=True)[0]
        weights = valid[:,:,None]*(jnp.arange(actions.shape[-1])<8)[None,None,:]
        return ((errors*weights).sum((1,2))/weights.sum((1,2))).mean()
    loss, grad = jax.value_and_grad(loss_fn)(params)
    updates, optstate = optimizer.update(grad,optstate,params)
    return optax.apply_updates(params,updates),optstate,dict(loss=loss,gradient_norm=optax.global_norm(grad))
compiled = jax.jit(step,donate_argnums=(0,2),in_shardings=(rep,rep,rep,rep,shard,shard,shard),out_shardings=(rep,rep,rep))
log, orders = [], []
start, begin = time.monotonic(), 0
resume = RUN/'checkpoints'/f'{name}_resume.pkl'
if resume.exists():
    with resume.open('rb') as f:
        saved = pickle.load(f)
    assert saved['bank_sha256']==audit['sha256']
    params, optstate = [jax.device_put(saved[k],rep) for k in ('params','optstate')]
    begin, log, orders = saved['completed'], saved['log'], saved['orders']
for i in range(begin,total):
    indices = indices_for(i)
    orders.append(indices)
    batch, valid = batch_for(indices)
    batch = jax.device_put(batch,shard)
    params, optstate, metrics = compiled(params,frozen,optstate,
        jax.device_put(jax.random.fold_in(jax.random.key(42),i),rep),
        HistAugObservation.from_dict(batch), batch['actions'], jax.device_put(valid,shard))
    jax.block_until_ready(metrics)
    metrics = {k:float(v) for k,v in metrics.items()}
    assert np.isfinite(list(metrics.values())).all() and metrics['gradient_norm']>0
    log.append(dict(step=i+1,elapsed_s=time.monotonic()-start,**metrics))
    if i==begin or (i+1)%50==0:
        print('STEP',name,log[-1],flush=True)
        write_json(RUN/'logs'/f'{name}_progress.json',dict(completed=i+1,total=total,latest=log[-1]))
    if (i+1)%500==0 and i+1<total:
        with resume.with_suffix('.tmp').open('wb') as f:
            pickle.dump(dict(params=jax.device_get(params),optstate=jax.device_get(optstate),completed=i+1,
                log=log,orders=orders,bank_sha256=audit['sha256']),f,protocol=5)
        resume.with_suffix('.tmp').replace(resume)
checkpoint = RUN/'checkpoints'/f'{name}.npz'
save_weights(checkpoint,params)
deployed = nnx.merge(graph,cast(params),frozen)
load_weights(deployed,checkpoint)
assert all(np.array_equal(np.asarray(a),np.asarray(b)) for a,b in zip(
    jax.tree.leaves(nnx.state(deployed,train_filter())),jax.tree.leaves(cast(params))))
write_json(RUN/'checkpoints'/f'{name}.json',dict(mode=args.mode,updates=total,checkpoint_sha256=sha(checkpoint),
    bank_sha256=audit['sha256'],order_sha256=hashlib.sha256(np.asarray(orders,dtype='<i4').tobytes()).hexdigest(),
    base_checkpoint=str(CHECKPOINT),loss_components_equivalent=True,round_trip=True,log=log))
print('TRAIN_COMPLETE',name,flush=True)
