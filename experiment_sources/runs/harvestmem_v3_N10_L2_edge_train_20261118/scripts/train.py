import argparse,pickle,time
from model_io import *
import l2
import jax,jax.numpy as jnp,optax
from flax import nnx
from jax.sharding import Mesh,NamedSharding,PartitionSpec as P
from openpi.models import model as model_lib
from openpi.shared import nnx_utils
from openpi.training.optimizer import AdamW,CosineDecaySchedule
from mme_vla_suite.models.integration.history_observation import HistAugObservation
from memory_management.count_condition import install_count_condition,l1_trainable_filter

p=argparse.ArgumentParser();p.add_argument('--arm',choices=['control','edge'],required=True);p.add_argument('--total',type=int,choices=[400],required=True);args=p.parse_args()
spec=json.loads((RUN/'protocol.json').read_text());stage=next(s for s in spec['stages'] if s['total']==args.total)
name=f'{args.arm}_{args.total}';assert not (RUN/'results'/f'{name}_training.json').exists()
bankpath=RUN/'samples/bank.pkl';audit=json.loads((RUN/'samples/audit.json').read_text());assert sha(bankpath)==audit['sha256']
bank=pickle.loads(bankpath.read_bytes());samples=bank['samples'];records=bank['records']
initial=Path(spec['initial_checkpoint']) if args.total==400 else RUN/'checkpoints'/f'{args.arm}_400.npz'
assert len(jax.devices())==4
cfg,dc,ds,output=data_contract();model=cfg.model.load(model_lib.restore_params(CHECKPOINT/'params',dtype=jnp.bfloat16))
before=base_hash(model);assert before['sha256']==spec['base_hash']
model.eval();bare=nnx.merge(*nnx.split(model));original=nnx_utils.module_jit(bare.sample_actions)
install_count_condition(model,seed=42);l2.load(model,initial);model.eval()
initial_base=base_hash(model)
def batch_for(indices):return jax.tree.map(lambda *v:np.stack(v),*[samples[i] for i in indices])
first=batch_for(bank['continues']+bank['short'])
obs0=HistAugObservation.from_dict(jax.tree.map(lambda v:jnp.asarray(v[:4]),first))
off=dataclasses.replace(obs0,decision_active=jnp.zeros(4,bool));noise=jnp.repeat(jax.random.normal(jax.random.key(7),(1,20,32)),4,0)
sample=nnx_utils.module_jit(model.sample_actions)
def predict(fn,obs):return np.asarray(fn(jax.random.key(7),obs,noise=noise))
original_off=predict(sample,off)
original_on=predict(sample,obs0)
assert np.array_equal(predict(original,off),np.asarray(l2.routed(sample,original,jax.random.key(7),off,noise=noise)))
assert all(bool(v['decision_active']) for v in samples)
loss0=nnx_utils.module_jit(model.compute_loss,static_argnames=('train',))
reference=np.asarray(loss0(jax.random.key(999),obs0,jnp.asarray(first['actions'][:4]),train=False)[0])
expose_loss_components(model);loss1=nnx_utils.module_jit(model.compute_loss,static_argnames=('train',))
assert np.allclose(np.asarray(loss1(jax.random.key(999),obs0,jnp.asarray(first['actions'][:4]),train=False)[0]).mean(-1),reference,rtol=1e-6,atol=1e-8)
model.train();graph,initial_params,frozen=nnx.split(model,l2.train_filter(),...)
l2.validate(initial_params)
dtypes=jax.tree.map(lambda x:x.dtype,initial_params)
params=jax.tree.map(lambda x:x.astype(jnp.float32),initial_params)
def model_params(master):return jax.tree.map(lambda x,d:x.astype(d),master,dtypes)
start_model=nnx.merge(graph,model_params(params),frozen);start_model.eval()
assert np.array_equal(original_on,predict(nnx_utils.module_jit(start_model.sample_actions),obs0))
del start_model,model
schedule=CosineDecaySchedule(warmup_steps=20,peak_lr=spec['peak_lr'],decay_steps=stage['updates'],decay_lr=spec['peak_lr']*.1).create()
optimizer=AdamW().create(schedule);optstate=optimizer.init(params)
mesh=Mesh(np.asarray(jax.devices()),('batch',));rep=NamedSharding(mesh,P());shard=NamedSharding(mesh,P('batch'))
params,frozen,optstate=[jax.device_put(v,rep) for v in [params,frozen,optstate]]
def step(params,frozen,optstate,key,obs,actions,valid):
    def loss_fn(master):
        m=nnx.merge(graph,model_params(master),frozen)
        errors=m.compute_loss(key,obs,actions,train=True)[0]
        dims=jnp.arange(actions.shape[-1]);times=jnp.arange(actions.shape[-2])
        joints=(dims<8)[None,:]*jnp.where((obs.count_k==10)[:,None]&(dims==4)[None,:],8.,1.)
        weights=joints[:,None,:]*jnp.where(times<16,1.,.25)[None,:,None]*valid[:,:,None]
        return ((errors*weights).sum((1,2))/weights.sum((1,2))).mean()
    loss,grad=jax.value_and_grad(loss_fn)(params)
    updates,optstate=optimizer.update(grad,optstate,params)
    return optax.apply_updates(params,updates),optstate,dict(loss=loss,gradient_norm=optax.global_norm(grad),update_norm=optax.global_norm(updates))
compiled=jax.jit(step,donate_argnums=(0,2),in_shardings=(rep,rep,rep,rep,shard,shard,shard),out_shardings=(rep,rep,rep))
order=hashlib.sha256()
log=[];exposures=np.zeros(len(samples),int);start=time.monotonic();offset=args.total-stage['updates']
for i in range(stage['updates']):
    stop=[]
    for anchor,ids in enumerate(bank['full']):
        event=records[ids[0]]['event'];candidates=bank['recovery'][event]
        if not candidates:
            index=ids[i%len(ids)]
        elif i%2==0:
            index=ids[(i//2)%len(ids)]
        else:
            index=candidates[(i//2)%len(candidates)]
            if args.arm=='edge':
                kind='hold' if (i//2)%2==0 else 'gentle'
                new_ids=bank['edge'][event][kind]
                index=new_ids[(i//4)%len(new_ids)]
        stop.append(index)
    indices=bank['continues']+stop;exposures[indices]+=1;order.update(np.array(indices,dtype='<i4').tobytes())
    batch=jax.device_put(batch_for(indices),shard);obs=HistAugObservation.from_dict(batch)
    valid=jax.device_put(np.asarray([[j<records[idx]['valid'] for j in range(20)] for idx in indices],np.float32),shard)
    key=jax.device_put(jax.random.fold_in(jax.random.key(42),i+offset),rep)
    params,optstate,metrics=compiled(params,frozen,optstate,key,obs,batch['actions'],valid)
    jax.block_until_ready(metrics);metrics={k:float(v) for k,v in metrics.items()};assert all(np.isfinite(list(metrics.values())))
    metrics.update(step=i+offset+1,lr=float(schedule(i)),elapsed_s=time.monotonic()-start);log.append(metrics)
    if i==0 or (i+1)%50==0:print('STEP',name,json.dumps(metrics),flush=True);write_json(RUN/'logs'/f'{name}_progress.json',log)
model=nnx.merge(graph,model_params(params),frozen);model.eval()
after=base_hash(nnx.merge(graph,initial_params,frozen));assert after==initial_base and base_hash(bare)==before
deployed=l2.validate(nnx.state(model,l2.train_filter()));initial_named=l2.validate(initial_params)
changed={}
for k in l2.shapes:
    difference=np.asarray(deployed[k],np.float32)-np.asarray(initial_named[k],np.float32)
    changed[k]=dict(changed=int(np.count_nonzero(difference)),rms=float(np.sqrt(np.mean(difference**2))))
    assert changed[k]['changed']>0
active=nnx_utils.module_jit(model.sample_actions)
from memory_management.fruit_rescue_platform import guard_v2
guard=json.loads((ROOT/'results/fruit_k0v2_gate_20261102/guard_v2.json').read_text())
from openpi import transforms
rngs=[7,37];verified=0
for seed in rngs:
    ids=[bank['continues'][6],bank['short'][6],bank['continues'][7],bank['short'][7]]
    obs=HistAugObservation.from_dict(jax.tree.map(jnp.asarray,batch_for(ids)))
    cond=dataclasses.replace(obs,decision_active=jnp.zeros(4,bool))
    n=jnp.repeat(jax.random.normal(jax.random.key(seed),(1,20,32)),4,0)
    key=jax.random.key(seed)
    ref=np.asarray(original(key,cond,noise=n))
    candidate=np.asarray(l2.routed(active,original,key,cond,noise=n))
    assert np.array_equal(ref,candidate)
    for j in range(4):
        state=np.asarray(cond.state[j]).copy()
        decoded=[output(dict(state=state.copy(),actions=z[j].copy()))['actions'] for z in (ref,candidate)]
        assert np.array_equal(*decoded)
        anchor=json.loads((LAST/'teachers'/f"event_{records[ids[j]]['event']:04d}.json").read_text())['anchor']
        for x,y in zip(*decoded):
            assert np.array_equal(guard_v2(x,np.asarray(anchor['q']),guard)[0],guard_v2(y,np.asarray(anchor['q']),guard)[0])
            verified+=1
    mixed=dataclasses.replace(obs,decision_active=jnp.asarray([False,True,False,True]))
    paired=np.asarray(l2.routed(active,original,key,mixed,noise=n))
    assert np.array_equal(paired[[0,2]],np.asarray(original(key,mixed,noise=n))[[0,2]])
teacher_fit(model,bank,output,name)
l2.save(RUN/'checkpoints'/f'{name}.npz',params)
l2.load(model,RUN/'checkpoints'/f'{name}.npz')
assert all(np.array_equal(np.asarray(v),np.asarray(l2.leaves(nnx.state(model,l2.train_filter()))[k])) for k,v in deployed.items())
assert all(sha(x['path'])==x['sha256'] for x in json.loads((RUN/'protected.json').read_text()))
assert exposures.sum()==16*stage['updates'] and sum(exposures[bank['continues']])==8*stage['updates']
write_json(RUN/'results'/f'{name}_training.json',dict(arm=args.arm,total=args.total,updates=stage['updates'],initial=str(initial),initial_sha256=sha(initial),
    checkpoint_sha256=sha(RUN/'checkpoints'/f'{name}.npz'),base_before=initial_base,base_after=after,k0_hash=before,gate_off_exact=True,loss_components_equivalent=True,
    order_sha256=order.hexdigest(),trainable=116574624,projection_updates=changed,gate_off_command_windows=verified//20,gate_off_command_rows=verified,zero_init_exact=True,samples_sha256=sha(bankpath),exposures=exposures.tolist(),records=records,log=log))
print('TRAIN_COMPLETE',name,flush=True)
