import argparse,pickle,time
from model_io import *
from feedback import install_feedback,physical_map
import jax,jax.numpy as jnp,optax
from flax import nnx
from jax.sharding import Mesh,NamedSharding,PartitionSpec as P
from openpi.models import model as model_lib
from openpi.shared import nnx_utils
from openpi.training.optimizer import AdamW,CosineDecaySchedule
from mme_vla_suite.models.integration.history_observation import HistAugObservation
from memory_management.count_condition import install_count_condition,l1_trainable_filter

p=argparse.ArgumentParser();p.add_argument('--arm',choices=['control','feedback'],required=True);p.add_argument('--total',type=int,choices=[400],required=True);args=p.parse_args()
spec=json.loads((RUN/'protocol.json').read_text());stage=next(s for s in spec['stages'] if s['total']==args.total)
name=f'{args.arm}_{args.total}';assert not (RUN/'results'/f'{name}_training.json').exists()
bankpath=RUN/'samples/bank.pkl';audit=json.loads((RUN/'samples/audit.json').read_text());assert sha(bankpath)==audit['sha256']
bank=pickle.loads(bankpath.read_bytes());samples=bank['samples'];records=bank['records']
initial=Path(spec['initial_checkpoint']) if args.total==400 else RUN/'checkpoints'/f'{args.arm}_400.npz'
assert len(jax.devices())==4
cfg,dc,ds,output=data_contract();model=cfg.model.load(model_lib.restore_params(CHECKPOINT/'params',dtype=jnp.bfloat16))
before=base_hash(model);assert before['sha256']==spec['base_hash']
install_count_condition(model,seed=42);load_adapter(model,initial);model.eval()
def batch_for(indices):return jax.tree.map(lambda *v:np.stack(v),*[samples[i] for i in indices])
first=batch_for(bank['continues']+bank['short'])
obs0=HistAugObservation.from_dict(jax.tree.map(lambda v:jnp.asarray(v[:4]),first))
off=dataclasses.replace(obs0,decision_active=jnp.zeros(4,bool));noise=jnp.repeat(jax.random.normal(jax.random.key(7),(1,20,32)),4,0)
sample=nnx_utils.module_jit(model.sample_actions)
def predict(fn,obs):return np.asarray(fn(jax.random.key(7),obs,noise=noise))
original_off=predict(sample,off)
original_on=predict(sample,obs0)
scale,center=physical_map(dc)
for record,example in zip(records,samples):
    event,offset=record['event'],record['offset']
    if record.get('source')=='actual_deviation':
        case=next(c for c in json.loads((PRIOR/'protocol.json').read_text())['cases'] if c['event']==event and c['seed']==record['rollout_seed'])
        frame_file=PRIOR/'teachers'/f"case_{case['pair']:02d}_{offset:02d}.npz"
    else:
        frame_file=LAST/'teachers'/f'event_{event:04d}.npz'
    with np.load(frame_file) as frames:
        expected=frames['state'][offset,:7]
    assert np.max(np.abs(example['state'][:7]*scale+center-expected))<1e-5,(event,offset)
install_feedback(model,dc,spec['rest'],args.arm=='feedback')
new_sample=nnx_utils.module_jit(model.sample_actions)
assert np.array_equal(predict(new_sample,obs0),original_on)
assert np.array_equal(predict(new_sample,off),original_off)
loss0=nnx_utils.module_jit(model.compute_loss,static_argnames=('train',))
reference=np.asarray(loss0(jax.random.key(999),obs0,jnp.asarray(first['actions'][:4]),train=False)[0])
expose_loss_components(model);loss1=nnx_utils.module_jit(model.compute_loss,static_argnames=('train',))
assert np.allclose(np.asarray(loss1(jax.random.key(999),obs0,jnp.asarray(first['actions'][:4]),train=False)[0]).mean(-1),reference,rtol=1e-6,atol=1e-8)
model.train();graph,params,frozen=nnx.split(model,l1_trainable_filter(),...)
assert sum(x.size for x in jax.tree.leaves(params))==69024+7*64
save_adapter(RUN/'checkpoints'/f'{name}_start.npz',params);del model
schedule=CosineDecaySchedule(warmup_steps=20,peak_lr=spec['peak_lr'],decay_steps=stage['updates'],decay_lr=spec['peak_lr']*.1).create()
optimizer=AdamW().create(schedule);optstate=optimizer.init(params)
mesh=Mesh(np.asarray(jax.devices()),('batch',));rep=NamedSharding(mesh,P());shard=NamedSharding(mesh,P('batch'))
params,frozen,optstate=[jax.device_put(v,rep) for v in [params,frozen,optstate]]
def step(params,frozen,optstate,key,obs,actions,valid):
    m=nnx.merge(graph,params,frozen)
    def loss_fn(m):
        errors=m.compute_loss(key,obs,actions,train=True)[0]
        dims=jnp.arange(actions.shape[-1]);times=jnp.arange(actions.shape[-2])
        joints=(dims<8)[None,:]*jnp.where((obs.count_k==10)[:,None]&(dims==4)[None,:],8.,1.)
        weights=joints[:,None,:]*jnp.where(times<16,1.,.25)[None,:,None]*valid[:,:,None]
        return ((errors*weights).sum((1,2))/weights.sum((1,2))).mean()
    loss,grad=nnx.value_and_grad(loss_fn,argnums=nnx.DiffState(0,l1_trainable_filter()))(m)
    updates,optstate=optimizer.update(grad,optstate,params)
    return optax.apply_updates(params,updates),optstate,dict(loss=loss,gradient_norm=optax.global_norm(grad),update_norm=optax.global_norm(updates))
compiled=jax.jit(step,in_shardings=(rep,rep,rep,rep,shard,shard,shard),out_shardings=(rep,rep,rep))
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
        stop.append(index)
    indices=bank['continues']+stop;exposures[indices]+=1;order.update(np.array(indices,dtype='<i4').tobytes())
    batch=jax.device_put(batch_for(indices),shard);obs=HistAugObservation.from_dict(batch)
    valid=jax.device_put(np.asarray([[j<records[idx]['valid'] for j in range(20)] for idx in indices],np.float32),shard)
    key=jax.device_put(jax.random.fold_in(jax.random.key(42),i+offset),rep)
    params,optstate,metrics=compiled(params,frozen,optstate,key,obs,batch['actions'],valid)
    jax.block_until_ready(metrics);metrics={k:float(v) for k,v in metrics.items()};assert all(np.isfinite(list(metrics.values())))
    metrics.update(step=i+offset+1,lr=float(schedule(i)),elapsed_s=time.monotonic()-start);log.append(metrics)
    if i==0 or (i+1)%50==0:print('STEP',name,json.dumps(metrics),flush=True);write_json(RUN/'logs'/f'{name}_progress.json',log)
model=nnx.merge(graph,params,frozen);model.eval();after=base_hash(model);assert after==before
assert np.array_equal(original_off,np.asarray(nnx_utils.module_jit(model.sample_actions)(jax.random.key(7),off,noise=noise)))
kernel_norm=float(np.linalg.norm(np.asarray(model.count_condition.joint_error.kernel.value)))
assert (kernel_norm>0)==(args.arm=='feedback')
sample=nnx_utils.module_jit(model.sample_actions)
idx=[bank['recovery'][e][0] for e in (917,918)]*2
test=HistAugObservation.from_dict(jax.tree.map(jnp.asarray,batch_for(idx)))
swap=dataclasses.replace(test,state=test.state[::-1])
delta=float(np.max(np.abs(predict(sample,test)-predict(sample,swap))))
assert (delta>0)==(args.arm=='feedback'),delta
testoff=dataclasses.replace(test,decision_active=jnp.zeros(4,bool))
assert np.array_equal(predict(sample,testoff),predict(sample,dataclasses.replace(testoff,state=swap.state)))
teacher_fit(model,bank,output,name)
save_adapter(RUN/'checkpoints'/f'{name}.npz',params)
assert all(sha(x['path'])==x['sha256'] for x in json.loads((RUN/'protected.json').read_text()))
assert exposures.sum()==16*stage['updates'] and sum(exposures[bank['continues']])==8*stage['updates']
write_json(RUN/'results'/f'{name}_training.json',dict(arm=args.arm,total=args.total,updates=stage['updates'],initial=str(initial),initial_sha256=sha(initial),
    checkpoint_sha256=sha(RUN/'checkpoints'/f'{name}.npz'),base_before=before,base_after=after,gate_off_exact=True,loss_components_equivalent=True,
    order_sha256=order.hexdigest(),kernel_norm=kernel_norm,state_swap_normalized_max=delta,zero_init_exact=True,gate_off_swap_exact=True,physical_state_checked=len(records),samples_sha256=sha(bankpath),exposures=exposures.tolist(),records=records,log=log))
print('TRAIN_COMPLETE',name,flush=True)
