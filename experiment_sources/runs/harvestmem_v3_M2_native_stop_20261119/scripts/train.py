import argparse,pickle,time
from model_io import *
from sampling import Sampler
import l2
import jax,jax.numpy as jnp,optax
from flax import nnx
from jax.sharding import Mesh,NamedSharding,PartitionSpec as P
from openpi.models import model as model_lib
from openpi.shared import nnx_utils
from openpi.training.optimizer import AdamW,CosineDecaySchedule
from mme_vla_suite.models.integration.history_observation import HistAugObservation
from memory_management.count_condition import install_count_condition,l1_trainable_filter

spec=json.loads((RUN/'protocol.json').read_text());total=spec['updates'];name=f'scale_{total}'
assert not (RUN/'results'/f'{name}_training.json').exists()
bankpath=RUN/'samples/bank.pkl';audit=json.loads((RUN/'samples/audit.json').read_text());assert sha(bankpath)==audit['sha256']
bank=pickle.loads(bankpath.read_bytes());samples=bank['samples'];records=bank['records'];sampler=Sampler(records)
initial=Path(spec['initial_checkpoint']);assert sha(initial)==spec['initial_sha256']
assert len(jax.devices())==4
cfg,dc,ds,output=data_contract();model=cfg.model.load(model_lib.restore_params(CHECKPOINT/'params',dtype=jnp.bfloat16))
before=base_hash(model);assert before['sha256']==spec['base_hash']
model.eval();bare=nnx.merge(*nnx.split(model));original=nnx_utils.module_jit(bare.sample_actions)
install_count_condition(model,seed=42);l2.load(model,initial);model.eval()
initial_base=base_hash(model)
def batch_for(indices,ks):
    batch=jax.tree.map(lambda *v:np.stack(v),*[samples[i] for i in indices]);batch['count_k']=np.asarray(ks,np.int32);return batch
first=batch_for(*sampler.batch(0))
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
schedule=CosineDecaySchedule(warmup_steps=spec['warmup_steps'],peak_lr=spec['peak_lr'],decay_steps=total,decay_lr=spec['peak_lr']*.1).create()
optimizer=AdamW().create(schedule);optstate=optimizer.init(params)
mesh=Mesh(np.asarray(jax.devices()),('batch',));rep=NamedSharding(mesh,P());shard=NamedSharding(mesh,P('batch'))
params,frozen,optstate=[jax.device_put(v,rep) for v in [params,frozen,optstate]]
def step(params,frozen,optstate,key,obs,actions,valid,stop_labels):
    def loss_fn(master):
        m=nnx.merge(graph,model_params(master),frozen)
        errors=m.compute_loss(key,obs,actions,train=True)[0]
        dims=jnp.arange(actions.shape[-1]);times=jnp.arange(actions.shape[-2])
        joints=(dims<8)[None,:]*jnp.where(stop_labels[:,None]&(dims==4)[None,:],8.,1.)
        weights=joints[:,None,:]*jnp.where(times<16,1.,.25)[None,:,None]*valid[:,:,None]
        return ((errors*weights).sum((1,2))/weights.sum((1,2))).mean()
    loss,grad=jax.value_and_grad(loss_fn)(params)
    updates,optstate=optimizer.update(grad,optstate,params)
    return optax.apply_updates(params,updates),optstate,dict(loss=loss,gradient_norm=optax.global_norm(grad),update_norm=optax.global_norm(updates))
compiled=jax.jit(step,donate_argnums=(0,2),in_shardings=(rep,rep,rep,rep,shard,shard,shard,shard),out_shardings=(rep,rep,rep))
log=[];exposures=np.zeros(len(samples),np.int64);orders=[];start=time.monotonic();begin=0
resume=RUN/'checkpoints/resume.pkl'
if resume.exists():
    saved=pickle.loads(resume.read_bytes());assert saved['bank_sha256']==audit['sha256'] and saved['initial_sha256']==spec['initial_sha256']
    params=jax.device_put(saved['params'],rep);optstate=jax.device_put(saved['optstate'],rep);begin=saved['completed'];log=saved['log'];exposures=saved['exposures'];orders=saved['orders']
    print('RESUME',begin,flush=True)
for i in range(begin,total):
    indices,ks=sampler.batch(i);np.add.at(exposures,indices,1);orders.append(indices+ks)
    batch=jax.device_put(batch_for(indices,ks),shard);obs=HistAugObservation.from_dict(batch)
    valid=jax.device_put(np.asarray([[j<records[idx]['valid'] for j in range(20)] for idx in indices],np.float32),shard)
    stop=jax.device_put(np.asarray([records[idx]['label']=='stop' for idx in indices]),shard)
    key=jax.device_put(jax.random.fold_in(jax.random.key(42),i),rep)
    params,optstate,metrics=compiled(params,frozen,optstate,key,obs,batch['actions'],valid,stop)
    jax.block_until_ready(metrics);metrics={k:float(v) for k,v in metrics.items()};assert all(np.isfinite(list(metrics.values())))
    metrics.update(step=i+1,lr=float(schedule(i)),elapsed_s=time.monotonic()-start);log.append(metrics)
    if i==begin or (i+1)%100==0:
        print('STEP',name,json.dumps(metrics),flush=True);write_json(RUN/'logs/training_progress.json',dict(completed=i+1,total=total,latest=metrics))
    if (i+1)%1000==0:
        saved=dict(params=jax.device_get(params),optstate=jax.device_get(optstate),completed=i+1,log=log,exposures=exposures,orders=orders,bank_sha256=audit['sha256'],initial_sha256=spec['initial_sha256'])
        tmp=resume.with_suffix('.tmp')
        with tmp.open('wb') as f:pickle.dump(saved,f,protocol=5)
        tmp.replace(resume)
model=nnx.merge(graph,model_params(params),frozen);model.eval()
after=base_hash(nnx.merge(graph,initial_params,frozen));assert after==initial_base and base_hash(bare)==before
deployed=l2.validate(nnx.state(model,l2.train_filter()));initial_named=l2.validate(initial_params)
changed={}
for k in l2.shapes:
    difference=np.asarray(deployed[k],np.float32)-np.asarray(initial_named[k],np.float32)
    changed[k]=dict(changed=int(np.count_nonzero(difference)),rms=float(np.sqrt(np.mean(difference**2))))
    assert changed[k]['changed']>0
active=nnx_utils.module_jit(model.sample_actions)
off_final=dataclasses.replace(obs0,decision_active=jnp.zeros(4,bool))
noise=jnp.repeat(jax.random.normal(jax.random.key(7),(1,20,32)),4,0)
ref=np.asarray(original(jax.random.key(7),off_final,noise=noise))
actual=np.asarray(l2.routed(active,original,jax.random.key(7),off_final,noise=noise));assert np.array_equal(ref,actual)
for j in range(4):
    state=np.asarray(off_final.state[j]).copy()
    a,b=[output(dict(state=state.copy(),actions=z[j].copy()))['actions'] for z in (ref,actual)];assert np.array_equal(a,b)
path=RUN/'checkpoints'/f'{name}.npz';l2.save(path,params);l2.load(model,path)
assert all(np.array_equal(np.asarray(v),np.asarray(l2.leaves(nnx.state(model,l2.train_filter()))[k])) for k,v in deployed.items())
assert exposures.sum()==16*total and sum(n for n,r in zip(exposures,records) if r['label']=='continue')==8*total
assert sha(initial)==spec['initial_sha256']
bykind={};byN={}
for n,r in zip(exposures,records):
    bykind[r['kind']]=bykind.get(r['kind'],0)+int(n);byN[r['N']]=byN.get(r['N'],0)+int(n)
write_json(RUN/'results'/f'{name}_training.json',dict(updates=total,initial=str(initial),initial_sha256=sha(initial),checkpoint_sha256=sha(path),
    base_before=initial_base,base_after=after,k0_hash=before,gate_off_exact=True,gate_off_command_rows=80,loss_components_equivalent=True,
    trainable=116574624,projection_updates=changed,samples_sha256=audit['sha256'],exposures=exposures.tolist(),records=records,log=log,
    order_sha256=hashlib.sha256(np.asarray(orders,dtype='<i4').tobytes()).hexdigest(),exposure_by_kind=bykind,exposure_by_N=byN))
print('TRAIN_COMPLETE',name,bykind,byN,flush=True)
