"""Two equal-budget L1 fits; no holdout evaluation or backbone optimizer state."""
import os
os.environ.setdefault('XLA_PYTHON_CLIENT_MEM_FRACTION', '.75')
import argparse
import json
import pickle
import time
from concurrent.futures import ThreadPoolExecutor
from common import *
import numpy as np
import jax
import jax.numpy as jnp
from flax import nnx
import optax
from jax.sharding import Mesh, NamedSharding, PartitionSpec as P
from openpi.models import model as model_lib
from openpi.training.data_loader import transform_dataset
from openpi.training.optimizer import AdamW, CosineDecaySchedule
from mme_vla_suite.models.integration.history_observation import HistAugObservation
from memory_management.count_condition import install_count_condition, l1_trainable_filter

parser=argparse.ArgumentParser()
parser.add_argument('--arm',choices=['mixed_N','single_N10'],required=True)
args=parser.parse_args()
spec=json.loads((RUN/'protocol.json').read_text())
assert len(jax.devices()) == spec['devices']
rows=[r for r in json.loads((RUN/'events.json').read_text()) if r['split']=='train' and (args.arm=='mixed_N' or r['N']==10)]
cfg,dc,ds,output=data_contract()

class Events:
    def __len__(self): return len(rows)
    def __getitem__(self,i):
        row=rows[i]
        raw=ds[row['sample_index']]
        assert int(raw['epis_idx'])==row['episode'] and int(raw['step_idx'])==row['t']
        return {**raw,'count_k':np.int32(row['k']),'decision_active':np.bool_(True)}

txdata=transform_dataset(Events(),dc)
cache={}
def get_sample(i):
    if i not in cache:
        path=RUN/'cache'/f"event_{rows[i]['id']:04d}.pkl"
        if path.exists():
            with path.open('rb') as f: sample=pickle.load(f)
        else:
            sample=txdata[i]
            with path.open('wb') as f: pickle.dump(sample,f,protocol=5)
        assert int(sample['count_k'])==rows[i]['k'] and bool(sample['decision_active'])
        cache[i]=sample
    return cache[i]

print('ARM',args.arm,'TRAIN_EVENTS',len(rows),'DEVICES',jax.devices(),flush=True)
started=time.monotonic()
model=cfg.model.load(model_lib.restore_params(CHECKPOINT/'params',dtype=jnp.bfloat16))
before=base_hash(model)
assert before['sha256']=='4ce4e8a80df1897d8257e510a03d3d4b9dad9237e3b5091c46728695d4ccf20c'
install_count_condition(model,seed=spec['seed'])
model.train()
graph,params,frozen=nnx.split(model,l1_trainable_filter(),...)
assert sum(x.size for x in jax.tree.leaves(params))==69024
assert set(params.to_pure_dict())=={'count_condition'}
del model
schedule=CosineDecaySchedule(warmup_steps=20,peak_lr=5e-5,decay_steps=400,decay_lr=5e-6).create()
optimizer=AdamW().create(schedule)
optstate=optimizer.init(params)
mesh=Mesh(np.asarray(jax.devices()),('batch',))
rep=NamedSharding(mesh,P())
batch_sharding=NamedSharding(mesh,P('batch'))
params=jax.device_put(params,rep)
frozen=jax.device_put(frozen,rep)
optstate=jax.device_put(optstate,rep)

def step(params,frozen,optstate,rng,observation,actions):
    m=nnx.merge(graph,params,frozen)
    def loss_fn(m): return m.compute_loss(rng,observation,actions,train=True)[0].mean()
    loss,grads=nnx.value_and_grad(loss_fn,argnums=nnx.DiffState(0,l1_trainable_filter()))(m)
    updates,optstate=optimizer.update(grads,optstate,params)
    newparams=optax.apply_updates(params,updates)
    return newparams,optstate,{'loss':loss,'grad_norm':optax.global_norm(grads),'update_norm':optax.global_norm(updates)}

compiled=jax.jit(step,in_shardings=(rep,rep,rep,rep,batch_sharding,batch_sharding),out_shardings=(rep,rep,rep))
rng=np.random.default_rng(spec['seed'])
buckets={label:np.asarray([i for i,r in enumerate(rows) if r['label']==label]) for label in ['continue','stop']}
sequence=[]
for _ in range(400):
    ids=np.r_[rng.choice(buckets['continue'],8),rng.choice(buckets['stop'],8)]
    rng.shuffle(ids)
    sequence.append(ids.tolist())
write_json(RUN/f'{args.arm}_sample_schedule.json',[[rows[i]['id'] for i in ids] for ids in sequence])

def batch(ids):
    samples=[get_sample(i) for i in ids]
    values=jax.tree.map(lambda *xs:np.stack(xs),*samples)
    values=jax.device_put(values,batch_sharding)
    obs=HistAugObservation.from_dict(values)
    return obs,values['actions']

save_adapter(RUN/'checkpoints'/f'{args.arm}_step000.npz',params)
log=[]
with ThreadPoolExecutor(max_workers=1) as pool:
    pending=pool.submit(batch,sequence[0])
    for index in range(400):
        observation,actions=pending.result()
        if index+1<400: pending=pool.submit(batch,sequence[index+1])
        t=time.monotonic()
        key=jax.device_put(jax.random.fold_in(jax.random.key(spec['seed']),index),rep)
        params,optstate,metrics=compiled(params,frozen,optstate,key,observation,actions)
        jax.block_until_ready(metrics)
        metrics={k:float(v) for k,v in metrics.items()}
        assert all(np.isfinite(list(metrics.values()))),metrics
        metrics.update(step=index+1,compute_s=time.monotonic()-t,lr=float(schedule(index)))
        log.append(metrics)
        if index==0:
            assert metrics['grad_norm']>0 and metrics['update_norm']>0
        if (index+1)%20==0 or index==0:
            print('STEP',args.arm,json.dumps(metrics),flush=True)
            write_json(RUN/f'{args.arm}_training.json',log)
        if (index+1)%100==0:
            save_adapter(RUN/'checkpoints'/f'{args.arm}_step{index+1:03d}.npz',params)

model=nnx.merge(graph,params,frozen)
after=base_hash(model)
assert before==after
for item in json.loads((RUN/'protected.json').read_text()): assert sha(item['path'])==item['sha256'],item['path']
write_json(RUN/f'{args.arm}_training_complete.json',dict(complete=True,optimizer_updates=400,
    train_events=len(rows),base_before=before,base_after=after,trainable_parameters=69024,
    final_checkpoint=str(RUN/'checkpoints'/f'{args.arm}_step400.npz'),
    wall_s=time.monotonic()-started,holdout_used=False,protocol_sha256=sha(RUN/'protocol.json')))
print('TRAINING_COMPLETE',args.arm,flush=True)
