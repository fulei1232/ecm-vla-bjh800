"""Compare the actual archived L1 start with L2, before any optimizer update."""
from common import *
from model_io import expose_loss_components
import pickle
import importlib.util
import jax, jax.numpy as jnp
import numpy as np
from flax import nnx
from jax.sharding import Mesh, NamedSharding, PartitionSpec as P
from openpi.models import model as model_lib
from mme_vla_suite.models.integration.history_observation import HistAugObservation
from memory_management.count_condition import install_count_condition
import l2

protocol=json.loads((RUN/'protocol.json').read_text())
ref=json.loads((CONTROL/'results/control_400_training.json').read_text())
control_start=CONTROL/'checkpoints/control_400_start.npz'
with np.load(control_start) as archive, np.load(protocol['initial_checkpoint']) as warm:
    assert set(archive.files)==set(warm.files)|{'joint_error/kernel'}
    assert not np.count_nonzero(archive['joint_error/kernel'])
    assert all(np.array_equal(archive[k],warm[k]) for k in warm.files)
bank=pickle.loads((RUN/'samples/bank.pkl').read_bytes())
ids=bank['continues']+[v[0] for v in bank['full']]
batch=jax.tree.map(lambda *v:np.stack(v),*[bank['samples'][i] for i in ids])
valid=np.array([[j<bank['records'][i]['valid'] for j in range(20)] for i in ids],np.float32)
cfg,dc,ds,decode=data_contract()
m=cfg.model.load(model_lib.restore_params(CHECKPOINT/'params',dtype=jnp.bfloat16))
assert base_hash(m)['sha256']==protocol['base_hash'];install_count_condition(m,seed=42);load_adapter(m,protocol['initial_checkpoint']);m.train()
expose_loss_components(m)
mesh=Mesh(np.asarray(jax.devices()),('batch',));rep=NamedSharding(mesh,P());shard=NamedSharding(mesh,P('batch'))
assert len(jax.devices())==4
batch=jax.device_put(batch,shard);obs=HistAugObservation.from_dict(batch);valid=jax.device_put(valid,shard)
key=jax.device_put(jax.random.fold_in(jax.random.key(42),0),rep)
def compute(model):
    graph,state=nnx.split(model);state=jax.device_put(state,rep)
    def f(state,obs,actions,valid,key):
        model=nnx.merge(graph,state)
        errors=model.compute_loss(key,obs,actions,train=True)[0]
        dims=jnp.arange(actions.shape[-1]);times=jnp.arange(actions.shape[-2])
        joints=(dims<8)[None,:]*jnp.where((obs.count_k==10)[:,None]&(dims==4)[None,:],8.,1.)
        weights=joints[:,None,:]*jnp.where(times<16,1.,.25)[None,:,None]*valid[:,:,None]
        return errors,((errors*weights).sum((1,2))/weights.sum((1,2))).mean()
    return [np.asarray(v) for v in jax.jit(f,in_shardings=(rep,shard,shard,shard,rep),out_shardings=(shard,rep))(state,obs,batch['actions'],valid,key)]
graph,params,frozen=nnx.split(m,l2.train_filter(),...);dtypes=jax.tree.map(lambda x:x.dtype,params)
restored=jax.tree.map(lambda x,d:x.astype(jnp.float32).astype(d),params,dtypes)
assert all(np.array_equal(v,l2.leaves(restored)[k]) for k,v in l2.leaves(params).items())
right=compute(nnx.merge(graph,restored,frozen))
# Import the exact historical L1 input and dormant branch, using its archived start.
loc=CONTROL/'scripts/feedback.py';spec=importlib.util.spec_from_file_location('recorded_feedback',loc)
mod=importlib.util.module_from_spec(spec);spec.loader.exec_module(mod)
mod.install_feedback(m,dc,protocol['rest'],False);load_adapter(m,control_start)
left=compute(m)
assert np.array_equal(left[0],right[0]) and np.array_equal(left[1],right[1]),(np.max(abs(left[0]-right[0])),left[1],right[1])
t=json.loads((RUN/'results/l2_400_training.json').read_text())
write_json(RUN/'start_audit.json',dict(archived_start_sha256=sha(control_start),warm_sha256=sha(protocol['initial_checkpoint']),same_learned_initial_values=True,
    actual_control_dormant_zeros=True,bank_indices=ids,augment_flow_seed=42,fold_in=0,common_train_forward_loss=float(left[1]),
    max_component_difference=float(np.max(abs(left[0]-right[0]))),elements=int(left[0].size),
    control_differentiated_step1=ref['log'][0]['loss'],l2_differentiated_step1=t['log'][0]['loss'],optimizer_updates=0))
print('START_AUDIT',left[1],right[1],flush=True)
