"""Fixed train-only loss/gradient checks; zero optimizer updates and no model selection."""
import json
import pickle
from common import *
import jax
import jax.numpy as jnp
import numpy as np
from flax import nnx
from openpi.models import model as model_lib
from openpi.shared import nnx_utils
from openpi.training.data_loader import transform_dataset
from mme_vla_suite.models.integration.history_observation import HistAugObservation
from memory_management.count_condition import install_count_condition,l1_trainable_filter

cfg,dc,ds,_=data_contract()
model=cfg.model.load(model_lib.restore_params(CHECKPOINT/'params',dtype=jnp.bfloat16))
model.eval()
initial_hash=base_hash(model)
install_count_condition(model,seed=42)
allrows=[r for r in json.loads((RUN/'events.json').read_text()) if r['split']=='train']
result={}
for arm in ['mixed_N','single_N10']:
    rows=[r for r in allrows if arm=='mixed_N' or r['N']==10]
    rng=np.random.default_rng(43)
    buckets=[[r for r in rows if r['label']==label] for label in ['continue','stop']]
    per_class=min(32,*map(len,buckets))
    selected=[bucket[i] for bucket in buckets for i in rng.choice(len(bucket),per_class,replace=False)]
    class Selected:
        def __len__(self):return len(selected)
        def __getitem__(self,i):
            row=selected[i];raw=ds[row['sample_index']]
            return {**raw,'count_k':np.int32(row['k']),'decision_active':np.bool_(True)}
    transformed=transform_dataset(Selected(),dc)
    samples=[]
    for i,row in enumerate(selected):
        p=RUN/'cache'/f"event_{row['id']:04d}.pkl"
        if p.exists():
            with p.open('rb') as f:samples.append(pickle.load(f))
        else:samples.append(transformed[i])
    values=[]
    for offset in range(0,len(samples),4):
        indices=list(range(offset,min(offset+4,len(samples))))
        padded=indices+[indices[-1]]*(4-len(indices))
        data=jax.tree.map(lambda *xs:jnp.asarray(np.stack(xs)),*[samples[i] for i in padded])
        values.append((HistAugObservation.from_dict(data),data['actions'],len(indices)))
    loss_results={};predictions={}
    for variant,step in [('zero',0),('trained',400)]:
        load_adapter(model,RUN/'checkpoints'/f'{arm}_step{step:03d}.npz')
        loss=nnx_utils.module_jit(model.compute_loss,static_argnames=('train',))
        sample=nnx_utils.module_jit(model.sample_actions)
        losses=[];maes=[];pred=[]
        for batch_index,(obs,actions,length) in enumerate(values):
            key=jax.random.fold_in(jax.random.key(999),batch_index)
            per_frame,_=loss(key,obs,actions,train=False)
            p=np.asarray(sample(jax.random.key(7),obs,noise=jnp.repeat(jax.random.normal(jax.random.key(7),(1,20,32)),4,0)))
            losses.extend(np.asarray(per_frame)[:length].mean(axis=-1).tolist())
            maes.extend(abs(p[:length,:,:8]-np.asarray(actions)[:length,:,:8]).mean(axis=(1,2)).tolist())
            pred.extend(p[:length])
        loss_results[variant]={'flow_loss_mean':float(np.mean(losses)),
            'normalized_action_MAE8_mean':float(np.mean(maes)),
            'by_class':{label:{'n':sum(r['label']==label for r in selected),
                'flow_loss_mean':float(np.mean([v for r,v in zip(selected,losses) if r['label']==label])),
                'normalized_action_MAE8_mean':float(np.mean([v for r,v in zip(selected,maes) if r['label']==label]))} for label in ['continue','stop']}}
        predictions[variant]=np.stack(pred)
    residual=np.asarray(model.count_condition(jnp.arange(11),jnp.ones(11,bool)))
    obs,actions,_=values[0]
    def loss_fn(m):return m.compute_loss(jax.random.key(999),obs,actions,train=True)[0].mean()
    gradient=nnx.jit(nnx.grad(loss_fn,argnums=nnx.DiffState(0,l1_trainable_filter())))(model)
    norms={str(path):float(jnp.linalg.norm(x)) for path,x in jax.tree_util.tree_flatten_with_path(gradient.to_pure_dict())[0]}
    assert all(np.isfinite(list(norms.values())))
    result[arm]={'train_event_ids':[r['id'] for r in selected],'seed':43,'optimizer_updates':0,
        'loss':loss_results,'trained_gradient_norms':norms,
        'residual_norm_by_k':np.linalg.norm(residual,axis=1).tolist(),
        'adjacent_residual_difference_norm':np.linalg.norm(np.diff(residual,axis=0),axis=1).tolist(),
        'trained_vs_zero_normalized_first4_max':float(np.max(abs(predictions['trained'][:,:4,:8]-predictions['zero'][:,:4,:8]))),
        'scope':'train-only diagnosis at fixed final checkpoint; no holdout retuning or semantic success claim'}
    write_json(RUN/'training_fit_diagnosis.json',result)
    print('DIAGNOSED',arm,json.dumps(loss_results),flush=True)
assert base_hash(model)==initial_hash
print('TRAIN_FIT_DIAGNOSIS_COMPLETE',flush=True)
