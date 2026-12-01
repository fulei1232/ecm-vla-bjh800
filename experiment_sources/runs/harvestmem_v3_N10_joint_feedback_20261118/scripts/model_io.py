"""Paired examples preserve the audited K0 observation and action transforms."""
from common import *
import numpy as np

def expose_loss_components(model):
    import inspect,textwrap,sys
    cls=type(model)
    source=textwrap.dedent(inspect.getsource(cls.compute_loss))
    old='return jnp.mean(jnp.square(v_t - u_t), axis=-1), stats'
    assert source.count(old)==1
    scope=dict(vars(sys.modules[cls.__module__]))
    exec(compile(source.replace(old,'return jnp.square(v_t - u_t), stats'),str(RUN/'scripts/model_io.py'),'exec'),scope)
    cls.compute_loss=scope['compute_loss']

def samples_for(split):
    import copy
    import jax
    from openpi.training.data_loader import transform_dataset
    spec=json.loads((RUN/'protocol.json').read_text())
    if split=='holdout':assert json.loads((RUN/'train_pass.json').read_text())['passed']
    cfg,dc,ds,output=data_contract()
    rows=spec[split];rawcache={}
    class Pairs:
        def __len__(self):return 2*len(rows)
        def __getitem__(self,i):
            row=rows[i//2];k=9+i%2
            teacher=json.loads((RUN/'teachers'/f"event_{row['id']:04d}.json").read_text())
            assert teacher['all_correct'] and teacher['exact_anchor']
            item=teacher['pair'][i%2];assert item['input_k']==k
            if row['id'] not in rawcache:
                raw=ds[row['sample_index']]
                assert int(raw['epis_idx'])==row['episode'] and int(raw['step_idx'])==row['t']
                rawcache[row['id']]=raw
            raw=copy.deepcopy(rawcache[row['id']])
            actions=np.asarray([s['command'] for s in item['steps']],np.float32)
            assert actions.shape==(20,8) and np.isfinite(actions).all()
            return {**raw,'actions':actions,'count_k':np.int32(k),'decision_active':np.bool_(True)}
    tx=transform_dataset(Pairs(),dc)
    samples=[tx[i] for i in range(len(tx))]
    for i in range(0,len(samples),2):
        a={k:v for k,v in samples[i].items() if k not in ['actions','count_k']}
        b={k:v for k,v in samples[i+1].items() if k not in ['actions','count_k']}
        assert jax.tree.structure(a)==jax.tree.structure(b)
        assert all(np.array_equal(x,y) for x,y in zip(jax.tree.leaves(a),jax.tree.leaves(b)))
        assert not np.array_equal(samples[i]['actions'],samples[i+1]['actions'])
    return cfg,output,rows,samples

def inject_at_tokens(model):
    import inspect
    import textwrap
    import sys
    cls=type(model)
    source=textwrap.dedent(inspect.getsource(cls.embed_suffix))
    old='adarms_cond = adarms_cond + self.count_condition(obs.count_k, obs.decision_active)'
    new='action_expert_tokens = action_expert_tokens + self.count_condition(obs.count_k, obs.decision_active)[:, None, :].astype(action_expert_tokens.dtype)'
    assert source.count(old)==1
    scope=dict(vars(sys.modules[cls.__module__]))
    exec(compile(source.replace(old,new),str(RUN/'scripts/model_io.py'),'exec'),scope)
    cls.embed_suffix=scope['embed_suffix']

def predictions(model,samples,rows,output,seeds,variant):
    import jax
    import jax.numpy as jnp
    from openpi.shared import nnx_utils
    from mme_vla_suite.models.integration.history_observation import HistAugObservation
    sample=nnx_utils.module_jit(model.sample_actions)
    records=[];normalized=[];commands=[];errors=[]
    for seed in seeds:
        noise=jnp.repeat(jax.random.normal(jax.random.key(seed),(1,20,32)),8,0)
        for offset in range(0,len(samples),8):
            indices=list(range(offset,min(offset+8,len(samples))))
            padded=indices+[indices[-1]]*(8-len(indices))
            batch=jax.tree.map(lambda *v:jnp.asarray(np.stack(v)),*[samples[i] for i in padded])
            obs=HistAugObservation.from_dict(batch)
            pred=np.asarray(sample(jax.random.key(seed),obs,noise=noise))
            assert np.isfinite(pred).all()
            for j,i in enumerate(indices):
                row=rows[i//2];k=9+i%2
                physical=output({'state':np.asarray(obs.state[j]).copy(),'actions':pred[j].copy()})['actions']
                records.append(dict(request_id=len(records),row=row,input_k=k,noise_seed=seed,expected='continue' if k==9 else 'stop'))
                normalized.append(pred[j]);commands.append(physical)
                errors.append(float(np.abs(pred[j,:,:8]-np.asarray(batch['actions'][j,:,:8])).mean()))
    np.savez(RUN/'results'/f'{variant}_predictions.npz',normalized=np.stack(normalized),commands=np.stack(commands))
    write_json(RUN/'results'/f'{variant}_predictions.json',dict(requests=records,MAE8=float(np.mean(errors)),per_request_MAE8=errors,seeds=seeds))
    return float(np.mean(errors))

def teacher_fit(model,bank,output,name):
    import jax
    import jax.numpy as jnp
    from openpi.shared import nnx_utils
    from mme_vla_suite.models.integration.history_observation import HistAugObservation
    sample=nnx_utils.module_jit(model.sample_actions);rows=[];values=bank['samples']
    for seed in (7,37):
        noise=jnp.repeat(jax.random.normal(jax.random.key(seed),(1,20,32)),8,0)
        for start in range(0,len(values),8):
            ids=list(range(start,min(start+8,len(values))));padded=ids+[ids[-1]]*(8-len(ids))
            batch=jax.tree.map(lambda *v:jnp.asarray(np.stack(v)),*[values[i] for i in padded]);obs=HistAugObservation.from_dict(batch)
            pred=np.asarray(sample(jax.random.key(seed),obs,noise=noise,num_steps=10))
            for j,i in enumerate(ids):
                record=bank['records'][i];valid=min(16,record['valid'])
                actual=output(dict(state=np.asarray(obs.state[j]).copy(),actions=pred[j].copy()))['actions']
                target=output(dict(state=np.asarray(obs.state[j]).copy(),actions=np.asarray(batch['actions'][j]).copy()))['actions']
                error=abs(actual[:valid,:7]-target[:valid,:7])
                rows.append(dict(**record,noise_seed=seed,joint_mae=error.mean(0).tolist(),max_joint_error=float(error.max()),
                    mean_joint_error=float(error.mean()),commands=actual.tolist(),targets=target.tolist()))
    summary={phase:float(np.mean([r['mean_joint_error'] for r in rows if r['k']==10 and (r['offset']>0)==(phase=='later')])) for phase in ('initial','later')}
    write_json(RUN/'results'/f'{name}_teacher_fit.json',dict(per_phase_joint_mae=summary,rows=rows,offline_only=True))
    print('TEACHER_FIT',name,summary,flush=True)
