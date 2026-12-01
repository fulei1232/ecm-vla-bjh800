import copy,json,sys
from pathlib import Path
import jax,jax.numpy as jnp,numpy as np
from flax import nnx
from common import *
from openpi import transforms
from openpi.models import model as model_lib
from openpi.shared import nnx_utils
from mme_vla_suite.policies.policy import MME_VLA_Policy
from mme_vla_suite.shared.mem_buffer import MemoryBuffer
from memory_management.count_condition import install_count_condition
import l2
out=Path(__file__).resolve().parent;protocol=json.loads((out/'protocol.json').read_text());arm=sys.argv[1]
source=Path(protocol['source']);registry=json.loads((source/'protocol.json').read_text());weight=protocol['weights'][arm]
cfg,dc,ds,decode=data_contract();model=cfg.model.load(model_lib.restore_params(CHECKPOINT/'params',dtype=jnp.bfloat16))
assert base_hash(model)['sha256']==registry['base_hash']
install_count_condition(model,seed=42);assert sha(weight['path'])==weight['sha256'];l2.load(model,weight['path']);model.eval()
frozen=l2.digest(nnx.state(model,l2.train_filter()));sample=nnx_utils.module_jit(model.sample_actions)
policy=MME_VLA_Policy(model,seed=7,transforms=[*dc.data_transforms.inputs,transforms.Normalize(dc.norm_stats,use_quantiles=dc.use_quantile_norm),*dc.model_transforms.inputs],output_transforms=[decode],norm_stats=dc.norm_stats,use_quantiles=dc.use_quantile_norm)
def batch_sample(key,obs,**kwargs):
    obs=jax.tree.map(lambda a:jnp.repeat(a,8,axis=0),obs)
    return sample(key,obs,noise=jnp.repeat(kwargs['noise'],8,axis=0),num_steps=10)[:1]
policy._sample_actions=batch_sample
results={}
for case in protocol['cases']:
    offset=case['offset']
    if offset%16:continue
    dest=out/case['id'];capture=json.loads((dest/'capture.json').read_text());frames=np.load(dest/'frames.npz')
    row=next(r for r in registry['holdout'] if r['id']==1239);ep=row['episode'];t=row['t'];raw=ds[row['sample_index']]
    p=copy.copy(policy);buf=MemoryBuffer(num_views=p.config.num_views,img_emb_dim=p.mem_buffer.img_emb_dim,pos_emb_dim=p.mem_buffer.pos_emb_dim,state_emb_dim=p.mem_buffer.state_emb_dim)
    buf.vision_enc=p._vision_encode;buf.pos_emb_dict=p.mem_buffer.pos_emb_dict
    def feature(i):return np.load(DATA/'features'/f'episode_{ep}'/f'token_emb_{i}.npy',allow_pickle=True).item()
    buf._history_feats[t]=feature(t)
    def gather(ids):
        assert max(ids)<=p.step_idx
        return {i:feature(i) if i<=t else buf._history_feats[i] for i in ids}
    buf.default_history_feats_gather_fn=gather;p.mem_buffer=buf;p.step_idx=t;p.exec_start_idx=30;p._rng=jax.random.key(case['seed'])
    for i in range(0,offset,16):
        p._rng,_=jax.random.split(p._rng)
        buf.add_buffer(frames['front'][i:i+16,None],frames['state'][i:i+16],list(range(t+i+1,t+i+17)));p.step_idx+=16
    key=jax.random.key(case['seed'])
    if offset:key=jax.random.fold_in(key,offset//16)
    p._sample_kwargs={'noise':jax.random.normal(key,(1,20,32))}
    obs={'observation/image':frames['front'][-1] if offset else raw['image'],'observation/wrist_image':frames['wrist'] if offset else raw['wrist_image'],
        'observation/state':frames['state'][-1] if offset else raw['state'],'prompt':raw['prompt'],'count_k':np.int32(10),'decision_active':np.bool_(True)}
    transformed=p._input_transform(p._prepare_history(copy.deepcopy(obs)))
    h=hashlib.sha256()
    for value in jax.tree.leaves(transformed):h.update(np.asarray(value).tobytes())
    actions=p.infer(obs)['actions'];ref=np.array([s['raw'] for s in capture['archived']['steps']]);difference=float(np.max(abs(actions[:len(ref)]-ref)))
    results[case['id']]=dict(view_sha=capture['fork']['view_sha'],input_sha=h.hexdigest(),noise_sha=hashlib.sha256(np.asarray(p._sample_kwargs['noise']).tobytes()).hexdigest(),commands=actions.tolist(),
        reproduction_max_abs=difference if arm==case['arm'] else None)
    print('PREDICTED',arm,case['id'],'same_source_difference',results[case['id']]['reproduction_max_abs'],flush=True)
assert sha(weight['path'])==weight['sha256'] and l2.digest(nnx.state(model,l2.train_filter()))==frozen
write_json(out/f'prediction_{arm}.json',results)
write_json(out/f'integrity_{arm}.json',dict(checkpoint=weight,parameters_unchanged=True,no_optimizer=True))
