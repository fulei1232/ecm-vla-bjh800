"""Two deployed frozen policies on the identical causal query, one arm per process."""
import copy,importlib.util,json,sys,time
from pathlib import Path
import jax,jax.numpy as jnp,numpy as np
from common import *
from openpi import transforms
from openpi.models import model as model_lib
from openpi.shared import nnx_utils
from mme_vla_suite.policies.policy import MME_VLA_Policy
from mme_vla_suite.shared.mem_buffer import MemoryBuffer
from memory_management.count_condition import install_count_condition
import l2
out=Path(__file__).resolve().parent
protocol=json.loads((out/'protocol.json').read_text());arm='l2'
run=Path(protocol[arm]);registry=json.loads((run/'protocol.json').read_text())
cfg,dc,ds,decode=data_contract();model=cfg.model.load(model_lib.restore_params(CHECKPOINT/'params',dtype=jnp.bfloat16))
assert base_hash(model)['sha256']==registry['base_hash']
install_count_condition(model,seed=42)
ckpt=run/'checkpoints'/('control_400.npz' if arm=='l1' else 'l2_400.npz')
assert sha(ckpt)==protocol['weights'][arm]
if arm=='l1':
    spec=importlib.util.spec_from_file_location('recorded_feedback',run/'scripts/feedback.py')
    mod=importlib.util.module_from_spec(spec);spec.loader.exec_module(mod)
    mod.install_feedback(model,dc,protocol['rest'],False);load_adapter(model,ckpt)
else:l2.load(model,ckpt)
model.eval();sample=nnx_utils.module_jit(model.sample_actions)
policy=MME_VLA_Policy(model,seed=7,transforms=[*dc.data_transforms.inputs,transforms.Normalize(dc.norm_stats,use_quantiles=dc.use_quantile_norm),*dc.model_transforms.inputs],output_transforms=[decode],norm_stats=dc.norm_stats,use_quantiles=dc.use_quantile_norm)
def batch_sample(key,obs,**kwargs):
    obs=jax.tree.map(lambda a:jnp.repeat(a,8,axis=0),obs)
    return sample(key,obs,noise=jnp.repeat(kwargs['noise'],8,axis=0),num_steps=10)[:1]
policy._sample_actions=batch_sample
results={}
for c in (v for v in protocol['cases'] if v['id']=='l2_917_37_64'):
    dest=out/'noise_917_37_64';offset=c['offset']
    while not (dest/'capture.json').exists():
        if (dest/'capture_failed').exists():raise RuntimeError(c['id'])
        time.sleep(2)
    fork=json.loads((dest/'capture.json').read_text())
    row=next(x for x in registry['train'] if x['id']==c['event'])
    ep=row['episode'];t=row['t'];raw=ds[row['sample_index']];frames=np.load(dest/'frames.npz')
    p=copy.copy(policy);buf=MemoryBuffer(num_views=p.config.num_views,img_emb_dim=p.mem_buffer.img_emb_dim,pos_emb_dim=p.mem_buffer.pos_emb_dim,state_emb_dim=p.mem_buffer.state_emb_dim)
    buf.vision_enc=p._vision_encode;buf.pos_emb_dict=p.mem_buffer.pos_emb_dict
    def feature(i):return np.load(DATA/'features'/f'episode_{ep}'/f'token_emb_{i}.npy',allow_pickle=True).item()
    buf._history_feats[t]=feature(t)
    def gather(ids):
        assert max(ids)<=p.step_idx
        return {i:feature(i) if i<=t else buf._history_feats[i] for i in ids}
    buf.default_history_feats_gather_fn=gather;p.mem_buffer=buf;p.step_idx=t;p.exec_start_idx=30
    p._rng=jax.random.key(c['seed'])
    for i in range(0,offset,16):
        p._rng,_=jax.random.split(p._rng)
        buf.add_buffer(frames['front'][i:i+16,None],frames['state'][i:i+16],list(range(t+i+1,t+i+17)));p.step_idx+=16
    query=fork['branches']['model'][0]['t']//16
    assert query==offset//16 and offset%16==0 and np.max(abs(frames['state'][-1,:7]-np.asarray(fork['fork']['facts']['q'][:7])))<1e-6
    obs={'observation/image':frames['front'][-1],'observation/wrist_image':frames['wrist'],'observation/state':frames['state'][-1],'prompt':raw['prompt'],'count_k':np.int32(10),'decision_active':np.bool_(True)}
    rng=p._rng
    for seed in (37,7,101,202,303,404):
        p._rng=rng
        key=jax.random.fold_in(jax.random.key(seed),query)
        p._sample_kwargs={'noise':jax.random.normal(key,(1,20,32))}
        actions=p.infer(obs)['actions'];ref=np.array([s['raw'] for s in fork['branches']['model']])
        results[str(seed)]=dict(view_sha=fork['fork']['image_state_sha'],commands=actions.tolist(),
            reproduction_max_arm_rad=float(np.max(abs(actions[:len(ref),:7]-ref[:,:7]))) if seed==37 else None)
write_json(out/'noise_917_37_64/predictions.json',results)
assert sha(ckpt)==protocol['weights'][arm]
