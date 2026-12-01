import copy,dataclasses,json,time
from pathlib import Path
from common import data_contract,base_hash,load_adapter,CHECKPOINT,DATA,sha,write_json
import jax,jax.numpy as jnp,numpy as np
from openpi import transforms
from openpi.models import model as model_lib
from openpi.shared import nnx_utils
from mme_vla_suite.policies.policy import MME_VLA_Policy
from mme_vla_suite.models.integration.history_observation import HistAugObservation
from mme_vla_suite.shared.mem_buffer import MemoryBuffer
from memory_management.count_condition import install_count_condition
out=Path(__file__).resolve().parent
pr=json.loads((out/'protocol.json').read_text());source=Path(pr['source']);spec=json.loads((source/'protocol.json').read_text())
cfg,dc,ds,decode=data_contract()
model=cfg.model.load(model_lib.restore_params(CHECKPOINT/'params',dtype=jnp.bfloat16));before=base_hash(model);assert before['sha256']==spec['base_hash']
install_count_condition(model,seed=42);load_adapter(model,Path(pr['checkpoint']));model.eval()
policy=MME_VLA_Policy(model,transforms=[*dc.data_transforms.inputs,transforms.Normalize(dc.norm_stats,use_quantiles=dc.use_quantile_norm),*dc.model_transforms.inputs],output_transforms=[decode],norm_stats=dc.norm_stats,use_quantiles=dc.use_quantile_norm)
inputs={};feature_cache={};hashes=json.loads((source/'outcome.json').read_text())['checkpoint_hashes']
for event in pr['events']:
    row=next(r for r in spec['train'] if r['id']==event);ep=row['episode'];t=row['t']
    raw=ds[row['sample_index']]
    def feature(i):
        if (ep,i) not in feature_cache:feature_cache[ep,i]=np.load(DATA/'features'/f'episode_{ep}'/f'token_emb_{i}.npy',allow_pickle=True).item()
        return feature_cache[ep,i]
    for offset in [16]:
        case=out/f'{event}_{offset}'
        while not (case/'branches.json').exists():
            if (out/'branch_status.json').exists():raise RuntimeError('Missing verified fork')
            time.sleep(2)
        frames=np.load(case/'frames.npz')
        p=copy.copy(policy);buf=MemoryBuffer(num_views=p.config.num_views,img_emb_dim=p.mem_buffer.img_emb_dim,pos_emb_dim=p.mem_buffer.pos_emb_dim,state_emb_dim=p.mem_buffer.state_emb_dim)
        buf.vision_enc=p._vision_encode;buf.pos_emb_dict=p.mem_buffer.pos_emb_dict;buf._history_feats[t]=feature(t)
        def gather(ids):
            assert max(ids)<=p.step_idx
            return {i:feature(i) if i<=t else buf._history_feats[i] for i in ids}
        buf.default_history_feats_gather_fn=gather;p.mem_buffer=buf;p.step_idx=t;p.exec_start_idx=30
        for i in range(0,offset,16):
            buf.add_buffer(frames['front'][i:i+16,None],frames['state'][i:i+16],list(range(t+i+1,t+i+17)));p.step_idx+=16
        assert p.step_idx==t+offset
        obs={'observation/image':frames['front'][-1],'observation/wrist_image':frames['wrist'],'observation/state':frames['state'][-1],'prompt':raw['prompt'],'count_k':np.int32(10),'decision_active':np.bool_(True)}
        inputs[event,offset]=HistAugObservation.from_dict(jax.tree.map(lambda a:jnp.repeat(jnp.asarray(a)[None],8,axis=0),p._input_transform(p._prepare_history(obs))))
sample=nnx_utils.module_jit(model.sample_actions)
noise=jnp.repeat(jax.random.normal(jax.random.fold_in(jax.random.key(37),1),(1,20,32)),8,axis=0)
outputs=[]
for event,other in [(917,918),(918,917)]:
    obs=inputs[event,16];donor=inputs[other,16]
    current_d=np.max(abs(np.asarray(obs.state)-np.asarray(donor.state)))
    history_d=np.max(abs(np.asarray(obs.static_state_emb)-np.asarray(donor.static_state_emb)))
    assert current_d>0 and history_d>0
    original=np.asarray(sample(jax.random.key(1),obs,noise=noise,num_steps=10))[0]
    base_abs=decode(dict(state=np.asarray(obs.state[0]).copy(),actions=original.copy()))['actions']
    physical=lambda e:np.load(out/f'{e}_16/frames.npz')['state'][-1,:7]
    for name,fields in [('current',dict(state=donor.state)),('history',dict(static_state_emb=donor.static_state_emb)),('both',dict(state=donor.state,static_state_emb=donor.static_state_emb))]:
        swapped=dataclasses.replace(obs,**fields)
        normalized=np.asarray(sample(jax.random.key(1),swapped,noise=noise,num_steps=10))[0]
        actual=decode(dict(state=np.asarray(swapped.state[0]).copy(),actions=normalized.copy()))['actions']
        expected=physical(other)-physical(event) if 'state' in fields else np.zeros(7)
        outputs.append(dict(event=event,other=other,swapped=name,normalized_current_change=float(current_d),normalized_history_change=float(history_d),
             normalized_action_max_difference=float(abs(normalized-original).max()),physical_q_change=expected.tolist(),
             physical_action_shift_error=float(abs((actual-base_abs)[:,:7]-expected[None]).max())))
assert base_hash(model)==before
write_json(out/'state_swap.json',outputs)
print(outputs,flush=True)
