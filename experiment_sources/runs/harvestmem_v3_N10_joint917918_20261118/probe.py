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
    for offset in pr['offsets']:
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
seeds=[7,37,101,202,303,404,37,37];results=[]
for arm in ['recovery','control','initial']:
    path=source/'checkpoints'/f'{arm}_400.npz';assert sha(path)==hashes[arm]
    load_adapter(model,path);model.eval();sample=nnx_utils.module_jit(model.sample_actions)
    for (event,offset),obs in inputs.items():
        noise=jnp.stack([jax.random.normal(jax.random.fold_in(jax.random.key(s),offset//16),(20,32)) for s in seeds])
        for gate in ([True,False] if arm=='recovery' else [True]):
            condition=obs if gate else dataclasses.replace(obs,decision_active=jnp.zeros(8,bool))
            a=np.asarray(sample(jax.random.key(1),condition,noise=noise,num_steps=10))
            decoded=[decode(dict(state=np.asarray(obs.state[j]).copy(),actions=a[j].copy()))['actions'].tolist() for j in range(6)]
            results.append(dict(event=event,offset=offset,arm=arm,gate=gate,seeds=seeds[:6],commands=decoded))
    print('PROBED',arm,flush=True)
assert base_hash(model)==before
write_json(out/'probes.json',dict(results=results,hashes=hashes,base=before))
