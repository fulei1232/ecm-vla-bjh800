import copy,pickle
from common import *
import numpy as np
import jax,jax.numpy as jnp
from openpi import transforms
from openpi.models import model as model_lib
from openpi.training.data_loader import transform_dataset
from mme_vla_suite.policies.policy import MME_VLA_Policy
from mme_vla_suite.shared.mem_buffer import MemoryBuffer
from memory_management.count_condition import install_count_condition

spec=json.loads((RUN/'protocol.json').read_text())
cfg,dc,ds,output=data_contract()
model=cfg.model.load(model_lib.restore_params(CHECKPOINT/'params',dtype=jnp.bfloat16));model.eval()
before=base_hash(model);assert before['sha256']==spec['base_hash']
install_count_condition(model,seed=42);load_adapter(model,Path(spec['initial_checkpoint']))
policy=MME_VLA_Policy(model,transforms=[*dc.data_transforms.inputs,transforms.Normalize(dc.norm_stats,use_quantiles=dc.use_quantile_norm),*dc.model_transforms.inputs],output_transforms=[output],norm_stats=dc.norm_stats,use_quantiles=dc.use_quantile_norm)
features={}
def feature(ep,t):
    if (ep,t) not in features:features[ep,t]=np.load(DATA/'features'/f'episode_{ep}'/f'token_emb_{t}.npy',allow_pickle=True).item()
    return features[ep,t]
source=LAST/'samples/bank.pkl'
assert sha(source)==json.loads((LAST/'samples/audit.json').read_text())['sha256']
payload=pickle.loads(source.read_bytes());samples=payload['samples'];records=payload['records']
recovery={row['id']:[] for row in spec['train']}
for path in sorted((RUN/'teachers').glob('*.npz')):
    meta=json.loads(path.with_suffix('.json').read_text())
    assert sha(path)==meta['file_sha'] and meta['native_hold']==40
    row=next(r for r in spec['train'] if r['id']==meta['event'])
    t=row['t'];ep=row['episode'];raw=ds[row['sample_index']];offset=meta['offset']
    frames=np.load(path);commands=frames['commands']
    p=copy.copy(policy);buf=MemoryBuffer(num_views=policy.config.num_views,img_emb_dim=policy.mem_buffer.img_emb_dim,pos_emb_dim=policy.mem_buffer.pos_emb_dim,state_emb_dim=policy.mem_buffer.state_emb_dim)
    buf.vision_enc=policy._vision_encode;buf.pos_emb_dict=policy.mem_buffer.pos_emb_dict;buf._history_feats[t]=feature(ep,t)
    def gather(ids):
        assert max(ids)<=p.step_idx
        return {i:feature(ep,i) if i<=t else buf._history_feats[i] for i in ids}
    buf.default_history_feats_gather_fn=gather;p.mem_buffer=buf;p.step_idx=t;p.exec_start_idx=30
    for end in range(16,offset+1,16):
        start=end-15
        buf.add_buffer(frames['front'][start:end+1,None],frames['state'][start:end+1],list(range(t+start,t+end+1)))
        p.step_idx=t+end
    assert len(frames['state'])==offset+1
    valid=len(commands);assert 0<valid<=20
    actions=np.concatenate([commands,np.repeat(commands[-1:],20-valid,axis=0)])
    obs={'observation/image':frames['front'][-1],'observation/wrist_image':frames['wrist'],'observation/state':frames['state'][-1],
         'prompt':raw['prompt'],'count_k':np.int32(10),'decision_active':np.bool_(True),'actions':actions.copy()}
    sample=p._input_transform(p._prepare_history(obs))
    physical=output(dict(state=np.asarray(sample['state']).copy(),actions=np.asarray(sample['actions']).copy()))['actions']
    assert np.max(abs(physical-actions))<1e-5
    recovery[row['id']].append(len(samples));samples.append(sample)
    records.append(dict(event=row['id'],k=10,offset=offset,valid=valid,source='actual_deviation',rollout_seed=meta['seed']))
assert sum(map(len,recovery.values()))==12 and base_hash(model)==before
payload['recovery']=recovery
path=RUN/'samples/bank.pkl';path.write_bytes(pickle.dumps(payload,protocol=5))
write_json(RUN/'samples/audit.json',dict(sha256=sha(path),source_sha=sha(source),recovery=recovery,records=records))
