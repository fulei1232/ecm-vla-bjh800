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
bank=[];continues=[];short=[];full=[];records=[]
for row in spec['train']:
    raw=ds[row['sample_index']];t=row['t'];ep=row['episode']
    old=json.loads((FROZEN/'teachers'/f"event_{row['id']:04d}.json").read_text())
    initial=[{**copy.deepcopy(raw),'actions':np.asarray([s['command'] for s in old['pair'][i]['steps']],np.float32),
              'count_k':np.int32(9+i),'decision_active':np.bool_(True)} for i in range(2)]
    tx=transform_dataset(initial,dc);reference=[tx[i] for i in range(2)]
    continues.append(len(bank));bank.append(reference[0]);records.append(dict(event=row['id'],k=9,offset=0,valid=20))
    short.append(len(bank));bank.append(reference[1]);records.append(dict(event=row['id'],k=10,offset=0,valid=20))
    path=RUN/'teachers'/f"event_{row['id']:04d}.json";teacher=json.loads(path.read_text())
    assert teacher['native_finish'] and sha(path.with_suffix('.npz'))==teacher['frames_sha256']
    frames=np.load(path.with_suffix('.npz'));commands=np.asarray([s['command'] for s in teacher['steps']],np.float32)
    p=copy.copy(policy);buf=MemoryBuffer(num_views=policy.config.num_views,img_emb_dim=policy.mem_buffer.img_emb_dim,pos_emb_dim=policy.mem_buffer.pos_emb_dim,state_emb_dim=policy.mem_buffer.state_emb_dim)
    buf.vision_enc=policy._vision_encode;buf.pos_emb_dict=policy.mem_buffer.pos_emb_dict;buf._history_feats[t]=feature(ep,t)
    def gather(ids):
        assert max(ids)<=p.step_idx
        return {i:feature(ep,i) if i<=t else buf._history_feats[i] for i in ids}
    buf.default_history_feats_gather_fn=gather;p.mem_buffer=buf;p.step_idx=t;p.exec_start_idx=30
    ids=[]
    for offset in teacher['query_offsets']:
        if offset:
            start=offset-15
            buf.add_buffer(frames['front'][start:offset+1,None],frames['state'][start:offset+1],list(range(t+start,t+offset+1)))
            p.step_idx=t+offset
        valid=min(20,len(commands)-offset);actions=commands[offset:offset+20]
        if valid<20:actions=np.concatenate([actions,np.repeat(actions[-1:],20-valid,axis=0)])
        obs={'observation/image':frames['front'][offset],'observation/wrist_image':frames['wrist'][offset],
             'observation/state':frames['state'][offset],'prompt':raw['prompt'],'count_k':np.int32(10),'decision_active':np.bool_(True),'actions':actions.copy()}
        sample=p._input_transform(p._prepare_history(obs))
        if offset==0:
            assert jax.tree.structure(sample)==jax.tree.structure(reference[1])
            assert all(np.array_equal(a,b) for a,b in zip(jax.tree.leaves(sample),jax.tree.leaves(reference[1])))
            ids.append(short[-1])
        else:
            ids.append(len(bank));bank.append(sample);records.append(dict(event=row['id'],k=10,offset=offset,valid=valid))
        physical=output(dict(state=np.asarray(sample['state']).copy(),actions=np.asarray(sample['actions']).copy()))['actions']
        assert np.max(abs(physical-actions))<1e-5,(row['id'],offset,float(np.max(abs(physical-actions))))
    full.append(ids)
    print('PREPARED',row['id'],[(records[i]['offset'],records[i]['valid']) for i in ids],flush=True)
assert base_hash(model)==before
assert len(continues)==len(short)==len(full)==8 and all(len(x)>=2 for x in full)
payload=dict(samples=bank,continues=continues,short=short,full=full,records=records)
path=RUN/'samples/bank.pkl';assert not path.exists();path.write_bytes(pickle.dumps(payload,protocol=5))
write_json(RUN/'samples/audit.json',dict(records=records,continues=continues,short=short,full=full,sha256=sha(path),base_before=before,base_after=base_hash(model),initial_exact=True,no_future_history=True,unexecuted_tail_masked=True))
print('PREPARED_ALL',len(bank),flush=True)
