"""Reuse the old bank; append expert labels with the actual causal model prefix."""
from common import *
import copy,pickle
import numpy as np
import jax,jax.numpy as jnp
from openpi import transforms
from openpi.models import model as model_lib
from mme_vla_suite.policies.policy import MME_VLA_Policy
from mme_vla_suite.shared.mem_buffer import MemoryBuffer

spec=json.loads((RUN/'protocol.json').read_text());old=Path(spec['old_run'])
cfg,dc,ds,output=data_contract()
model=cfg.model.load(model_lib.restore_params(CHECKPOINT/'params',dtype=jnp.bfloat16));model.eval()
assert base_hash(model)['sha256']==spec['base_hash']
policy=MME_VLA_Policy(model,transforms=[*dc.data_transforms.inputs,transforms.Normalize(dc.norm_stats,use_quantiles=dc.use_quantile_norm),*dc.model_transforms.inputs],output_transforms=[output],norm_stats=dc.norm_stats,use_quantiles=dc.use_quantile_norm)
old_audit=json.loads((old/'samples/audit.json').read_text());assert sha(old/'samples/bank.pkl')==old_audit['sha256']
bank=pickle.loads((old/'samples/bank.pkl').read_bytes());samples=bank['samples'];records=bank['records'];old_count=len(records)
groups={}
for path in sorted((RUN/'teachers').glob('case_*.json')):
    meta=json.loads(path.read_text())
    if meta['native_finish']:groups.setdefault(meta['source'],[]).append((path,meta))

def buffer():
    b=MemoryBuffer(num_views=policy.config.num_views,img_emb_dim=policy.mem_buffer.img_emb_dim,pos_emb_dim=policy.mem_buffer.pos_emb_dim,state_emb_dim=policy.mem_buffer.state_emb_dim)
    b.vision_enc=policy._vision_encode;b.pos_emb_dict=policy.mem_buffer.pos_emb_dict
    return b

def encode(b,front,state,frame_ids,absolute_ids):
    images=np.asarray(front[frame_ids],np.uint8)[:,None];states=np.asarray(state[frame_ids],np.float32);n=len(frame_ids)
    assert 0<n<=16 and len(absolute_ids)==n
    if n<16:
        images=np.concatenate([images,np.repeat(images[-1:],16-n,0)]);states=np.concatenate([states,np.repeat(states[-1:],16-n,0)])
    b.add_buffer(images,states,absolute_ids)

for source,teachers in groups.items():
    source=Path(source);meta=json.loads((source/'result.json').read_text())
    assert sha(source/'frames.npz')==meta['frames_sha256']
    with np.load(source/'frames.npz') as prefix:
        front=prefix['front'];states=prefix['state'];base=buffer();last=max(m['start_t'] for _,m in teachers)
        for first in range(0,last+1,16):
            ids=list(range(first,min(first+16,last+1)));encode(base,front,states,ids,ids)
    for path,m in teachers:
        row=m['row'];t=m['start_t'];assert row['split']=='train'
        assert row['layout_sha256'] not in {r['layout_sha256'] for r in spec['fresh']}
        assert sha(path.with_suffix('.npz'))==m['frames_sha256']
        with np.load(path.with_suffix('.npz')) as frames:
            front,wrist,state=frames['front'],frames['wrist'],frames['state']
        assert np.max(abs(state[0,:7]-np.asarray(m['start']['q'][:7])))<1e-6
        commands=np.asarray([x['command'] for x in m['steps']],np.float32)
        p=copy.copy(policy);b=buffer();p.mem_buffer=b;p.step_idx=t;p.exec_start_idx=30
        def gather(ids):
            assert max(ids)<=p.step_idx
            return {i:base._history_feats[i] if i<=t else b._history_feats[i] for i in ids}
        b.default_history_feats_gather_fn=gather
        for j in range(0,len(commands),16):
            if j:
                ids=list(range(j-15,j+1));encode(b,front,state,ids,[t+i for i in ids]);p.step_idx=t+j
            valid=min(20,len(commands)-j);actions=commands[j:j+20]
            if valid<20:actions=np.concatenate([actions,np.repeat(actions[-1:],20-valid,0)])
            obs={'observation/image':front[j],'observation/wrist_image':wrist[j],'observation/state':state[j],
                 'prompt':m['prompt'],'count_k':np.int32(row['N']),'decision_active':np.bool_(True),'actions':actions.copy()}
            sample=p._input_transform(p._prepare_history(obs))
            physical=output(dict(state=np.asarray(sample['state']).copy(),actions=np.asarray(sample['actions']).copy()))['actions']
            assert np.max(abs(physical-actions))<1e-5
            samples.append(sample);records.append(dict(event=row['id'],episode=row['episode'],N=row['N'],layout=row['layout_sha256'],kind='model_stop',label='stop',offset=j,valid=valid,
                start_t=t,phase=m['phase'],teacher=str(path),teacher_offset=j,source=str(source)))
        print('PREPARED_NATIVE',m['pair_id'],t,len(commands),'samples',len(samples),flush=True)
assert len(records)>old_count
from sampling import Sampler,OriginalSampler
original=OriginalSampler(records[:old_count]);covered=Sampler(records,arm='coverage')
new_exposures=0
for i in range(spec['updates']):
    a,k=original.batch(i);b,l=covered.batch(i)
    assert a[:8]==b[:8] and k==l
    assert [records[x]['N'] for x in a]==[records[x]['N'] for x in b]
    assert all(records[x]['label']=='stop' for x in b[8:])
    new_exposures+=sum(x>=old_count for x in b)
dest=RUN/'arms/coverage/samples';path=dest/'bank.pkl'
path.write_bytes(pickle.dumps(dict(samples=samples,records=records),protocol=5))
write_json(dest/'audit.json',dict(sha256=sha(path),count=len(samples),records=records,old_count=old_count,new_count=len(records)-old_count,train_only=True,
    old_bank_sha256=old_audit['sha256'],paired_continue_exact_all_updates=True,count_and_N_exact_all_updates=True,new_stop_exposures=new_exposures))
write_json(RUN/'samples/summary.json',dict(old_samples=old_count,new_samples=len(records)-old_count,new_Ns=sorted({r['N'] for r in records[old_count:]}),
    new_layouts=len({r['layout'] for r in records[old_count:]}),new_stop_exposures=new_exposures,continue_and_count_inputs_exact=True))
print('BANK_COMPLETE',len(records),new_exposures,flush=True)
