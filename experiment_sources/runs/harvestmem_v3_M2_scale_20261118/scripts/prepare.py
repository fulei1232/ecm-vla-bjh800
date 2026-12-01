from common import *
import copy,pickle
import numpy as np
import jax,jax.numpy as jnp
from openpi import transforms
from openpi.models import model as model_lib
from mme_vla_suite.policies.policy import MME_VLA_Policy
from mme_vla_suite.shared.mem_buffer import MemoryBuffer

spec=json.loads((RUN/'protocol.json').read_text());cfg,dc,ds,output=data_contract()
model=cfg.model.load(model_lib.restore_params(CHECKPOINT/'params',dtype=jnp.bfloat16));model.eval()
assert base_hash(model)['sha256']==spec['base_hash']
policy=MME_VLA_Policy(model,transforms=[*dc.data_transforms.inputs,transforms.Normalize(dc.norm_stats,use_quantiles=dc.use_quantile_norm),*dc.model_transforms.inputs],output_transforms=[output],norm_stats=dc.norm_stats,use_quantiles=dc.use_quantile_norm)
raw_transform=transforms.compose([*dc.repack_transforms.inputs,*dc.data_transforms.inputs,transforms.Normalize(dc.norm_stats,use_quantiles=dc.use_quantile_norm),*dc.model_transforms.inputs])
features={}
def feature(ep,t):
    if (ep,t) not in features:features[ep,t]=np.load(DATA/'features'/f'episode_{ep}'/f'token_emb_{t}.npy',allow_pickle=True).item()
    return features[ep,t]
samples=[];records=[]
def add(sample,row,kind,label,offset,valid,**extra):
    assert row['split']=='train' and row['id']!=1239
    assert bool(sample['decision_active']) and 0<=int(sample['count_k'])<=10
    samples.append(sample);records.append(dict(event=row['id'],episode=row['episode'],N=row['N'],layout=row['layout_sha256'],kind=kind,label=label,offset=offset,valid=valid,**extra))

legacy=pickle.loads((BASELINE/'samples/bank.pkl').read_bytes())
exposure=json.loads((BASELINE/'results/control_400_training.json').read_text())['exposures']
old_rows={r['id']:r for r in spec['regression']}
for i,n in enumerate(exposure):
    if n:
        record=legacy['records'][i];add(legacy['samples'][i],old_rows[record['event']],'legacy','continue' if record['k']==9 else 'stop',record['offset'],record['valid'],weight=n)
del legacy

for row in spec['native_continue']:
    raw=copy.deepcopy(ds[row['sample_index']]);raw.update(count_k=np.int32(row['k']),decision_active=np.bool_(True))
    add(raw_transform(raw),row,'native_continue','continue',0,20)
print('NATIVE_CONTINUE',len(spec['native_continue']),flush=True)

def add_trajectory(meta,path,kind):
    row=meta['row'];ep=row['episode'];t=row['t'];start=meta.get('offset',0)
    frames=np.load(path);commands=np.asarray([x['command'] for x in meta['steps']],np.float32);raw=ds[row['sample_index']]
    assert sha(path)==meta['frames_sha256']
    p=copy.copy(policy);buf=MemoryBuffer(num_views=policy.config.num_views,img_emb_dim=policy.mem_buffer.img_emb_dim,pos_emb_dim=policy.mem_buffer.pos_emb_dim,state_emb_dim=policy.mem_buffer.state_emb_dim)
    buf.vision_enc=policy._vision_encode;buf.pos_emb_dict=policy.mem_buffer.pos_emb_dict;buf._history_feats[t]=feature(ep,t)
    def gather(ids):
        assert max(ids)<=p.step_idx
        return {i:feature(ep,i) if i<=t else buf._history_feats[i] for i in ids}
    buf.default_history_feats_gather_fn=gather;p.mem_buffer=buf;p.step_idx=t;p.exec_start_idx=30
    for offset in range(start,start+len(commands),16):
        while p.step_idx<t+offset:
            a=p.step_idx-t+1;b=a+16
            buf.add_buffer(frames['front'][a:b,None],frames['state'][a:b],list(range(t+a,t+b)));p.step_idx+=16
        j=offset-start;valid=min(20,len(commands)-j);actions=commands[j:j+20];actions=np.concatenate([actions,np.repeat(actions[-1:],20-valid,axis=0)])
        obs={'observation/image':raw['image'] if offset==0 else frames['front'][offset],'observation/wrist_image':raw['wrist_image'] if offset==0 else frames['wrist'][offset],'observation/state':raw['state'] if offset==0 else frames['state'][offset],
            'prompt':raw['prompt'],'count_k':np.int32(row['N']),'decision_active':np.bool_(True),'actions':actions.copy()}
        sample=p._input_transform(p._prepare_history(obs))
        physical=output(dict(state=np.asarray(sample['state']).copy(),actions=np.asarray(sample['actions']).copy()))['actions']
        assert np.max(abs(physical-actions))<1e-5
        add(sample,row,kind,'stop',offset,valid,teacher=str(path),teacher_offset=j)

for i,row in enumerate(spec['train']):
    path=RUN/'teachers'/f"event_{row['id']:04d}.json";meta=json.loads(path.read_text())
    if meta['continue_teacher']['usable']:
        raw=copy.deepcopy(ds[row['sample_index']]);raw.update(actions=np.asarray([x['command'] for x in meta['continue_teacher']['steps']],np.float32),count_k=np.int32(row['N']-1),decision_active=np.bool_(True))
        add(raw_transform(raw),row,'paired_continue','continue',0,20)
    if meta['stop_teacher']['native_finish']:add_trajectory(dict(row=row,**meta['stop_teacher']),path.with_suffix('.npz'),'full_stop')
    if (i+1)%20==0:print('PREPARE',i+1,len(spec['train']),'samples',len(samples),flush=True)
for path in sorted((RUN/'deviations').glob('*.json')):
    meta=json.loads(path.read_text())
    if meta['native_finish']:add_trajectory(meta,path.with_suffix('.npz'),'recovery')
assert set(r['N'] for r in records)==set(range(2,11))
assert not ({r['layout'] for r in records}&{r['layout_sha256'] for r in spec['fresh']})
path=RUN/'samples/bank.pkl';path.write_bytes(pickle.dumps(dict(samples=samples,records=records),protocol=5))
write_json(RUN/'samples/audit.json',dict(sha256=sha(path),count=len(samples),records=records,source_checkpoint=spec['initial_sha256'],train_only=True))
print('BANK_READY',len(samples),path.stat().st_size,flush=True)
