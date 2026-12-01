"""One frozen model; independent causal history and noise stream per rollout."""
import copy,time,traceback,pickle
from multiprocessing.connection import Listener
from common import *
import l2
import numpy as np
import jax,jax.numpy as jnp
from flax import nnx
from openpi import transforms
from openpi.models import model as model_lib
from openpi.shared import nnx_utils
from mme_vla_suite.policies.policy import MME_VLA_Policy
from mme_vla_suite.shared.mem_buffer import MemoryBuffer
from memory_management.count_condition import install_count_condition

spec=json.loads((RUN/'protocol.json').read_text())
assert sha(spec['adapter'])==spec['adapter_sha256']
cfg,dc,ds,output=data_contract()
model=cfg.model.load(model_lib.restore_params(CHECKPOINT/'params',dtype=jnp.bfloat16))
before=base_hash(model);assert before['sha256']==spec['base_hash']
model.eval();bare=nnx.merge(*nnx.split(model));original=nnx_utils.module_jit(bare.sample_actions)
install_count_condition(model,seed=42)
l2.load(model,spec['adapter']);model.eval()
def adapter_hash():return l2.digest(nnx.state(model,l2.train_filter()))
adapter_before=adapter_hash()
sample=nnx_utils.module_jit(model.sample_actions)
route_counts={'original':0,'active':0}
off_reference=None
policy=MME_VLA_Policy(model,seed=7,
    transforms=[*dc.data_transforms.inputs,transforms.Normalize(dc.norm_stats,use_quantiles=dc.use_quantile_norm),*dc.model_transforms.inputs],
    output_transforms=[output],norm_stats=dc.norm_stats,use_quantiles=dc.use_quantile_norm)
def batch_sample(key,obs,**kwargs):
    obs=jax.tree.map(lambda a:jnp.repeat(a,8,axis=0),obs)
    noise=jnp.repeat(kwargs['noise'],8,axis=0)
    global off_reference
    on=bool(np.asarray(obs.decision_active)[0]);route_counts['active' if on else 'original']+=1
    result=l2.routed(sample,original,key,obs,noise=noise,num_steps=10)[:1]
    if on:off_reference=None
    else:
        reference=np.asarray(original(key,obs,noise=noise,num_steps=10))[0]
        off_reference=output(dict(state=np.asarray(obs.state[0]).copy(),actions=reference.copy()))['actions']
    return result
policy._sample_actions=batch_sample
sessions={};prefix={};audits=[];initial_hashes={}

def feature(ep,t):
    key=(ep,t)
    if key not in prefix:
        row=next(x['row'] for x in spec['pairs'] if x['row']['episode']==ep)
        prefix[key]=np.load(Path(row.get('feature_root',DATA/'features'/f'episode_{ep}'))/f'token_emb_{t}.npy',allow_pickle=True).item()
    return prefix[key]

def reset(req):
    sid=int(req['worker']);pair=spec['pairs'][int(req['pair_id'])];k=int(req['k']);assert 0<=k<=10
    row=pair['row'];whole=bool(req.get('whole_episode'));t=0 if whole else row['t'];ep=row['episode']
    p=copy.copy(policy)
    buf=MemoryBuffer(num_views=policy.config.num_views,img_emb_dim=policy.mem_buffer.img_emb_dim,
        pos_emb_dim=policy.mem_buffer.pos_emb_dim,state_emb_dim=policy.mem_buffer.state_emb_dim)
    buf.vision_enc=policy._vision_encode;buf.pos_emb_dict=policy.mem_buffer.pos_emb_dict
    if whole:
        raw=req['raw'];buf.add_buffer(np.repeat(raw['image'][None,None],16,axis=0),np.repeat(raw['state'][None],16,axis=0),[0])
    else:buf._history_feats[t]=feature(ep,t)
    def gather(ids):
        assert max(ids)<=p.step_idx
        return {i:feature(ep,i) if i<=t and not whole else buf._history_feats[i] for i in ids}
    buf.default_history_feats_gather_fn=gather
    p.mem_buffer=buf;p.step_idx=t;p.exec_start_idx=30;p._rng=jax.random.key(pair['noise_seed'])
    if not whole:raw=pickle.loads((Path(row['raw_path']) if 'raw_path' in row else DATA/'data'/f"{row['sample_index']}.pkl").read_bytes())
    obs={'observation/image':raw['image'],'observation/wrist_image':raw['wrist_image'],
         'observation/state':raw['state'],'prompt':raw['prompt'],'count_k':np.int32(k),'decision_active':np.bool_(not whole)}
    current=obs if whole else p._input_transform(p._prepare_history(copy.deepcopy(obs)))
    matched={k:v for k,v in current.items() if k!='count_k'};h=hashlib.sha256()
    for key,value in jax.tree_util.tree_flatten_with_path(matched)[0]:
        h.update(str(key).encode());h.update(np.asarray(value).tobytes())
    pairid=int(req['pair_id'])
    if pairid in initial_hashes:assert initial_hashes[pairid]==h.hexdigest()
    else:initial_hashes[pairid]=h.hexdigest()
    sessions[sid]=dict(policy=p,pair=pair,k=k,q=0,initial=obs,whole_episode=whole)
    return dict(reset=True,input_contract_exact=not whole,fresh_matched_inputs_sha256=h.hexdigest(),causal_prefix=True,step=t,full_episode_raw_start=whole)

def infer(req):
    session=sessions[int(req['worker'])];p=session['policy'];query=session['q']
    n=len(req['images']);assert len(req['states'])==n
    assert p.step_idx+n==int(req['t'])
    # Pad encoder batches to16; only actual frames are committed, preserving time.
    if n:
        for start in range(0,n,16):
            images=np.asarray(req['images'][start:start+16],np.uint8)[:,None]
            states=np.asarray(req['states'][start:start+16],np.float32)
            m=len(images)
            if m<16:
                images=np.concatenate([images,np.repeat(images[-1:],16-m,axis=0)])
                states=np.concatenate([states,np.repeat(states[-1:],16-m,axis=0)])
            ids=list(range(p.step_idx+1,p.step_idx+17))
            p.mem_buffer.add_buffer(images,states,ids)
            for i in ids[m:]:del p.mem_buffer._history_feats[i]
            p.step_idx+=m
    assert p.step_idx==req['t']
    obs=req['obs']
    assert 0<=int(obs['count_k'])<=10
    if not session['whole_episode']:assert int(obs['count_k'])==session['k']
    if query==0 and not session['whole_episode']:
        for key in session['initial']:assert np.array_equal(obs[key],session['initial'][key]),key
    key=jax.random.key(session['pair']['noise_seed'])
    if query:key=jax.random.fold_in(key,query)
    p._sample_kwargs={'noise':jax.random.normal(key,(1,20,32))}
    out=p.infer(obs)
    assert np.asarray(out['actions']).shape==(20,8) and np.isfinite(out['actions']).all()
    assert (off_reference is None)==bool(obs['decision_active'])
    if off_reference is not None:assert np.array_equal(out['actions'],off_reference)
    session['q']+=1
    return dict(actions=out['actions'],off_reference=off_reference,query=query,history_last_t=p.step_idx,infer_ms=out['infer_time_ms'])

sock=SOCKET;assert not sock.exists()
listener=Listener(str(sock),family='AF_UNIX',authkey=b'n10-frozen-closedloop')
write_json(RUN/'server_ready.json',dict(pid=os.getpid(),base_before=before,adapter_sha256=sha(spec['adapter'])))
print('READY',flush=True)
try:
    while True:
        conn=listener.accept()
        try:
            req=conn.recv()
            if req['op']=='reset':result=reset(req)
            elif req['op']=='infer':result=infer(req)
            elif req['op']=='finish':
                after=base_hash(bare);assert after==before and sha(spec['adapter'])==spec['adapter_sha256'] and adapter_hash()==adapter_before
                result=dict(routes=route_counts,base_before=before,base_after=after,adapter_sha256=sha(spec['adapter']),no_optimizer=True,adapter_memory_unchanged=True)
                write_json(RUN/'server_integrity.json',result)
            else:raise ValueError(req['op'])
            conn.send(dict(ok=True,result=result))
            if req['op']=='finish':break
        except BaseException:
            error=traceback.format_exc();print(error,flush=True);conn.send(dict(ok=False,error=error))
        finally:conn.close()
finally:listener.close();sock.unlink(missing_ok=True)
