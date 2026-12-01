"""One frozen model; independent causal history and noise stream per rollout."""
import copy,time,traceback
from multiprocessing.connection import Listener
from common import *
import numpy as np
import jax,jax.numpy as jnp
from flax import nnx
from openpi import transforms
from openpi.models import model as model_lib
from openpi.shared import nnx_utils
from mme_vla_suite.policies.policy import MME_VLA_Policy
from mme_vla_suite.shared.mem_buffer import MemoryBuffer
from memory_management.count_condition import install_count_condition
from mme_vla_suite.models.integration.history_observation import HistAugObservation

spec=json.loads((RUN/'protocol.json').read_text())
assert sha(spec['adapter'])==spec['adapter_sha256']
cfg,dc,ds,output=data_contract()
model=cfg.model.load(model_lib.restore_params(CHECKPOINT/'params',dtype=jnp.bfloat16))
before=base_hash(model);assert before['sha256']==spec['base_hash']
install_count_condition(model,seed=42);load_adapter(model,Path(spec['adapter']));model.eval()
def adapter_hash():
    h=hashlib.sha256();count=0
    for path,value in jax.tree_util.tree_flatten_with_path(nnx.state(model.count_condition,nnx.Param).to_pure_dict())[0]:
        value=np.asarray(value);h.update(str(path).encode());h.update(value.tobytes());count+=value.size
    assert count==69024
    return dict(sha256=h.hexdigest(),parameters=count)
adapter_before=adapter_hash()
sample=nnx_utils.module_jit(model.sample_actions)
policy=MME_VLA_Policy(model,seed=7,
    transforms=[*dc.data_transforms.inputs,transforms.Normalize(dc.norm_stats,use_quantiles=dc.use_quantile_norm),*dc.model_transforms.inputs],
    output_transforms=[output],norm_stats=dc.norm_stats,use_quantiles=dc.use_quantile_norm)
def batch_sample(key,obs,**kwargs):
    obs=jax.tree.map(lambda a:jnp.repeat(a,8,axis=0),obs)
    noise=jnp.repeat(kwargs['noise'],8,axis=0)
    return sample(key,obs,noise=noise,num_steps=10)[:1]
policy._sample_actions=batch_sample
sessions={};prefix={};audits=[]

def feature(ep,t):
    key=(ep,t)
    if key not in prefix:
        prefix[key]=np.load(DATA/'features'/f'episode_{ep}'/f'token_emb_{t}.npy',allow_pickle=True).item()
    return prefix[key]

def reset(req):
    sid=int(req['worker']);pair=spec['pairs'][int(req['pair_id'])];k=int(req['k']);assert k in (9,10)
    row=pair['row'];t=row['t'];ep=row['episode']
    p=copy.copy(policy)
    buf=MemoryBuffer(num_views=policy.config.num_views,img_emb_dim=policy.mem_buffer.img_emb_dim,
        pos_emb_dim=policy.mem_buffer.pos_emb_dim,state_emb_dim=policy.mem_buffer.state_emb_dim)
    buf.vision_enc=policy._vision_encode;buf.pos_emb_dict=policy.mem_buffer.pos_emb_dict
    buf._history_feats[t]=feature(ep,t)
    def gather(ids):
        assert max(ids)<=p.step_idx
        return {i:feature(ep,i) if i<=t else buf._history_feats[i] for i in ids}
    buf.default_history_feats_gather_fn=gather
    p.mem_buffer=buf;p.step_idx=t;p.exec_start_idx=30;p._rng=jax.random.key(pair['noise_seed'])
    raw=ds[row['sample_index']]
    reference=transforms.compose([*dc.repack_transforms.inputs,*dc.data_transforms.inputs,
        transforms.Normalize(dc.norm_stats,use_quantiles=dc.use_quantile_norm),*dc.model_transforms.inputs])(
            {**raw,'count_k':np.int32(k),'decision_active':np.bool_(True)})
    obs={'observation/image':raw['image'],'observation/wrist_image':raw['wrist_image'],
         'observation/state':raw['state'],'prompt':raw['prompt'],'count_k':np.int32(k),'decision_active':np.bool_(True)}
    current=p._input_transform(p._prepare_history(copy.deepcopy(obs)))
    reference.pop('actions',None)
    assert jax.tree.structure(current)==jax.tree.structure(reference)
    assert all(np.array_equal(a,b) for a,b in zip(jax.tree.leaves(current),jax.tree.leaves(reference)))
    mode=req['mode'];assert mode in spec['modes']
    sessions[sid]=dict(policy=p,pair=pair,k=k,q=0,initial=obs,mode=mode)
    return dict(reset=True,input_contract_exact=True,step=t)

def probe(session,raw,out):
    p=session['policy'];query=session['q'];seed=session['pair']['noise_seed']
    inputs=p._input_transform(p._prepare_history(copy.deepcopy(raw)))
    obs=HistAugObservation.from_dict(jax.tree.map(lambda x:jnp.repeat(jnp.asarray(x)[None],8,axis=0),inputs))
    values={};h=hashlib.sha256()
    for path,value in jax.tree_util.tree_flatten_with_path(inputs)[0]:
        h.update(str(path).encode());h.update(np.asarray(value).tobytes())
    seeds=spec['probe_seeds'];padded=seeds+[seeds[-1]]*(8-len(seeds))
    for mode in ('fixed_noise','refresh'):
        keys=[jax.random.key(s) for s in padded]
        if mode=='refresh' and query:keys=[jax.random.fold_in(k,query) for k in keys]
        noise=jnp.stack([jax.random.normal(k,(20,32)) for k in keys])
        pred=np.asarray(sample(jax.random.key(999),obs,noise=noise,num_steps=10))
        physical=[p._output_transform(dict(state=np.asarray(obs.state[i]).copy(),actions=pred[i].copy()))['actions'].tolist() for i in range(len(seeds))]
        values[mode]=physical
    if query==0:assert values['fixed_noise']==values['refresh']
    write_json(RUN/'probes'/f"pair_{session['pair']['pair_id']:03d}_q{query:03d}.json",dict(pair_id=session['pair']['pair_id'],
        event_id=session['pair']['row']['id'],trajectory_seed=seed,query=query,t=p.step_idx,current_state=np.asarray(raw['observation/state']).tolist(),
        input_sha256=h.hexdigest(),probe_seeds=seeds,predictions=values,executed_prediction=np.asarray(out['actions']).tolist(),
        executed_vs_probe_max_diff=float(abs(np.asarray(values['refresh'][seeds.index(seed)])-out['actions']).max()),
        diagnostic_only=True,not_acceptance=True))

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
    assert int(obs['count_k'])==session['k']
    if query==0:
        for key in session['initial']:assert np.array_equal(obs[key],session['initial'][key]),key
    key=jax.random.key(session['pair']['noise_seed'])
    if query and session['mode']!='fixed_noise':key=jax.random.fold_in(key,query)
    p._sample_kwargs={'noise':jax.random.normal(key,(1,20,32))}
    out=p.infer(obs)
    assert np.asarray(out['actions']).shape==(20,8) and np.isfinite(out['actions']).all()
    if query==0 and session['pair']['noise_seed'] in (7,37):
        split=session['pair']['row']['branch_split'];meta=json.loads((FROZEN/'results'/f'weighted400_{split}_predictions.json').read_text())
        idx=next(i for i,r in enumerate(meta['requests']) if r['row']['id']==session['pair']['row']['id'] and r['noise_seed']==session['pair']['noise_seed'] and r['input_k']==session['k'])
        with np.load(FROZEN/'results'/f'weighted400_{split}_predictions.npz') as old:
            diff=float(abs(out['actions']-old['commands'][idx]).max())
        audits.append(dict(pair_id=session['pair']['pair_id'],mode=session['mode'],k=session['k'],first_command_max_diff=diff,input_exact=True))
        write_json(RUN/'initial_prediction_audit.json',audits)
    if session['mode']=='refresh' and query in spec['probe_queries']:probe(session,obs,out)
    session['q']+=1
    return dict(actions=out['actions'],query=query,history_last_t=p.step_idx,infer_ms=out['infer_time_ms'])

sock=RUN/'rpc.sock';assert not sock.exists()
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
                after=base_hash(model);adapter_after=adapter_hash()
                assert after==before and adapter_before==adapter_after and sha(spec['adapter'])==spec['adapter_sha256']
                result=dict(base_before=before,base_after=after,adapter_before=adapter_before,adapter_after=adapter_after,adapter_sha256=sha(spec['adapter']),no_optimizer=True)
                write_json(RUN/'server_integrity.json',result)
            else:raise ValueError(req['op'])
            conn.send(dict(ok=True,result=result))
            if req['op']=='finish':break
        except BaseException:
            error=traceback.format_exc();print(error,flush=True);conn.send(dict(ok=False,error=error))
        finally:conn.close()
finally:listener.close();sock.unlink(missing_ok=True)
