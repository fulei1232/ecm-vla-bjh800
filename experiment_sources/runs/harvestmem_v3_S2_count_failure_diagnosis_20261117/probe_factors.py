"""Fixed-weight, fixed-observation factor probes. These are not training ablations."""
import argparse,dataclasses,hashlib,json
from pathlib import Path
import numpy as np
import jax
import jax.numpy as jnp
import flax.nnx as nnx
from openpi.shared import nnx_utils
from mme_vla_suite.models.integration.history_observation import HistAugObservation
from mme_vla_suite.models.integration.history_pi0 import HistoryPi0
from mme_vla_suite.shared.mem_buffer import MemoryBuffer
from eval_checkpoint import load_policy, Evaluator, FROZEN, REST
from count_extension import RUN as OLD, history_indices

R=Path(__file__).resolve().parent
POINTS={'early37':[30,78,94,158,186,194,206,226],
        'approach87':[30,62,78,90,94,106,118,150,198],
        'reference87':[30,62,78,90,106,166,174,198,306,330],
        'success7':[30,78,94,106,178,194,206,334,346]}

def digest_model(model):
    # Include every parameter; gradients/probes must never update weights.
    h=hashlib.sha256()
    for x in jax.tree.leaves(nnx.state(model,nnx.Param)):h.update(np.asarray(x).tobytes())
    return h.hexdigest()

def predict(policy,obs,seed):
    _,rng=jax.random.split(jax.random.key(seed))
    pred=policy._sample_actions(rng,obs)
    result=policy._output_transform({'state':np.asarray(obs.state[0]),'actions':np.asarray(pred[0])})
    return np.asarray(result['actions'])

def metrics(actions):
    e=float(abs(actions[:16,:7]-REST).max())
    return {'first16_rest_error':e,'decision':'stop' if e<=.05 else 'continue' if e>=.1 else 'ambiguous',
            'first4_actions':actions[:4].tolist(),'first16_actions':actions[:16].tolist()}

def main():
    p=argparse.ArgumentParser();p.add_argument('arm',choices=['frozen','control','count_aux']);a=p.parse_args()
    ckpt=FROZEN if a.arm=='frozen' else OLD/f'ckpt/mme_vla_suite/{a.arm}/399'
    policy,cfg=load_policy(ckpt);before=digest_model(policy._model)
    count_fn=nnx_utils.module_jit(policy._model.count_logits) if a.arm=='count_aux' else None
    rows=[];reproductions=[]
    for case,points in POINTS.items():
        p=R/'replays'/case;info=json.loads((p/'replay_audit.json').read_text());assert info['all_query_hashes_identical']
        raw=dict(np.load(p/'observations.npz'));source=Path(info['source'])
        logs={x['memory_audit']['current_step']:x for x in map(json.loads,(source/'filter_trace.jsonl').read_text().splitlines())}
        trace={x['timestep']:x for x in map(json.loads,(source/'trace.jsonl').read_text().splitlines())}
        static=np.zeros(len(raw['state']),bool)
        for t in range(1,len(static)):
            static[t]=np.max(abs(raw['state'][t]-raw['state'][t-1]))<.002 and np.mean(abs(raw['image'][t].astype(np.float32)-raw['image'][t-1]))<.5
        policy.reset()
        for t in range(30,max(points)+1,4):
            start=0 if t==30 else t-3
            policy.add_buffer({'images':raw['image'][start:t+1,None], 'state':raw['state'][start:t+1], 'exec_start_idx':30})
            if t not in points:continue
            for temporal in ['absolute','order']:
                for variant in [0,11]:
                    ids=history_indices(t,static,variant);feats={};buffer=policy.mem_buffer
                    for rank,frame in enumerate(ids):
                        item=dict(buffer._history_feats[int(frame)])
                        if temporal=='order':item['pos_emb_4x4']=buffer.pos_emb_dict['4x4'][rank:rank+1]
                        feats[rank]=item
                    image,pos,state,mask=MemoryBuffer._prepare_frame_sampling(buffer,feats,list(range(len(ids))),512,16)
                    inputs={'observation/image':raw['image'][t],'observation/wrist_image':raw['wrist_image'][t],
                            'observation/state':raw['state'][t], 'prompt':json.loads((source/'result.json').read_text())['instruction'].lower(),
                            'static_image_emb':image,'static_pos_emb':pos,'static_state_emb':policy._normalize_state(state),'static_mask':mask}
                    packed=policy._input_transform(inputs)
                    obs=HistAugObservation.from_dict(jax.tree.map(lambda x:jnp.asarray(x)[None,...],packed))
                    actions=predict(policy,obs,info['policy_seed'])
                    row={'case':case,'t':t,'temporal':temporal,'variant':variant,'actual_count':trace[t]['n_in_basket'],
                         'source_frame_ids':ids.tolist(),'current_observation_unchanged':True,**metrics(actions)}
                    if count_fn is not None:
                        logits=np.asarray(count_fn(obs))[0];row.update(count_prediction=int(logits.argmax()),count_probabilities=np.asarray(jax.nn.softmax(logits)).tolist())
                    rows.append(row)
                    native_temporal='order' if a.arm=='count_aux' else 'absolute'
                    if info['original_arm']==a.arm and temporal==native_temporal and variant==0:
                        error=float(abs(actions[:4,:7]-np.asarray(logs[t]['raw_actions'])[:,:7]).max())
                        reproductions.append({'case':case,'t':t,'first4_max_action_error_rad':error,
                            'memory_image_hash_matches':hashlib.sha256(np.asarray(image).tobytes()).hexdigest()==logs[t]['memory_audit']['image_sha256'],
                            'position_hash_matches':hashlib.sha256(np.asarray(pos).tobytes()).hexdigest()==logs[t]['memory_audit']['position_sha256']})
            print('probed',a.arm,case,t,flush=True)
    assert before==digest_model(policy._model)
    result={'arm':a.arm,'checkpoint':str(ckpt),'parameter_hash_before_after':before,'no_optimizer_updates':True,
            'interpretation':'Inference input interventions isolate sensitivity at fixed weights; they do not isolate the training effect of each package component.',
            'reproduction':reproductions,'rows':rows}
    (R/f'factor_probes_{a.arm}.json').write_text(json.dumps(result,indent=2))
    if a.arm=='count_aux':gradient_audit(policy,cfg,ckpt)

def gradient_audit(policy,cfg,ckpt):
    ev=Evaluator(policy,cfg,ckpt);meta,raw,states,gt=ev.episode(0)
    filt=nnx.All(nnx.Param,lambda path,value:bool(path) and path[0]=='mem_encoder')
    def flow(model,obs,actions):return HistoryPi0.compute_loss(model,jax.random.key(42),obs,actions,train=False)[0].mean()
    def ce(model,obs,label):return -jax.nn.log_softmax(model.count_logits(obs))[0,label]
    flow_grad=nnx.jit(nnx.value_and_grad(flow,argnums=nnx.DiffState(0,filt)))
    ce_grad=nnx.jit(nnx.value_and_grad(ce,argnums=nnx.DiffState(0,filt)))
    out=[];before=digest_model(policy._model)
    for t in [30,78,94,164,297]:
        for variant in [0,11]:
            obs=ev.observation(0,t,variant=variant)
            expert=raw['actions'][np.minimum(np.arange(t,t+20),len(raw['actions'])-1)]
            inp={'observation/image':raw['image'][t],'observation/wrist_image':raw['wrist_image'][t],
                 'observation/state':states[t],'prompt':meta['prompt'].lower(),'actions':expert}
            actions=jnp.asarray(policy._input_transform(inp)['actions'])[None]
            label=int(np.load(OLD/'episodes/0/counts.npy')[t])
            fl,fg=flow_grad(policy._model,obs,actions);cl,cg=ce_grad(policy._model,obs,jnp.asarray(label))
            x=np.concatenate([np.asarray(v,np.float32).ravel() for v in jax.tree.leaves(fg)])
            y=np.concatenate([np.asarray(v,np.float32).ravel() for v in jax.tree.leaves(cg)])*.05
            nx=float(np.linalg.norm(x));ny=float(np.linalg.norm(y))
            out.append({'episode':0,'t':t,'variant':variant,'count':label,'flow_loss':float(fl),'count_ce':float(cl),
                        'action_gradient_norm':nx,'weighted_count_gradient_norm':ny,'weighted_count_to_action_norm_ratio':ny/max(nx,1e-20),
                        'cosine':float(x@y/max(nx*ny,1e-20))})
            print('gradient',out[-1],flush=True)
    assert before==digest_model(policy._model)
    (R/'gradient_decomposition.json').write_text(json.dumps({'no_optimizer_update':True,'parameters_unchanged':True,
        'scope':'shared mem_encoder; checkpoint399; diagnostic expert points; one fixed flow-noise draw; not training-trajectory causal proof','rows':out},indent=2))

if __name__=='__main__':main()
