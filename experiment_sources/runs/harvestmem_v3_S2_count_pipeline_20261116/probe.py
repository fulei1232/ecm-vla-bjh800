"""Matched training tensors, flow losses and sampled actions at Count transitions."""
import argparse
import copy
import hashlib
import inspect
import json
from pathlib import Path
import sys
import textwrap
import types

import jax
import jax.numpy as jnp
import numpy as np

ROOT=Path('/media/fulei/fuleivla/ecm_vla')
OLD=ROOT/'runs/harvestmem_v3_S2_count_single_balanced_20261116'
RUN=ROOT/'runs/harvestmem_v3_S2_count_pipeline_20261116'
sys.path[:0]=[str(ROOT/'scripts'),str(ROOT/'src')]
import finetune_event_keyframes as train
from memory_management import event_keyframes as ek
from mme_vla_suite.training.dataset import RoboMMEDataset
from mme_vla_suite.models.config.utils import get_history_config
from mme_vla_suite.models.integration.history_observation import HistAugObservation
from mme_vla_suite.models.integration import history_pi0
from openpi import transforms
from openpi.models import model as model_lib
from openpi.shared import nnx_utils
from openpi.training.data_loader import transform_dataset

POINTS=[30,31,34,38,46,60,85,164,165,168,172,180,200,297,310,324]


def fingerprint(value):
    x=np.asarray(value)
    return {'shape':list(x.shape),'dtype':str(x.dtype),'sha256':hashlib.sha256(np.ascontiguousarray(x).tobytes()).hexdigest()}


def load_samples(legacy_worker_history=False):
    spec=json.loads((OLD/'spec.json').read_text())
    original_sampler=RoboMMEDataset.prepare_frame_sampling
    train.install_sampler(ek.KeyframeConfig(**spec['sampler']),spec['dataset'],spec['temporal_index'])
    if legacy_worker_history:
        RoboMMEDataset.prepare_frame_sampling=original_sampler
    config=train.train_config(spec)
    dc=config.data.create(config.assets_dirs,config.model)
    ds=RoboMMEDataset(spec['dataset'],dc,get_history_config(config.model.history_config),20)
    tx=transform_dataset(ds,dc)
    weighted=json.loads((OLD/'dataset/meta/source_indices.json').read_text())
    inverse={old:i for i,(old,_) in enumerate(weighted)}
    output=transforms.compose([*dc.model_transforms.outputs,transforms.Unnormalize(dc.norm_stats,use_quantiles=True),*dc.data_transforms.outputs])
    rows=[];raws=[];samples=[]
    audit_index={30:0,85:1,164:2,297:3,324:4}
    for t in POINTS:
        idx=inverse[t-30]
        raw=ds[idx]
        original=raw['actions'].copy()
        sample=tx[idx]
        recovered=output({'state':sample['state'].copy(),'actions':sample['actions'].copy()})['actions']
        error=float(np.abs(recovered-original).max())
        assert error<1e-6,(t,error)
        mismatches=[]
        if t in audit_index:
            audit=json.loads((OLD/'evaluation/trained_seed7/inference_audit'/f'infer_{audit_index[t]:03d}.json').read_text())
            for key in ('static_image_emb','static_pos_emb','static_state_emb','static_mask'):
                if fingerprint(raw[key])!=audit['history_inputs'][key]:mismatches.append(key)
        rows.append({'timestep':t,'category':weighted[idx][1],'roundtrip_max_error':error,
                     'history_vs_live_mismatched_fields':mismatches,'normalized_target_absmax':float(np.abs(sample['actions'][:,:8]).max()),
                     'expert_motion_rad':float(np.abs(original[:16,:7]-raw['state'][:7]).mean()),
                     'normalized_actions_sha256':fingerprint(sample['actions'])['sha256']})
        raws.append(raw);samples.append(sample)
    batch=jax.tree.map(lambda *xs:jnp.asarray(np.stack(xs)),*samples)
    return config,dc,output,rows,raws,HistAugObservation.from_dict(batch),batch['actions']


def loss_details_method():
    source=textwrap.dedent(inspect.getsource(history_pi0.HistoryPi0.compute_loss))
    needle='return jnp.mean(jnp.square(v_t - u_t), axis=-1), stats'
    assert source.count(needle)==1
    source=source.replace('train: bool = False,','train: bool = False, force_time: float = -1.0,')
    source=source.replace('time_expanded = time[..., None, None]',
                          'time = jnp.where(force_time >= 0, force_time, time)\n    time_expanded = time[..., None, None]')
    source=source.replace(needle,'return jnp.square(v_t - u_t), time, x_t - time_expanded * v_t')
    namespace=dict(vars(history_pi0))
    exec(compile(source,'<diagnostic_loss>','exec'),namespace)
    return namespace['compute_loss']


def cached_velocity_method():
    source=textwrap.dedent(inspect.getsource(history_pi0.HistoryPi0.sample_actions))
    needle='num_steps: int | at.Int[at.Array, ""] = 10,'
    assert source.count(needle)==1
    source=source.replace(needle,needle+'\n    initial_time: float = 0.5,')
    needle='return x_t + dt * v_t, time + dt'
    assert source.count(needle)==1
    source=source.replace(needle,'return v_t')
    end=source.index('    x_0, _ = jax.lax.while_loop')
    source=source[:end]+'    return step((noise, initial_time))\n'
    namespace=dict(vars(history_pi0))
    exec(compile(source,'<cached_velocity_diagnostic>','exec'),namespace)
    return namespace['sample_actions']


def live_observation(model,dc,raws,rows):
    from memory_management.policy_adapter import install_temporal_index
    from mme_vla_suite.policies.policy import MME_VLA_Policy
    sys.path[:0]=[str(ROOT/'scripts/harvestmem_v3'),str(Path(history_pi0.__file__).parents[4]/'examples/robomme')]
    from open_loop import _load_replay
    from utils import pack_buffer
    policy=MME_VLA_Policy(model,seed=7,norm_stats=dc.norm_stats,use_quantiles=True,
        transforms=[*dc.data_transforms.inputs,transforms.Normalize(dc.norm_stats,use_quantiles=True),*dc.model_transforms.inputs])
    install_temporal_index(policy,'order')
    policy.mem_buffer.get_frame_sampling_indices=lambda t,budget,tokens:ek.select(np.full(int(t)+1,10.),int(t),ek.KeyframeConfig(frames=16,events=0))[0]
    replay=_load_replay(ROOT/'results/harvestmem_v3_S1/replays/train_clean/count/ep0_attempt0')
    frames=replay['frames'][:max(POINTS)+1]
    for first in range(0,len(frames),64):
        part=frames[first:first+64]
        policy.add_buffer(pack_buffer([f['front'] for f in part],[f['state'] for f in part],30 if first==0 else 0))
    samples=[]
    for row,raw in zip(rows,raws):
        t=row['timestep'];policy.step_idx=t
        selected=policy.mem_buffer.get_frame_sampling_indices(t,512,16)
        assert max(selected)<=t
        inputs=policy._prepare_history({'observation/image':raw['image'],'observation/wrist_image':raw['wrist_image'],
            'observation/state':raw['state'],'prompt':raw['prompt']})
        diffs={}
        for k in ('static_image_emb','static_pos_emb','static_state_emb','static_mask'):
            delta=np.asarray(inputs[k],dtype=float)-np.asarray(raw[k],dtype=float)
            diffs[k]={'max_abs':float(np.abs(delta).max()),'rms':float(np.sqrt(np.mean(delta**2)))}
        row['train_vs_live_history_differences']=diffs
        samples.append(policy._input_transform(inputs))
    batch=jax.tree.map(lambda *xs:jnp.asarray(np.stack(xs)),*samples)
    return HistAugObservation.from_dict(batch)


def main():
    p=argparse.ArgumentParser()
    p.add_argument('--label',required=True)
    p.add_argument('--checkpoint',required=True,type=Path)
    p.add_argument('--dtype',choices=('float32','bfloat16'),required=True)
    p.add_argument('--prepare-only',action='store_true')
    p.add_argument('--legacy-worker-history',action='store_true')
    a=p.parse_args()
    out=RUN/a.label;out.mkdir(exist_ok=True,parents=True)
    cfg,dc,output,rows,raws,obs,actions=load_samples(a.legacy_worker_history)
    result={'label':a.label,'checkpoint':str(a.checkpoint),'dtype':a.dtype,'model_module':history_pi0.__file__,'rows':rows,
            'history_mode':'legacy_worker_32_absolute' if a.legacy_worker_history else 'intended_16_order'}
    (out/'result.json').write_text(json.dumps(result,indent=2))
    print('TENSORS_READY',json.dumps(rows),flush=True)
    if a.prepare_only:return
    model=cfg.model.load(model_lib.restore_params(a.checkpoint/'params',dtype=getattr(jnp,a.dtype)))
    model.eval()
    details=nnx_utils.module_jit(types.MethodType(loss_details_method(),model),static_argnames=('train',))
    official=nnx_utils.module_jit(model.compute_loss,static_argnames=('train',))
    key=jax.random.key(41)
    raw_loss,_,_=details(key,obs,actions,train=False)
    official_loss,_=official(key,obs,actions,train=False)
    check=float(jnp.max(jnp.abs(raw_loss.mean(-1)-official_loss)))
    assert check<1e-6,check
    result['loss_instrumentation_max_error']=check
    for label,train_mode,force_time in [('eval_random',False,-1.),('train_random',True,-1.),('t005',False,.05),('t050',False,.5),('t095',False,.95)]:
        losses=[];denoised=[];times=[]
        for seed in (41,42,43,44):
            loss,t,x0=details(jax.random.key(seed),obs,actions,train=train_mode,force_time=force_time)
            losses.append(np.asarray(loss));denoised.append(np.asarray(x0));times.append(np.asarray(t))
        mse=np.mean(losses,axis=0)
        for i,row in enumerate(rows):
            row[label]={'all32_mse':float(mse[i].mean()),'joints7_mse':float(mse[i,:,:7].mean()),
                        'gripper_mse':float(mse[i,:,7].mean()),'padding24_mse':float(mse[i,:,8:].mean()),
                        'first16_joints_mse':float(mse[i,:16,:7].mean()),'times':[float(t[i]) for t in times]}
        (out/'result.json').write_text(json.dumps(result,indent=2))
        print('LOSSES',label,flush=True)
    if a.label in ('entry_fit_bfloat16','fit_actual_training'):
        _,noise_key,_=jax.random.split(jax.random.key(41),3)
        noise_for_loss=jax.random.normal(noise_key,actions.shape)
        xt=.5*noise_for_loss+.5*actions
        _,_,x0=details(jax.random.key(41),obs,actions,train=False,force_time=.5)
        train_velocity=(xt-x0)/.5
        cached=nnx_utils.module_jit(types.MethodType(cached_velocity_method(),model))
        cached_velocity=cached(jax.random.key(41),obs,noise=xt,initial_time=.5)
        delta=np.asarray(cached_velocity-train_velocity)
        result['training_vs_cached_inference_velocity']={'max_abs':float(np.abs(delta).max()),
            'rms':float(np.sqrt(np.mean(delta**2))),
            'training_forward_mse':float(np.mean(np.asarray(train_velocity-(noise_for_loss-actions))**2)),
            'cached_forward_mse':float(np.mean(np.asarray(cached_velocity-(noise_for_loss-actions))**2))}
        print('CACHE_PARITY',json.dumps(result['training_vs_cached_inference_velocity']),flush=True)
    sample=nnx_utils.module_jit(model.sample_actions)
    _,sample_rng=jax.random.split(jax.random.key(7))
    # Batch noise differs from batch-one inference; retain explicit noise for exact per-frame comparison.
    noise=jax.random.normal(sample_rng,(1,20,32))
    noise=jnp.repeat(noise,len(rows),axis=0)
    pred=np.asarray(sample(sample_rng,obs,noise=noise))
    np.savez(out/'tensors.npz',target=np.asarray(actions),prediction=pred,noise=np.asarray(noise))
    for i,row in enumerate(rows):
        physical=output({'state':np.asarray(obs.state[i]).copy(),'actions':pred[i].copy()})['actions']
        expert=raws[i]['actions'];state=raws[i]['state']
        row.update(sample_motion_rad=float(np.abs(physical[:16,:7]-state[:7]).mean()),
                   sample_mae_rad=float(np.abs(physical[:16,:7]-expert[:16,:7]).mean()),
                   sample_gripper_mae=float(np.abs(physical[:16,7]-expert[:16,7]).mean()),
                   prediction=physical.tolist())
    if a.label=='serve_bfloat16':
        live=live_observation(model,dc,raws,rows)
        live_pred=np.asarray(sample(sample_rng,live,noise=noise))
        live_loss,_,_=details(jax.random.key(41),live,actions,train=False)
        for i,row in enumerate(rows):
            physical=output({'state':np.asarray(live.state[i]).copy(),'actions':live_pred[i].copy()})['actions']
            row.update(live_sample_motion_rad=float(np.abs(physical[:16,:7]-raws[i]['state'][:7]).mean()),
                       live_sample_mae_rad=float(np.abs(physical[:16,:7]-raws[i]['actions'][:16,:7]).mean()),
                       live_loss_all32=float(np.asarray(live_loss[i]).mean()),live_prediction=physical.tolist())
    result['completed']=True
    (out/'result.json').write_text(json.dumps(result,indent=2))
    print('COMPLETE',a.label,flush=True)


if __name__=='__main__':main()
