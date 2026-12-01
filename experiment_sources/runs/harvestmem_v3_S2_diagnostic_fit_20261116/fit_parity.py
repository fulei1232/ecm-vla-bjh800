"""Bounded diagnostic: fixed observations, cached historical features, no rollout."""
import os
os.environ.setdefault('XLA_PYTHON_CLIENT_PREALLOCATE', 'false')
os.environ.setdefault('OPENPI_DATA_HOME', '/media/fulei/fuleivla/acm_vla/cache/openpi')
import sys, json, pickle, hashlib
from pathlib import Path
ROOT = Path('/media/fulei/fuleivla/ecm_vla')
POLICY = ROOT.parent / 'acm_vla/vendor/robomme_policy_learning'
sys.path[:0] = [str(POLICY/'src'), str(ROOT/'src')]
os.chdir(POLICY)
import numpy as np
import jax
from mme_vla_suite.policies.policy_config import create_trained_policy
from mme_vla_suite.training import config
from memory_management.event_keyframes import select, KeyframeConfig
from memory_management.policy_adapter import install_temporal_index

OUT = Path(os.environ['PROBE_OUT'])
OUT.mkdir(exist_ok=True)
DATA = ROOT/'data/harvestmem_v3_dataset_20261110'
CKPT = Path(os.environ['PROBE_CHECKPOINT'])
print('Loading K0 checkpoint; no training or environment stepping.', flush=True)
policy = create_trained_policy(config.get_config('mme_vla_suite'), CKPT, seed=7)
install_temporal_index(policy, 'order')
episodes = json.loads((DATA/'meta/episodes.json').read_text())
if os.environ.get('CHECK_ONLINE'):
    import h5py
    checks=[]
    for e in [episodes[i] for i in (0,1,200,201)]:
        images=[];states=[]
        with h5py.File(e['h5'],'r') as h:
            ep=h[next(k for k in h if k.startswith('episode_'))]
            for t in range(31):
                obs=ep[f'timestep_{t}']['obs']
                images.append(np.asarray(obs['front_rgb'][()],dtype=np.uint8))
                states.append(np.r_[obs['joint_state'][()],obs['gripper_state'][()][:1]].astype(np.float32))
        with (DATA/f"data/{e['first_sample']}.pkl").open('rb') as f: sample=pickle.load(f)
        assert np.array_equal(images[-1],sample['image']) and np.array_equal(states[-1],sample['state'])
        frames=select(np.ones(31),30,KeyframeConfig())[0]
        policy.reset()
        policy.mem_buffer.get_frame_sampling_indices=lambda *args:frames
        policy.add_buffer({'images':np.stack(images)[:,None], 'state':np.stack(states),'exec_start_idx':30})
        assert policy.step_idx==30
        raw={'observation/image':sample['image'],'observation/wrist_image':sample['wrist_image'],
             'observation/state':sample['state'],'prompt':sample['prompt'].lower()}
        online=policy._prepare_history(dict(raw))
        online_actions=policy.infer(raw)['actions']
        cached={i:np.load(DATA/f"features/episode_{e['global_episode']}/token_emb_{i}.npy",allow_pickle=True).item() for i in frames}
        policy.mem_buffer._history_feats=cached
        offline=policy._prepare_history(dict(raw))
        differences={}
        for key in ('static_image_emb','static_pos_emb','static_state_emb','static_mask'):
            a=np.asarray(online[key]);b=np.asarray(offline[key])
            af=a.astype(float);bf=b.astype(float)
            differences[key]={'equal':bool(np.array_equal(a,b)),'max_abs':float(np.max(np.abs(af-bf))),
                'mean_abs':float(np.mean(np.abs(af-bf))), 'relative_l2':float(np.linalg.norm(af-bf)/(np.linalg.norm(bf)+1e-12)),
                'cached_max_abs':float(np.max(np.abs(bf)))}
        assert differences['static_mask']['equal'] and differences['static_pos_emb']['equal'] and differences['static_state_emb']['equal']
        policy._rng=jax.random.key(7)
        cached_actions=policy.infer(raw)['actions']
        delta=online_actions[:16,:7]-sample['state'][:7]
        expert_delta=sample['actions'][:16,:7]-sample['state'][:7]
        row={'task':e['task'],'episode':e['global_episode'],'step':30,'online_vs_cached':differences,
             'policy_departure_mean_rad':float(np.abs(delta).mean()), 'cached_departure_mean_rad':float(np.abs(cached_actions[:16,:7]-sample['state'][:7]).mean()),'expert_departure_mean_rad':float(np.abs(expert_delta).mean()),
             'policy_departure_max_rad':float(np.abs(delta).max()),'expert_departure_max_rad':float(np.abs(expert_delta).max()),
             'online_cached_action_mae_rad':float(np.mean(np.abs(online_actions[:16,:7]-cached_actions[:16,:7]))),
             'online_cached_action_max_rad':float(np.max(np.abs(online_actions[:16,:7]-cached_actions[:16,:7])))}
        checks.append(row);print(json.dumps(row),flush=True)
    (OUT/'online_parity.json').write_text(json.dumps(checks,indent=2))
    print('DONE online/cached parity at four training-layout starts.',flush=True)
    sys.exit(0)
records = []
for e in [episodes[0], next(e for e in episodes if e['task']=='FruitOccludedRipe')]:
    end = e['timesteps'] - 1
    points = [30, end-40] if e['task']=='FruitCount' else [30, end//2]
    for t in points:
        sample_id = e['first_sample'] + t-e['exec_start_idx']
        with (DATA/f'data/{sample_id}.pkl').open('rb') as f:
            sample = pickle.load(f)
        assert int(sample['step_idx'].item()) == t
        assert int(sample['epis_idx'].item()) == e['global_episode']
        frames = select(np.ones(t+1), t, KeyframeConfig(events=0))[0]
        cache = {}
        for i in sorted(set(frames+[t])):
            cache[i] = np.load(DATA/f"features/episode_{e['global_episode']}/token_emb_{i}.npy", allow_pickle=True).item()
        policy.reset()
        policy.step_idx=t
        policy.exec_start_idx=30
        policy.mem_buffer._history_feats=cache
        policy.mem_buffer.get_frame_sampling_indices=lambda *args: frames
        raw = {'observation/image':sample['image'], 'observation/wrist_image':sample['wrist_image'],
               'observation/state':sample['state'], 'prompt':sample['prompt'].lower()}
        original_history=policy._prepare_history
        normal=original_history(dict(raw))
        assert normal['static_mask'].sum()==len(frames)*16
        assert np.isfinite(np.asarray(normal['static_image_emb'],dtype=np.float32)).all()
        row={'task':e['task'], 'episode':e['global_episode'],'timestep':t,'subgoal':sample['grounded_subgoal'],
             'selected_frames':frames,'valid_tokens':int(normal['static_mask'].sum()), 'conditions':{}}
        outputs={}
        for condition in ['normal','repeat','replace_old_with_current','replace_first_with_current']:
            modified=dict(normal)
            im=np.array(normal['static_image_emb'],copy=True)
            current=np.asarray(cache[t]['image_emb_4x4']).reshape(16,-1)
            if condition=='replace_old_with_current':
                for rank,fid in enumerate(frames):
                    if fid!=t: im[rank*16:(rank+1)*16]=current
            elif condition=='replace_first_with_current': im[:16]=current
            modified['static_image_emb']=im
            policy._prepare_history=lambda inputs, m=modified: {**inputs, **{k:v for k,v in m.items() if k.startswith('static_')}}
            policy._rng=jax.random.key(7)
            out=policy.infer(raw)['actions']
            outputs[condition]=out
            ref=outputs['normal'][:16,:7]
            diff=np.asarray(out[:16,:7])-ref
            expert=sample['actions'][:16,:7]
            row['conditions'][condition]={'max_action_change_rad':float(np.max(np.abs(diff))),
                'mean_action_change_rad':float(np.mean(np.abs(diff))),
                'expert_action_mae_rad':float(np.mean(np.abs(out[:16,:7]-expert))),
                'history_sha256':hashlib.sha256(im.tobytes()).hexdigest()}
        policy._prepare_history=original_history
        assert np.array_equal(outputs['normal'],outputs['repeat'])
        records.append(row)
        (OUT/'fixed_input_results.json').write_text(json.dumps(records,indent=2))
        print(json.dumps(row),flush=True)
print('DONE: 16 fixed-input calls; no environment rollout.',flush=True)
