"""Index-only, full-trajectory balanced fitting for one existing Count layout."""
import collections
import hashlib
import json
from pathlib import Path
import pickle
import random

ROOT = Path('/media/fulei/fuleivla/ecm_vla')
RUN = ROOT/'runs/harvestmem_v3_S2_count_single_balanced_20261116'
SOURCE = ROOT/'data/harvestmem_v3_dataset_20261110'


def category(row):
    if row['grounded_subgoal'] == 'return to rest and hold still':
        assert row['n_picked_so_far'] == 2
        return 'stop'
    if row['phase'] == 'reach':
        if row['n_picked_so_far'] == 0: return 'start'
        if row['n_picked_so_far'] == 1: return 'continue'
    return 'manipulation'


def balanced_indices(groups):
    assert set(groups) == {'start','continue','stop','manipulation'}
    assert all(groups.values())
    length = max(map(len,groups.values()))
    rng = random.Random(42)
    weighted = []
    for bucket, values in sorted(groups.items()):
        values = list(values)
        rng.shuffle(values)
        weighted.extend((values[i % len(values)], bucket) for i in range(length))
    rng.shuffle(weighted)
    assert collections.Counter(b for _,b in weighted) == {b:length for b in groups}
    assert {i for i,_ in weighted} == {i for v in groups.values() for i in v}
    return weighted


def main():
    assert not (RUN/'dataset').exists(), 'Never overwrite a prepared run'
    RUN.mkdir(parents=True,exist_ok=True)
    dataset=RUN/'dataset'
    for part in ('data','meta','features'): (dataset/part).mkdir(parents=True)
    (dataset/'assets').symlink_to(SOURCE/'assets',target_is_directory=True)
    all_episodes=json.loads((SOURCE/'meta/episodes.json').read_text())
    episodes=[all_episodes[i] for i in (0,100)]
    groups=collections.defaultdict(list)
    source_rows={}
    manifests=[]
    for e,folder in zip(episodes,('train_clean','train_dart')):
        assert e['task']=='FruitCount' and e['n_pick']==2
        replay=ROOT/'results/harvestmem_v3_S1/replays'/folder/'count'/f"ep{e['train_episode']}_attempt0"
        result=json.loads((replay/'result.json').read_text())
        assert result['N']==2 and result['r12_layout_seed']==4100000
        manifests.append(result['slot_geometry'])
        gt=[json.loads(x) for x in (replay/'demo_gt.jsonl').read_text().splitlines()]
        assert len(gt)==e['timesteps']
        for offset in range(e['exec_samples']):
            t=offset+e['exec_start_idx']; old=e['first_sample']+offset
            row=gt[t]
            assert row['timestep']==t
            with (SOURCE/f'data/{old}.pkl').open('rb') as f: sample=pickle.load(f)
            assert int(sample['step_idx'].item())==t and int(sample['epis_idx'].item())==e['global_episode']
            assert sample['actions'].shape==(20,8)
            bucket=category(row)
            groups[bucket].append(old)
            source_rows[old]={'global_episode':e['global_episode'],'timestep':t,'phase':row['phase'],
                              'n_picked_so_far':row['n_picked_so_far'],'category':bucket}
        name=f"episode_{e['global_episode']}"
        (dataset/'features'/name).symlink_to(SOURCE/'features'/name,target_is_directory=True)
    assert manifests[0]==manifests[1], 'DART must use the same physical layout'
    assert len(source_rows)==624
    weighted=balanced_indices(groups)
    for new,(old,_) in enumerate(weighted):
        (dataset/f'data/{new}.pkl').symlink_to(SOURCE/f'data/{old}.pkl')
    stats={'execution_samples':len(weighted),'total_samples':len(weighted)}
    (dataset/'meta/stats.json').write_text(json.dumps(stats,indent=2))
    (dataset/'meta/source_episodes.json').write_text(json.dumps(episodes,indent=2))
    (dataset/'meta/source_indices.json').write_text(json.dumps(weighted))
    manifest={'layout_seed':4100000,'N':2,'raw_unique_samples':624,
              'original_category_counts':{b:len(v) for b,v in groups.items()},
              'weighted_category_counts':dict(collections.Counter(b for _,b in weighted)),
              'source_rows':source_rows,'all_original_execution_samples_retained':True,
              'scene_and_termination_changed':False}
    (dataset/'meta/build.json').write_text(json.dumps(manifest,indent=2))
    spec=json.loads((ROOT/'runs/harvestmem_v3_S2_diagnostic_fit_20261116/spec.json').read_text())
    spec.update(arm='k0_count_balanced',dataset=str(dataset),assets_dir=str(dataset/'assets'),
                checkpoint_base_dir=str(RUN/'ckpt'),notes='Same Count N=2 layout; full clean+DART trajectories; four equally sampled phase groups; no scene, end-rule, planner or forced-stop changes. Fresh optimizer, EMA disabled for short fitting.')
    spec['train'].update(steps=400,warmup_steps=20,ema_decay=None,save_interval=400,num_workers=8)
    (RUN/'spec.json').write_text(json.dumps(spec,indent=2))
    serve=(ROOT/'scripts/overnight_r12/serve.py').read_text()
    assert serve.count("p.add_argument('--checkpoint', required=True)")==1
    assert serve.count('entry.Args(seed=7, port=a.port,')==1
    seeded=serve.replace("p.add_argument('--checkpoint', required=True)","p.add_argument('--checkpoint', required=True)\n    p.add_argument('--seed', type=int, default=7)")
    seeded=seeded.replace('entry.Args(seed=7, port=a.port,','entry.Args(seed=a.seed, port=a.port,')
    (RUN/'serve_seeded.py').write_text(seeded)
    watched=[ROOT/'scripts/harvestmem_v3/eval_episode.py',ROOT/'scripts/harvestmem_v3/open_loop.py',
             ROOT/'fruit_picking/task_v2_env.py',ROOT/'fruit_picking/task_v2_spec.py',
             ROOT/'scripts/finetune_event_keyframes.py',SOURCE/'assets/robomme/norm_stats.json']
    (RUN/'source_hashes.json').write_text(json.dumps({str(p):hashlib.sha256(p.read_bytes()).hexdigest() for p in watched},indent=2))
    print(json.dumps({k:v for k,v in manifest.items() if k!='source_rows'},indent=2))


if __name__=='__main__':main()
