"""Reweight existing correction windows, retaining all 624 original samples."""
import collections
import hashlib
import json
from pathlib import Path
import random

ROOT=Path('/media/fulei/fuleivla/ecm_vla')
RUN=ROOT/'runs/harvestmem_v3_S2_count_stop_20261116'
OLD=ROOT/'runs/harvestmem_v3_S2_count_single_balanced_20261116'

def groups_for(rows, window=12):
    first={}
    for row in rows.values():
        if row['category']=='stop':
            ep=row['global_episode'];first[ep]=min(first.get(ep,row['timestep']),row['timestep'])
    groups=collections.defaultdict(list)
    for index,row in rows.items():
        cat=row['category']
        if cat=='stop':
            cat='stop_correct' if row['timestep']<first[row['global_episode']]+window else 'stop_hold'
        groups[cat].append(int(index))
    return dict(groups)

def main():
    rows=json.loads((OLD/'dataset/meta/build.json').read_text())['source_rows']
    groups=groups_for(rows)
    assert {k:len(v) for k,v in groups.items()}=={'start':76,'continue':75,'manipulation':380,'stop_correct':24,'stop_hold':69}
    assert sum(map(len,groups.values()))==624
    rng=random.Random(42);weighted=[]
    for cat,idx in sorted(groups.items()):
        rng.shuffle(idx);weighted.extend((idx[i%len(idx)],cat) for i in range(380))
    rng.shuffle(weighted)
    assert {i for i,_ in weighted}==set(map(int,rows))
    ds=RUN/'dataset'
    assert not ds.exists()
    for part in ('data','meta','features'):(ds/part).mkdir(parents=True)
    source=ROOT/'data/harvestmem_v3_dataset_20261110'
    for i,(old,_) in enumerate(weighted):(ds/f'data/{i}.pkl').symlink_to(source/f'data/{old}.pkl')
    for e in (0,100):(ds/f'features/episode_{e}').symlink_to(source/f'features/episode_{e}',target_is_directory=True)
    (ds/'assets').symlink_to(source/'assets',target_is_directory=True)
    (ds/'meta/stats.json').write_text(json.dumps({'execution_samples':len(weighted),'total_samples':len(weighted)}))
    (ds/'meta/source_indices.json').write_text(json.dumps(weighted))
    manifest={'source_rows':rows,'raw_counts':{k:len(v) for k,v in groups.items()},
              'weighted_counts':dict(collections.Counter(c for _,c in weighted)),
              'all_624_rows_retained':True,'new_demonstrations':0,'scene_and_termination_changed':False,'stop_window':12}
    (ds/'meta/build.json').write_text(json.dumps(manifest,indent=2))
    spec=json.loads((OLD/'spec.json').read_text())
    spec.update(arm='k0_count_stop',dataset=str(ds),assets_dir=str(ds/'assets'),checkpoint_base_dir=str(RUN/'ckpt'),
                init_checkpoint=str(OLD/'ckpt/mme_vla_suite/k0_count_balanced/399'),temporal_index='absolute',
                notes='Same two existing complete trajectories; first 12 stop frames receive a separate sampling bucket. Corrected spawn-worker sampler, actual 32-frame absolute-time contract. No scene, labels, ending-rule or policy changes.')
    spec['sampler']['frames']=32
    spec['train'].update(steps=240,save_interval=240,num_workers=2,warmup_steps=20,peak_lr=1e-5,decay_lr=1e-6)
    (RUN/'spec.json').write_text(json.dumps(spec,indent=2))
    serve=(ROOT/'runs/harvestmem_v3_S2_count_actual_history_20261116/serve_seeded.py').read_text()
    before='            result = original_reset()'
    assert serve.count(before)==1
    serve=serve.replace(before,"            seed_file = a.context.with_suffix('.seed.json')\n            if seed_file.exists():\n                policy._seed = int(json.loads(seed_file.read_text())['seed'])\n"+before)
    (RUN/'serve_seeded.py').write_text(serve)
    watched=json.loads((ROOT/'runs/harvestmem_v3_S2_count_actual_history_20261116/source_hashes.json').read_text())
    # Record current fixed training code and unchanged environment for later checks.
    (RUN/'source_hashes.json').write_text(json.dumps({p:hashlib.sha256(Path(p).read_bytes()).hexdigest() for p in watched},indent=2))
    print(json.dumps({k:v for k,v in manifest.items() if k!='source_rows'}),flush=True)

if __name__=='__main__':main()
