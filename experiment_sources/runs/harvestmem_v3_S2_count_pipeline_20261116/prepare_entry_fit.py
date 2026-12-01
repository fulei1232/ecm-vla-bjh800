"""Correct the reach-wide sampling buckets to the observed eight-frame entry windows."""
import collections
import hashlib
import json
from pathlib import Path
import random

ROOT=Path('/media/fulei/fuleivla/ecm_vla')
OLD=ROOT/'runs/harvestmem_v3_S2_count_single_balanced_20261116'
RUN=ROOT/'runs/harvestmem_v3_S2_count_entryfit_20261116'


def classify(rows,window=8):
    starts={}
    for row in rows.values():
        if row['category'] in ('start','continue'):
            key=(row['global_episode'],row['category'])
            starts[key]=min(starts.get(key,row['timestep']),row['timestep'])
    groups=collections.defaultdict(list)
    for index,row in rows.items():
        category=row['category']
        if category in ('start','continue'):
            if row['timestep']>=starts[row['global_episode'],category]+window:category='manipulation'
        groups[category].append(int(index))
    return dict(groups),starts


def main():
    assert not (RUN/'dataset').exists()
    RUN.mkdir(exist_ok=True,parents=True)
    rows=json.loads((OLD/'dataset/meta/build.json').read_text())['source_rows']
    groups,starts=classify(rows)
    assert {k:len(v) for k,v in groups.items() if k in ('start','continue')}=={'start':16,'continue':16}
    assert sum(map(len,groups.values()))==624
    size=max(map(len,groups.values()));rng=random.Random(42);weighted=[]
    for category,values in sorted(groups.items()):
        rng.shuffle(values)
        weighted.extend((values[i%len(values)],category) for i in range(size))
    rng.shuffle(weighted)
    assert {i for i,_ in weighted}=={int(i) for i in rows}
    ds=RUN/'dataset'
    for part in ('data','features','meta'):(ds/part).mkdir(parents=True)
    source=ROOT/'data/harvestmem_v3_dataset_20261110'
    for i,(old,_) in enumerate(weighted):(ds/f'data/{i}.pkl').symlink_to(source/f'data/{old}.pkl')
    for e in (0,100):(ds/f'features/episode_{e}').symlink_to(source/f'features/episode_{e}',target_is_directory=True)
    (ds/'assets').symlink_to(source/'assets',target_is_directory=True)
    (ds/'meta/stats.json').write_text(json.dumps({'execution_samples':len(weighted),'total_samples':len(weighted)}))
    (ds/'meta/source_indices.json').write_text(json.dumps(weighted))
    manifest={'window_frames':8,'entry_start_steps':{f'{e}:{c}':t for (e,c),t in starts.items()},
              'raw_counts':{k:len(v) for k,v in groups.items()},'weighted_counts':dict(collections.Counter(c for _,c in weighted)),
              'all_624_source_rows_retained':True,'source_rows':rows,'scene_and_termination_changed':False}
    (ds/'meta/build.json').write_text(json.dumps(manifest,indent=2))
    spec=json.loads((OLD/'spec.json').read_text())
    spec.update(arm='k0_count_entry',dataset=str(ds),assets_dir=str(ds/'assets'),checkpoint_base_dir=str(RUN/'ckpt'),
                init_checkpoint=str(OLD/'ckpt/mme_vla_suite/k0_count_balanced/399'),
                notes='Correct sampling to first 8 frames of start and second reach; retain all other execution and stop samples; same scene and termination rules.')
    spec['train'].update(steps=160,save_interval=160)
    (RUN/'spec.json').write_text(json.dumps(spec,indent=2))
    (RUN/'serve_seeded.py').write_text((OLD/'serve_seeded.py').read_text())
    watched=json.loads((OLD/'source_hashes.json').read_text())
    assert all(hashlib.sha256(Path(p).read_bytes()).hexdigest()==h for p,h in watched.items())
    (RUN/'source_hashes.json').write_text(json.dumps(watched,indent=2))
    print(json.dumps({k:v for k,v in manifest.items() if k!='source_rows'},indent=2))


if __name__=='__main__':main()
