"""Read all saved camera bytes, verify causal handoffs, publish supplemental data."""
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from itertools import repeat
import hashlib
import json
from pathlib import Path
from zipfile import ZipFile
import numpy as np

ROOT=Path('/media/fulei/fuleivla/ecm_vla/runs/memharvest_v33_dagger_r1_1000_20261126')


def validate_episode(marker,prepared):
    folder=marker.parent
    meta=json.loads(marker.read_text())
    assert json.loads((folder/'isolation-audit.json').read_text())['passed']
    assert meta['success'] and meta['expert_labels_only'] and meta['handoff_state_exact']
    assert meta['detached']==[meta['target']] and meta['basket_confirmed_gt']
    assert not meta['hard_contacts'] and meta['rest_error_rad']<.05
    assert meta['controlled_touchdown'] and meta['release_floor_supported'] and meta['post_open_descent_m']<.006
    assert meta['heldout_distance_mm']>=20
    with ZipFile(folder/'expert.npz') as z:
        assert z.testzip() is None
    with np.load(folder/'expert.npz',allow_pickle=False) as raw, np.load(folder/'handoff.npz',allow_pickle=False) as h:
        n=meta['records']
        assert raw['expert_mask'].all() and raw['expert_mask'].shape==(n,)
        assert np.array_equal(raw['qpos'][0],h['qpos']) and np.array_equal(raw['qvel'][0],h['qvel'])
        assert np.array_equal(raw['eq_active'][0],h['eq_active'])
        assert np.isclose(raw['time_s'][0],0) and np.allclose(np.diff(raw['time_s']),.1,atol=1e-8)
        for key,shape,dtype in [('environment_rgb',(n,480,640,3),np.uint8),
                               ('environment_depth_z_m',(n,480,640),np.float32),
                               ('wrist_rgb',(n,256,256,3),np.uint8)]:
            a=raw[key]
            assert a.shape==shape and a.dtype==dtype
            assert np.isfinite(a).all()
            if key=='environment_depth_z_m':
                assert a.min()>0
            else:
                assert np.all(np.ptp(a[:,::16,::16],axis=(1,2,3))>1)
        for key in ('state','action'):
            assert raw[key].shape==(n,8) and raw[key].dtype==np.float32 and np.isfinite(raw[key]).all()
        motion=np.load(folder/'expert.motion.npy',mmap_mode='r',allow_pickle=False)
        rgb=np.load(folder/'expert.rgb.npy',mmap_mode='r',allow_pickle=False)
        assert motion.shape==(n,2,8) and rgb.shape==(n,2,256,256,3)
        assert np.array_equal(motion[:,0],raw['state']) and np.array_equal(motion[:,1],raw['action'])
        assert np.array_equal(rgb[:,1],raw['wrist_rgb'])
    episode=meta['id']
    for extension in ('rgb.npy','motion.npy'):
        link=prepared/f'{episode}.{extension}'
        source=folder/f'expert.{extension}'
        if not link.exists():
            link.symlink_to(source)
        assert link.resolve()==source.resolve()
    record=dict(episode=episode,kind='S',scene=meta['scene'],target=meta['target'],frames=n,
                source='dagger_round_1',intervention=meta['intervention']['reason'],raw=str(folder/'expert.npz'))
    (prepared/f'{episode}.json').write_text(json.dumps(record,indent=2)+'\n')
    print('VERIFIED',episode,n,flush=True)
    return record,meta


def validate(root=ROOT):
    goal=json.loads((root/'protocol.json').read_text())['accepted_goal']
    prepared=root/'prepared'
    prepared.mkdir(exist_ok=True)
    records=[]
    rows=[]
    with ProcessPoolExecutor(max_workers=32) as pool:
        checked=list(pool.map(validate_episode,sorted(root.glob('episodes/*/accepted.json')),repeat(prepared)))
    records=[x[0] for x in checked]
    rows=[x[1] for x in checked]
    rejected=[json.loads(p.read_text()) for p in root.glob('episodes/*/rejected.json')]
    report=dict(status='COMPLETED' if len(records)==goal else 'PARTIAL',episodes={'S':len(records),'R':0},
                frames={'S':sum(r['frames'] for r in records),'R':0},records=records,
                camera_fields=['environment_rgb','environment_depth_z_m','wrist_rgb'],
                scenes=dict(Counter(r['scene'] for r in records)),targets=dict(Counter(r['target'] for r in records)),
                interventions=dict(Counter(r['intervention'] for r in records)),
                rejected=len(rejected),rejection_categories=dict(Counter(r['reason'].split(':')[0] for r in rejected)),
                shift_mm_range=[min((r['shift_mm'] for r in rows),default=None),max((r['shift_mm'] for r in rows),default=None)],
                heldout_min_distance_mm=min((r['heldout_distance_mm'] for r in rows),default=None),
                max_post_open_descent_mm=max((r['post_open_descent_m']*1000 for r in rows),default=None),
                new_training_started=False,learner_checkpoint=20000,
                limitations=['one intervention aggregation round; no retraining yet',
                             'accepted expert continuations only; failures retained separately',
                             'supplemental S dataset; mix with original S/R dataset for training'])
    hashes={str(p.relative_to(root/'source')):hashlib.sha256(p.read_bytes()).hexdigest()
            for p in (root/'source').rglob('*.py') if '__pycache__' not in p.parts}
    report['source_sha256']=hashes
    for path in (prepared/'validated.json',root/'validation.json'):
        temp=path.with_suffix('.part')
        temp.write_text(json.dumps(report,ensure_ascii=False,indent=2)+'\n')
        temp.replace(path)
    print(json.dumps({k:v for k,v in report.items() if k not in ('records','source_sha256')},ensure_ascii=False,indent=2))


if __name__=='__main__':
    validate()
