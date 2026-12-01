import copy
import hashlib
import json
from pathlib import Path
import pickle
import numpy as np

ROOT=Path('/media/fulei/fuleivla/ecm_vla')
OLD=ROOT/'runs/harvestmem_v3_S2_count_state_20261116'
RUN=ROOT/'runs/harvestmem_v3_S2_count_absolute_20261116'

def main():
    spec=json.loads((OLD/'spec.json').read_text())
    indices=json.loads((Path(spec['dataset'])/'meta/source_indices.json').read_text())
    unique=sorted({i for i,_ in indices})
    assert len(unique)==624
    actions=[]
    for i in unique:
        with (ROOT/f'data/harvestmem_v3_dataset_20261110/data/{i}.pkl').open('rb') as f:
            row=pickle.load(f)
        actions.append(np.asarray(row['actions']))
    actions=np.concatenate(actions,axis=0).astype(np.float64)
    original=json.loads((Path(spec['assets_dir'])/'robomme/norm_stats.json').read_text())
    stats=copy.deepcopy(original)
    for name,values in [('mean',actions.mean(0)),('std',actions.std(0)),('q01',np.quantile(actions,.01,axis=0)),('q99',np.quantile(actions,.99,axis=0))]:
        stats['norm_stats']['actions'][name][:7]=values[:7].tolist()
    assert stats['norm_stats']['state']==original['norm_stats']['state']
    assert all(stats['norm_stats']['actions'][k][7]==original['norm_stats']['actions'][k][7] for k in original['norm_stats']['actions'])
    assert np.all(np.asarray(stats['norm_stats']['actions']['q99'])-stats['norm_stats']['actions']['q01']>1e-5)
    assets=RUN/'assets/robomme';assets.mkdir(parents=True)
    (assets/'norm_stats.json').write_text(json.dumps(stats,indent=2))
    (RUN/'normalization_change.json').write_text(json.dumps({'unique_existing_samples':len(unique),'raw_actions':len(actions),
        'before':original['norm_stats']['actions'],'after':stats['norm_stats']['actions'],
        'state_stats_unchanged':True,'gripper_stats_unchanged':True,'raw_action_labels_unchanged':True},indent=2))
    spec.update(arm='k0_count_absolute',checkpoint_base_dir=str(RUN/'ckpt'),
        init_checkpoint=str(OLD/'ckpt/mme_vla_suite/k0_count_state_range/399'),assets_dir=str(RUN/'assets'),
        action_representation='absolute_joint',notes='Predict recorded absolute joint targets directly; normalize using the same 624 existing samples. State input and complete history retained. No reference augmentation, scene, task instruction, termination, controller or raw label changes. No collection.')
    spec['train'].update(steps=400,save_interval=400,peak_lr=5e-5,decay_lr=5e-6)
    (RUN/'spec.json').write_text(json.dumps(spec,indent=2))
    server=(ROOT/'scripts/overnight_r12/serve.py').read_text()
    server=server.replace("    p.add_argument('--checkpoint', required=True)","    p.add_argument('--checkpoint', required=True)\n    p.add_argument('--seed',type=int,default=7)")
    server=server.replace('            result = original_reset()',"            seed_file=a.context.with_suffix('.seed.json')\n            if seed_file.exists(): policy._seed=int(json.loads(seed_file.read_text())['seed'])\n            result = original_reset()")
    server=server.replace('entry.Args(seed=7,','entry.Args(seed=a.seed,')
    (RUN/'serve_seeded.py').write_text(server)
    files=[p for p in json.loads((OLD/'source_hashes.json').read_text()) if p not in (str(OLD/'spec.json'),str(OLD/'serve_seeded.py'))]
    files += [str(RUN/'spec.json'),str(RUN/'serve_seeded.py'),str(assets/'norm_stats.json'),str(ROOT/'src/memory_management/action_representation.py')]
    (RUN/'source_hashes.json').write_text(json.dumps({p:hashlib.sha256(Path(p).read_bytes()).hexdigest() for p in files},indent=2))
    print(json.dumps(spec),flush=True)

if __name__=='__main__':main()
