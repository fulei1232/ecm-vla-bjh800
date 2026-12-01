import hashlib
import json
from pathlib import Path

ROOT=Path('/media/fulei/fuleivla/ecm_vla')
RUN=ROOT/'runs/harvestmem_v3_S2_count_state_20261116'
OLD=ROOT/'runs/harvestmem_v3_S2_count_stop_20261116'

def main():
    spec=json.loads((OLD/'spec.json').read_text())
    original=Path(spec['assets_dir'])/'robomme/norm_stats.json'
    stats=json.loads(original.read_text())
    action_stats=json.dumps(stats['norm_stats']['actions'],sort_keys=True)
    for key,direction in [('q01',-1),('q99',1)]:
        for joint in range(7):stats['norm_stats']['state'][key][joint]+=direction*.15
    assert json.dumps(stats['norm_stats']['actions'],sort_keys=True)==action_stats
    assets=RUN/'assets/robomme';assets.mkdir(parents=True,exist_ok=True)
    (assets/'norm_stats.json').write_text(json.dumps(stats,indent=2))
    (RUN/'state_range_change.json').write_text(json.dumps({'joint_state_margin_rad':.15,
        'action_statistics_unchanged':True,'original_norm_sha256':hashlib.sha256(original.read_bytes()).hexdigest(),
        'new_norm_sha256':hashlib.sha256((assets/'norm_stats.json').read_bytes()).hexdigest()},indent=2))
    spec.update(arm='k0_count_state_range',checkpoint_base_dir=str(RUN/'ckpt'),assets_dir=str(RUN/'assets'),
                model_input={'discrete_state_input':True,'max_token_len':128},
                notes='Enable current proprioception in PI0.5; expand only joint-state quantile bounds by 0.15 rad to avoid saturation at rest. Action statistics unchanged. Preserve all 624 existing samples and 32/absolute history. No scene, stopping rule, labels or collection changes. Initialization is original single-layout checkpoint 399.')
    spec['train'].update(steps=400,save_interval=400,peak_lr=2.5e-5,decay_lr=2.5e-6)
    (RUN/'spec.json').write_text(json.dumps(spec,indent=2))
    serve=(ROOT/'scripts/overnight_r12/serve.py').read_text()
    serve=serve.replace("p.add_argument('--checkpoint', required=True)","p.add_argument('--checkpoint', required=True)\n    p.add_argument('--seed', type=int, default=7)")
    serve=serve.replace('entry.Args(seed=7, port=a.port,','entry.Args(seed=a.seed, port=a.port,')
    before='            result = original_reset()'
    assert serve.count(before)==1
    serve=serve.replace(before,"            seed_file = a.context.with_suffix('.seed.json')\n            if seed_file.exists():\n                policy._seed = int(json.loads(seed_file.read_text())['seed'])\n"+before)
    (RUN/'serve_seeded.py').write_text(serve)
    files=list(json.loads((OLD/'source_hashes.json').read_text()))+[
        str(ROOT/'scripts/overnight_r12/serve.py'),str(RUN/'assets/robomme/norm_stats.json'),
        str(RUN/'spec.json'),str(RUN/'serve_seeded.py')]
    (RUN/'source_hashes.json').write_text(json.dumps({p:hashlib.sha256(Path(p).read_bytes()).hexdigest() for p in files},indent=2))
    print(json.dumps(spec),flush=True)

if __name__=='__main__':main()
