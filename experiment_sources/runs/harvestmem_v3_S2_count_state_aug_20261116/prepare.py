import hashlib
import json
from pathlib import Path
ROOT=Path('/media/fulei/fuleivla/ecm_vla')
OLD=ROOT/'runs/harvestmem_v3_S2_count_state_20261116'
RUN=ROOT/'runs/harvestmem_v3_S2_count_state_aug_20261116'

def main():
    spec=json.loads((OLD/'spec.json').read_text())
    spec.update(arm='k0_count_state_aug',checkpoint_base_dir=str(RUN/'ckpt'),
                init_checkpoint=str(OLD/'ckpt/mme_vla_suite/k0_count_state_range/399'),
                state_reference_augmentation={'seed':42,'probability':.75,'sigma_rad':.04,'clip_rad':.10},
                notes='Training-only state/reference noise for existing samples in all phases. Raw absolute goals, images, histories and gripper state unchanged. No collection, scene, ending-rule or inference correction changes.')
    spec['train'].update(steps=240,save_interval=240)
    (RUN/'spec.json').write_text(json.dumps(spec,indent=2))
    (RUN/'serve_seeded.py').write_text((OLD/'serve_seeded.py').read_text())
    files=[p for p in json.loads((OLD/'source_hashes.json').read_text()) if p not in (str(OLD/'spec.json'),str(OLD/'serve_seeded.py'))]
    files += [str(RUN/'spec.json'),str(RUN/'serve_seeded.py'),str(RUN/'state_reference_augmentation.py')]
    (RUN/'source_hashes.json').write_text(json.dumps({p:hashlib.sha256(Path(p).read_bytes()).hexdigest() for p in files},indent=2))
    print(json.dumps(spec),flush=True)

if __name__=='__main__':main()
