import datetime
import hashlib
import json
from pathlib import Path
ROOT=Path('/media/fulei/fuleivla/ecm_vla')
OLD=ROOT/'runs/harvestmem_v3_S2_count_inference_20261116'
RUN=ROOT/'runs/harvestmem_v3_S2_count_control_20261116'

def main():
    original=json.loads((OLD/'source_hashes.json').read_text())
    for p,h in original.items():assert hashlib.sha256(Path(p).read_bytes()).hexdigest()==h,p
    (RUN/'serve_seeded.py').write_text((OLD/'serve_seeded.py').read_text())
    settings={'policy_seeds':[7,37,87,117,137,147],
        'checkpoint':str(ROOT/'runs/harvestmem_v3_S2_count_absolute_20261116/ckpt/mme_vla_suite/k0_count_absolute/399'),
        'variants':{'fixed_chunk4':{'chunk':4,'alpha':1},'fixed_chunk8_smooth025':{'chunk':8,'alpha':.25}},
        'noise':'per_episode','scene_seed':4100000,'scene_or_termination_changed':False,
        'filter_scope':'Same seven-joint low-pass filter throughout the trajectory; gripper unchanged. No count, phase or rest-pose input.',
        'created_utc':datetime.datetime.now(datetime.timezone.utc).isoformat()}
    (RUN/'predeclared.json').write_text(json.dumps(settings,indent=2))
    files=list(original)+[str(RUN/name) for name in ('predeclared.json','compare.py','serve_seeded.py','observe_control.py','command_smoother.py')]
    (RUN/'source_hashes.json').write_text(json.dumps({p:hashlib.sha256(Path(p).read_bytes()).hexdigest() for p in files},indent=2))
    print(json.dumps(settings),flush=True)

if __name__=='__main__':main()
