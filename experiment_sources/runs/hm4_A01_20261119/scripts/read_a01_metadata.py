"""Read-only resource and source snapshot for HM4 A-01."""
import hashlib
import json
import os
from pathlib import Path
import subprocess
from datetime import datetime, timezone

root = Path('/media/fulei/fuleivla/ecm_vla')


def command(args, **kwargs):
    result = subprocess.run(args, capture_output=True, text=True, timeout=30, **kwargs)
    return dict(command=args, exit_code=result.returncode, stdout=result.stdout, stderr=result.stderr)


files = [root/'reports'/name for name in (
    'harvest_agent_plan_v2_20261119.md', 'harvest_agent_codex_tasks_20261119.md')]
files += [root/name for name in (
    'scripts/v_a_common.py', 'scripts/harvestmem_v3/run_s2.py',
    'scripts/harvestmem_v3/s2_train.py', 'scripts/harvestmem_v3/eval_episode.py',
    'runs/harvestmem_v3_M2_native_stop_20261119/pipeline.py',
    'runs/harvestmem_v3_M2_native_stop_20261119/scripts/common.py',
    'runs/harvestmem_v3_M2_native_stop_20261119/scripts/serve.py')]
v = os.statvfs('/media')
available = v.f_bavail*v.f_frsize
out = dict(timestamp_utc=datetime.now(timezone.utc).isoformat(),
           disk=dict(total_bytes=v.f_blocks*v.f_frsize, available_bytes=available,
                     required_bytes=400_000_000_000, meets_400GB=available>=400_000_000_000,
                     caveat='Filesystem-wide free space; no per-user/project quota verified'),
           sources=[dict(path=str(p), sha256=hashlib.sha256(p.read_bytes()).hexdigest(),
                         bytes=p.stat().st_size) for p in files],
           git_head=(root/'.git/refs/heads/main').read_text().strip(),
           gpu=command(['nvidia-smi','--query-gpu=index,uuid,name,memory.total,memory.used,utilization.gpu','--format=csv']),
           gpu_processes=command(['nvidia-smi','--query-compute-apps=gpu_uuid,pid,process_name,used_memory','--format=csv']))
processes=command(['ps','-eo','pid,ppid,lstart,args'])
out['occupancy_processes']=[line for line in processes['stdout'].splitlines() if 'gpu_occupy.py' in line]
out['interpreters']={}
for label, rel in [('policy','adaptive_evidence_acquisition_20261009/vendor/robomme_policy_learning'),
                   ('simulation','robomme_benchmark')]:
    env=root.parent/rel/'.venv'
    exe=env/'bin/python'
    code="import sys,json,importlib.metadata as m; names=['jax','jaxlib','torch','mani_skill','sapien']; print(json.dumps(dict(executable=sys.executable,version=sys.version,prefix=sys.prefix,base_prefix=sys.base_prefix,packages={n:m.version(n) for n in names if m.packages_distributions().get(n.replace('-','_'))}),indent=2))"
    out['interpreters'][label]=dict(pyvenv_cfg=(env/'pyvenv.cfg').read_text(),
        probe=command([str(exe),'-c',code], env={**os.environ,'PYTHONDONTWRITEBYTECODE':'1','JAX_PLATFORMS':'cpu'}))
pretrained=root.parent/'adaptive_evidence_acquisition_20261009/models/perceptual-framesamp-modul/79999'
out['pretrained']=dict(path=str(pretrained), params_exist=(pretrained/'params').is_dir(),
                       checkpoint_metadata=(pretrained/'_CHECKPOINT_METADATA').read_text(),
                       weights_loaded=False, full_checkpoint_sha256=None)
parent=root/'runs/harvestmem_v3_S2_count_semantic_20261116/ckpt/mme_vla_suite'
out['cleanup_candidates']=[]
for arm in ('count_aux','control'):
    assert (parent/arm/'399').is_dir()
    for step in ('100','200','300'):
        p=parent/arm/step
        size=command(['du','-s','-B1',str(p)])
        assert size['exit_code']==0, size
        out['cleanup_candidates'].append(dict(path=str(p), bytes=int(size['stdout'].split()[0]),
            classification='candidate_only_requires_reference_review_and_user_approval',
            reason='Intermediate step; final 399 and reports retained; no deletion performed'))
assert len(out['sources'])==9 and out['pretrained']['params_exist']
print(json.dumps(out,ensure_ascii=False,indent=2))
