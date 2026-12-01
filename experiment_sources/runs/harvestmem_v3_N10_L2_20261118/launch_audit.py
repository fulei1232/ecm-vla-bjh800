from pathlib import Path
import json,subprocess,sys,time,os
run=Path(__file__).resolve().parent;sys.path.insert(0,str(run/'scripts'))
from common import VENDOR,ROOT,write_json
while True:
    status=json.loads((run/'status.json').read_text())
    if status['phase']=='failed':break
    if status['phase']=='complete':raise RuntimeError(status)
    time.sleep(3)
assert (run/'results/l2_400_training.json').is_file(),status
assert "assert abs(audits[0]['log'][0]['loss']" in (run/'logs/controller.log').read_text()
write_json(run/'first_comparison_status.json',status)
env=dict(os.environ,PYTHONPATH=str(run/'scripts'),CUDA_VISIBLE_DEVICES='0,1,2,3',OMP_NUM_THREADS='2',XLA_PYTHON_CLIENT_MEM_FRACTION='.72')
jax=ROOT.parent/'adaptive_evidence_acquisition_20261009/vendor/robomme_policy_learning/.venv/bin/python'
with (run/'logs/start_forward_audit.log').open('w') as f:
    write_json(run/'status.json',dict(phase='start_forward_audit'))
    r=subprocess.run([str(jax),'-u',str(run/'start_audit.py')],cwd=VENDOR,env=env,stdout=f,stderr=subprocess.STDOUT)
if r.returncode:
    write_json(run/'status.json',dict(phase='failed',failure='start_forward_audit',code=r.returncode))
    raise SystemExit(r.returncode)
with (run/'logs/verified_controller.log').open('w') as f:
    r=subprocess.run([sys.executable,'-u',str(run/'verified_run.py')],cwd=VENDOR,env=env,stdout=f,stderr=subprocess.STDOUT)
raise SystemExit(r.returncode)
