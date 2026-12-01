"""Run four collectors, then verify the completed supplemental dataset."""
import hashlib
import json
from pathlib import Path
import subprocess
import time

root=Path('/media/fulei/fuleivla/ecm_vla/runs/memharvest_v33_dagger_r1_20261126')
source=root/'source'
fingerprint={str(p.relative_to(source)):hashlib.sha256(p.read_bytes()).hexdigest()
             for p in source.rglob('*.py') if '__pycache__' not in p.parts}
(root/'batch-source-sha256.json').write_text(json.dumps(fingerprint,indent=2)+'\n')
(root/'status').write_text('RUNNING\n')
children=[]
for worker in range(4):
    with (root/f'worker-{worker}.log').open('ab') as log:
        child=subprocess.Popen(['bash',str(source/'run.sh'),'run','--worker',str(worker),'--workers','4'],
                               stdout=log,stderr=log,stdin=subprocess.DEVNULL)
        children.append(child)
(root/'workers.json').write_text(json.dumps([p.pid for p in children])+'\n')
while any(p.poll() is None for p in children):
    counts={key:len(list(root.glob(f'episodes/*/{key}.json'))) for key in ('accepted','rejected','error')}
    (root/'progress.json').write_text(json.dumps(counts | {'running_workers':sum(p.poll() is None for p in children)})+'\n')
    time.sleep(10)
codes=[p.returncode for p in children]
(root/'worker-exits.json').write_text(json.dumps(codes)+'\n')
for path,digest in fingerprint.items():
    assert hashlib.sha256((source/path).read_bytes()).hexdigest()==digest, path
with (root/'validation.log').open('ab') as log:
    result=subprocess.run(['/usr/bin/python3',str(source/'validate_dagger.py')],stdout=log,stderr=log)
report=json.loads((root/'validation.json').read_text()) if (root/'validation.json').exists() else {}
status='COMPLETED' if result.returncode==0 and report.get('status')=='COMPLETED' and codes==[0]*4 else 'INCOMPLETE'
(root/'status').write_text(status+'\n')
print(status,counts,codes,flush=True)
