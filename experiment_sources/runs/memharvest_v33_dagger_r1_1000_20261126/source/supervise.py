"""Run four collectors, then verify the completed supplemental dataset."""
import hashlib
import json
from pathlib import Path
import subprocess
import time
import os
import signal
from collections import Counter

root=Path('/media/fulei/fuleivla/ecm_vla/runs/memharvest_v33_dagger_r1_1000_20261126')
source=root/'source'
rows=[json.loads(p.read_text()) for p in root.glob('episodes/*/accepted.json')]
bin_name=lambda r:'20-50' if r['shift_mm']<50 else '50-100' if r['shift_mm']<100 else '100-150'
counts={'accepted':len(rows),'distance_bins':dict(Counter(bin_name(r) for r in rows)),
        'scenes':dict(Counter(r['scene'] for r in rows)),'targets':dict(Counter(r['target'] for r in rows))}
(root/'counts.json').write_text(json.dumps(counts)+'\n')
fingerprint={str(p.relative_to(source)):hashlib.sha256(p.read_bytes()).hexdigest()
             for p in source.rglob('*.py') if '__pycache__' not in p.parts}
(root/'batch-source-sha256.json').write_text(json.dumps(fingerprint,indent=2)+'\n')
(root/'status').write_text('RUNNING\n')
children=[]
workers=int(json.loads((root/'protocol.json').read_text())['workers'])
for worker in range(workers):
    env=os.environ.copy()
    env['DAGGER_POLICY_URL']='http://127.0.0.1:'+('23850' if worker%2==0 else '23856')
    env['DAGGER_POLICY_LOCK']=str(root/'policy-extra.lock') if worker%2 else '/media/fulei/fuleivla/ecm_vla/runs/memharvest_v33_pi05_20261124/generalization20k-20261126/dynamic/policy.lock'
    with (root/f'worker-{worker}.log').open('ab') as log:
        child=subprocess.Popen(['bash',str(source/'run.sh'),'run','--worker',str(worker),'--workers',str(workers)],
                               stdout=log,stderr=log,stdin=subprocess.DEVNULL,env=env)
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
with (root/'motion-audit.log').open('ab') as log:
    motion_result=subprocess.run(['bash',str(source/'run.sh'),'audit'],stdout=log,stderr=log)
report=json.loads((root/'validation.json').read_text()) if (root/'validation.json').exists() else {}
status='COMPLETED' if result.returncode==0 and motion_result.returncode==0 and report.get('status')=='COMPLETED' and codes==[0]*workers else 'INCOMPLETE'
(root/'status').write_text(status+'\n')
if status=='COMPLETED':
    extra=json.loads((root/'extra20k.json').read_text())
    proc=Path(f'/proc/{extra["pid"]}/cmdline')
    if proc.exists() and b'23856' in proc.read_bytes().split(b'\0'):
        os.kill(extra['pid'],signal.SIGTERM)
print(status,counts,codes,flush=True)
