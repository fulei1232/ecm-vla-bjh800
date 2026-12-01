import hashlib
import json
import os
from pathlib import Path
import shutil
import signal
import subprocess
import time
import urllib.request

repo=Path('/media/fulei/fuleivla/ecm_vla')
root=repo/'runs/memharvest_v33_interactive_feedback_20261127'
app=repo/'harvest_agent/v33'
pidfile=repo/'runs/memharvest_v33_interactive/lan-server.pid'
files=['interactive/server.py','interactive/index.html','interactive/decisions.py',
       'harness/runtime.py','harness/compiler.py','vla_executor.py','receipts.py']
checks=json.loads((root/'live-checks.json').read_text())
green=next(c for c in checks if c['scene']=='L1-B')
assert green['report']['success'] and green['report']['attempts']==1 and len(green['judge']['basket'])==1
backup=root/'production-backup'
assert not backup.exists(),'Already deployed; inspect before retrying.'
current=json.load(urllib.request.urlopen('http://10.108.2.94:23860/api/state',timeout=10))
assert current['phase'] in ('idle','finished','failed'),current['phase']
time.sleep(3)
confirmed=json.load(urllib.request.urlopen('http://10.108.2.94:23860/api/state',timeout=10))
assert confirmed['job']==current['job'] and confirmed['phase'] in ('idle','finished','failed')
pid=int(pidfile.read_text())
cmd=Path(f'/proc/{pid}/cmdline').read_bytes().replace(b'\0',b' ').decode()
assert str(app/'interactive/server.py') in cmd and '--port 23860' in cmd and os.getpgid(pid)==pid
for name in files:
    assert (app/name).read_bytes()==(root/'original'/name).read_bytes(),f'Concurrent change: {name}'
backup.mkdir()
for name in files:
    destination=backup/name
    destination.parent.mkdir(parents=True,exist_ok=True)
    shutil.copy2(app/name,destination)
    shutil.copy2(root/'candidate'/name,app/name)
(backup/'before-state.json').write_text(json.dumps(current,ensure_ascii=False,indent=2)+'\n')
os.killpg(pid,signal.SIGTERM)
for _ in range(100):
    proc=Path(f'/proc/{pid}/stat')
    if not proc.exists() or proc.read_text().split()[2]=='Z':
        break
    time.sleep(.1)
else:
    raise RuntimeError('Old process did not exit; do not start a second listener.')
assert int(pidfile.read_text())==pid
pidfile.unlink()
subprocess.run(['bash',str(app/'interactive/start-remote.sh')],check=True)
record=dict(pid=int(pidfile.read_text()),previous_pid=pid,url='http://100.109.98.120:23860',
    tests=dict(feedback=5,harness=35,recovery=14,policy_control=7),
    checks=checks,hashes={name:hashlib.sha256((app/name).read_bytes()).hexdigest() for name in files},
    preexisting_unrelated_test_failure='Experimental test_recovery_v3.py imports classify_telemetry absent from unchanged production recovery.py')
(root/'deployment.json').write_text(json.dumps(record,ensure_ascii=False,indent=2)+'\n')
print(json.dumps(dict(pid=record['pid'],url=record['url'],status='starting')),flush=True)
