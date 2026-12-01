import hashlib
import json
import os
from pathlib import Path
import shutil
import signal
import subprocess
import time
import urllib.request

repo = Path('/media/fulei/fuleivla/ecm_vla')
root = repo/'runs/memharvest_v33_interactive_lan_20261127'
production = repo/'harvest_agent/v33'
files = ['interactive/server.py','interactive/index.html','interactive/start-remote.sh',
         'interactive/viewer.py','interactive/decisions.py','receipts.py','vla_executor.py']

stage_pid = int((root/'stage.pid').read_text())
old_pid = 1729961
before = {}
for name,pid,url,expected in [('old',old_pid,'http://127.0.0.1:23849','interactive/server.py'),
                             ('stage',stage_pid,'http://10.108.2.94:23860','interactive_lan_20261127/candidate/interactive/server.py')]:
    state = json.load(urllib.request.urlopen(url+'/api/state',timeout=10))
    assert state['phase'] in ('idle','finished','failed'), (name,state['phase'])
    command = Path(f'/proc/{pid}/cmdline').read_bytes().replace(b'\0',b' ').decode()
    assert expected in command and os.getpgid(pid)==pid, command
    before[name] = dict(pid=pid,command=command,state=state)

backup = root/'production-backup'
assert not backup.exists(), 'Already promoted; inspect deployment before retrying.'
for name in files:
    current, original = production/name, root/'original'/name
    if original.exists():
        assert current.read_bytes()==original.read_bytes(), f'Concurrent change: {name}'
    else:
        assert not current.exists(), f'Unexpected existing module: {name}'
backup.mkdir()
for name in files:
    current = production/name
    if current.exists():
        destination = backup/name
        destination.parent.mkdir(parents=True,exist_ok=True)
        shutil.copy2(current,destination)
    shutil.copy2(root/'candidate'/name,current)
(backup/'before.json').write_text(json.dumps(before,ensure_ascii=False,indent=2))

# The old service remains available until the canonical LAN service is healthy.
os.killpg(stage_pid,signal.SIGTERM)
for _ in range(50):
    try:
        urllib.request.urlopen('http://10.108.2.94:23860/api/state',timeout=.3)
    except OSError:
        break
    time.sleep(.2)
subprocess.run(['bash',str(production/'interactive/start-remote.sh')],check=True)
print('Canonical LAN service started; old service retained pending health check.',flush=True)
