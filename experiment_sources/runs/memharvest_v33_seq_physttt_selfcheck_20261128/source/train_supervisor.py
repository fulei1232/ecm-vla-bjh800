"""Detached A6 lifecycle; only this isolated run may be written."""
from datetime import datetime,timezone
import hashlib,json,os,subprocess
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
def state(status,**extra):
    temp=ROOT/'training-state.pending'
    temp.write_text(json.dumps(dict(status=status,updated_at=datetime.now(timezone.utc).isoformat(),supervisor_pid=os.getpid(),**extra))+'\n')
    temp.replace(ROOT/'training-state.json')
try:
    assert json.loads((ROOT/'tests.json').read_text())['status']=='ALL_PASSED','Tests must pass before training'
    refs=json.loads((ROOT/'reference-sha256.json').read_text())
    assert all(hashlib.sha256(Path(p).read_bytes()).hexdigest()==digest for p,digest in refs.items()),'Read-only reference changed'
    fingerprints={p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in (ROOT/'source').iterdir() if p.is_file()}
    (ROOT/'training-source-sha256.json').write_text(json.dumps(fingerprints,indent=2)+'\n')
    child=subprocess.Popen(['bash',str(ROOT/'source/start_h800.sh')],stdin=subprocess.DEVNULL)
    state('TRAINING',training_pid=child.pid,steps=20000)
    code=child.wait()
    assert code==0,f'Training exited {code}'
    assert json.loads((ROOT/'train/completed.json').read_text())['steps']==20000
    assert json.loads((ROOT/'train/last-checkpoint.json').read_text())['step']==20000
    state('TRAINING_COMPLETED',steps=20000,training_pid=child.pid)
except BaseException as error:
    state('TRAINING_FAILED',error=repr(error))
    raise
