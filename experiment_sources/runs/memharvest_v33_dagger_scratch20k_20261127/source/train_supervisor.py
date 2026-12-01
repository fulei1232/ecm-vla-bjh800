"""Record training completion/failure for the scratch pi05_base control run."""
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import subprocess

root = Path('/media/fulei/fuleivla/ecm_vla/runs/memharvest_v33_dagger_scratch20k_20261127')
def state(status, **extra):
    temp = root / 'training-state.pending'
    temp.write_text(json.dumps(dict(status=status, updated_at=datetime.now(timezone.utc).isoformat(), **extra)) + '\n')
    temp.replace(root / 'training-state.json')

try:
    fingerprints = {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in (root / 'source').glob('*') if p.is_file()}
    (root / 'training-source-sha256.json').write_text(json.dumps(fingerprints, indent=2) + '\n')
    state('TRAINING')
    result = subprocess.run(['bash', str(root / 'source/start_h800.sh')])
    assert result.returncode == 0, f'Training exited {result.returncode}'
    assert json.loads((root / 'train/completed.json').read_text())['steps'] == 20000
    assert json.loads((root / 'train/last-checkpoint.json').read_text())['step'] == 20000
    for name, digest in fingerprints.items():
        assert hashlib.sha256((root / 'source' / name).read_bytes()).hexdigest() == digest, name
    state('TRAINING_COMPLETED', steps=20000)
except BaseException as error:
    state('TRAINING_FAILED', error=repr(error))
    raise
