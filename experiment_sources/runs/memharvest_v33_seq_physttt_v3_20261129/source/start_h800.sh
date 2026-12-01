#!/usr/bin/env bash
set -euo pipefail
source /media/fulei/fuleivla/ecm_vla/runs/memharvest_v33_seq_physttt_v3_20261129/source/env.sh
"$policy/.venv/bin/python" -B - <<'CHECK'
import hashlib,json
from pathlib import Path
root=Path.cwd()
report=json.loads((root/'tests.json').read_text())
assert report['status']=='ALL_PASSED', 'All strict tests must pass before launch'
for path,digest in report['source_sha256'].items():
    assert hashlib.sha256((root/path).read_bytes()).hexdigest()==digest, path
CHECK
exec 9>"$scope/train.lock"
flock -n 9
printf '%s\n' "$$" > "$scope/train.pid"
exec "$policy/.venv/bin/python" -u "$scope/source/train_seq_physttt_v3.py" \
 --prepared /media/fulei/fuleivla/ecm_vla/runs/memharvest_v33_dagger_ft20k_20261126/prepared \
 --base /media/fulei/fuleivla/ecm_vla/cache/memharvest_v33/weights/pi05_base \
 --steps 20000 --micro-batch 32 --seed 20261129 --first-checkpoint 2000 --checkpoint-interval 4000
