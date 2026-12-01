#!/usr/bin/env bash
set -euo pipefail

repo=$1
run=$2
destination=$3
sim="$repo/cache/memharvest_v33/simulation"
orchard="$sim/mujoco_orchard"
python="$sim/venv/bin/python"
common=(--orchard "$orchard" --eg2 "$repo/fruit_picking/assets/rm75b_eg2/rm75b_eg2.urdf"
        --run "$run" --textures "$run/maturity-preview" --destination "$destination")

exec 9>"$run/launcher.lock"
flock -n 9
printf 'RUNNING\n' > "$run/status"
trap 'if [[ $(cat "$run/status") == RUNNING ]]; then printf "INCOMPLETE\n" > "$run/status"; fi' EXIT
mkdir -p -- "$destination"
export PYTHONPATH="$run/source:$orchard" MUJOCO_GL=egl PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
sha256sum --check "$run/frozen-inputs.sha256"

mapfile -t gpus < <(nvidia-smi --query-gpu=index,memory.used,utilization.gpu --format=csv,noheader,nounits \
                  | awk -F, '$2<50 && $3==0 { print $1 }')
test "${#gpus[@]}" -gt 0
"$python" - "$run" "${gpus[@]}" <<'PY' > "$run/worker-assignment.tsv"
import collections, json, sys
from pathlib import Path
from formal_collection import plan_jobs

run = Path(sys.argv[1])
cfg = json.loads((run / 'scenes.json').read_text())
gpus = sys.argv[2:]
counts = collections.Counter(job['scene'] for job in plan_jobs(cfg))
assigned = {gpu: [] for gpu in gpus}
for scene, weight in counts.most_common():
    gpu = min(gpus, key=lambda key: sum(counts[s] for s in assigned[key]))
    assigned[gpu].append(scene)
for gpu, scenes in assigned.items():
    if scenes:
        print(gpu, *scenes)
PY

pids=()
while read -r gpu scene_list; do
    read -r -a scenes <<< "$scene_list"
    (
        export MUJOCO_EGL_DEVICE_ID="$gpu"
        for attempt in 1 2; do
            printf 'GPU %s start %s at %s\n' "$gpu" "$attempt" "$(date -Iseconds)"
            if "$python" -u "$run/source/formal_collection.py" "${common[@]}" --scenes "${scenes[@]}"; then
                exit 0
            fi
        done
        exit 1
    ) > "$run/worker-gpu-$gpu.log" 2>&1 &
    pids+=("$!")
done < "$run/worker-assignment.tsv"
printf '%s\n' "${pids[@]}" > "$run/workers.pid"

worker_error=0
for pid in "${pids[@]}"; do
    wait "$pid" || worker_error=1
done
"$python" - "$run/status" "$destination" "$worker_error" <<'PY'
import json, sys
from pathlib import Path
from collections import Counter

status = Path(sys.argv[1])
dest = Path(sys.argv[2])
records = [json.loads(item.read_text()) for item in dest.glob('*.json')]
actual = Counter(row['kind'] for row in records if row['success'] and (dest / f"{row['id']}.npz").is_file())
print(dict(actual), flush=True)
passed = actual == {'S': 3000, 'R': 450} and sys.argv[3] == '0'
status.write_text(('COMPLETED' if passed else 'INCOMPLETE') + '\n')
raise SystemExit(0 if passed else 1)
PY
