#!/usr/bin/env bash
set -euo pipefail
out=$1
repo=/media/fulei/fuleivla/ecm_vla
app=$repo/harvest_agent/v33
run=$repo/runs/memharvest_v33_pi05_20261124
policy=/media/fulei/fuleivla/adaptive_evidence_acquisition_20261009/vendor/robomme_policy_learning
collection=$repo/runs/memharvest_v33_collection_v2_20261124
sim=$repo/cache/memharvest_v33/simulation
checkpoint=$run/formal-h800/checkpoints/30000
prior=/tmp/memharvest_v33_closedloop_bjl20/g0_20k_after_fix/trials.jsonl
port=23852
export PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1
export NO_PROXY=127.0.0.1,localhost no_proxy=127.0.0.1,localhost
export http_proxy=http://192.168.32.28:18000 https_proxy=http://192.168.32.28:18000
export TZ=Asia/Shanghai
export OPENPI_DATA_HOME=/media/fulei/fuleivla/acm_vla/cache/openpi HF_HUB_OFFLINE=1
if curl -fsS --max-time 2 "http://127.0.0.1:$port/health" >/dev/null 2>&1; then
    echo "Port $port is already serving a model"; exit 2
fi
curl -fsS --max-time 4 http://127.0.0.1:23851/health > "$out/perception.json"
export PYTHONPATH="$collection/source:$app:$sim/mujoco_orchard:$sim/venv/lib/python3.12/site-packages"
python3 - "$collection/scenes.json" "$prior" "$out/trial-plan.json" <<'PY'
from eval_g0 import plan_g0_trials
import json,sys
from pathlib import Path
config, old, output = map(Path,sys.argv[1:])
keys = ('seed','scene_id','target','slot_key')
actual = [{k: t[k] for k in keys} for t in plan_g0_trials(json.loads(config.read_text())['scenes'],trials_per_slot=1,limit_trials=10)]
reference = [{k: t[k] for k in keys} for t in map(json.loads,old.read_text().splitlines())]
assert len(actual) == 10 and actual == reference
output.write_text(json.dumps(actual,ensure_ascii=False,indent=2)+'\n')
print('Verified 10 paired cases against the 20k retest',flush=True)
PY
env CUDA_VISIBLE_DEVICES=4 JAX_PLATFORMS=cuda XLA_PYTHON_CLIENT_MEM_FRACTION=0.75 \
    PYTHONPATH="$app:$policy/src:$policy/packages/openpi-client/src" \
    "$policy/.venv/bin/python" -u "$app/pi05_policy.py" serve --checkpoint "$checkpoint" \
    --assets "$run/formal-h800/assets" --compilation-cache "$out/jax_cache" \
    --host 127.0.0.1 --port "$port" > "$out/policy.log" 2>&1 &
worker=$!
printf '%s\n' "$worker" > "$out/policy.pid"
cleanup() {
    if kill -0 "$worker" 2>/dev/null; then kill -TERM "$worker"; fi
    wait "$worker" 2>/dev/null || true
}
trap cleanup EXIT
for try in {1..90}; do
    if curl -fsS --max-time 2 "http://127.0.0.1:$port/health" > "$out/policy.json" 2>/dev/null; then break; fi
    if ! kill -0 "$worker" 2>/dev/null; then tail -30 "$out/policy.log"; exit 4; fi
    sleep 1
done
python3 - "$out/policy.json" "$checkpoint" <<'PY'
import json,sys
from pathlib import Path
d=json.loads(Path(sys.argv[1]).read_text())
assert d['status']=='ok' and d['checkpoint']==sys.argv[2] and d['num_steps']==10
PY
export MUJOCO_GL=egl MUJOCO_EGL_DEVICE_ID=5
cmd=(python3 -u "$app/eval_g0.py" run --mode vla --policy-url "http://127.0.0.1:$port"
    --sam3-url http://127.0.0.1:23851 --anchor-source perception --position-jitter-m 0
    --trials-per-slot 1 --limit-trials 10 --seed-base 5200000 --execute-steps 4
    --smooth-alpha 0.5 --max-pick-steps 360 --out "$out/results")
printf '%q ' "${cmd[@]}" > "$out/command.txt"
printf '\n' >> "$out/command.txt"
status=0
"${cmd[@]}" || status=$?
printf '%s\n' "$status" > "$out/exit-code"
test -s "$out/results/summary.json"
