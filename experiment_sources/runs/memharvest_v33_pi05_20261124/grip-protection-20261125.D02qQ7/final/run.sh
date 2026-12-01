#!/usr/bin/env bash
set -euo pipefail
o=$1
r=/media/fulei/fuleivla/ecm_vla
a=$r/harvest_agent/v33
policy=/media/fulei/fuleivla/adaptive_evidence_acquisition_20261009/vendor/robomme_policy_learning
sim=$r/cache/memharvest_v33/simulation
train=$r/runs/memharvest_v33_pi05_20261124
coll=$r/runs/memharvest_v33_collection_v2_20261124
formal=$train/formal-h800
port=23852
export PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1
export NO_PROXY=127.0.0.1,localhost no_proxy=127.0.0.1,localhost
export OPENPI_DATA_HOME=/media/fulei/fuleivla/acm_vla/cache/openpi HF_HUB_OFFLINE=1
export http_proxy=http://192.168.32.28:18000 https_proxy=http://192.168.32.28:18000
if curl -fsS --max-time 2 "http://127.0.0.1:$port/health" >/dev/null 2>&1; then exit 2; fi
env CUDA_VISIBLE_DEVICES=4 JAX_PLATFORMS=cuda XLA_PYTHON_CLIENT_MEM_FRACTION=0.75 \
    PYTHONPATH="$a:$policy/src:$policy/packages/openpi-client/src" \
    "$policy/.venv/bin/python" -u "$a/pi05_policy.py" serve --checkpoint "$formal/checkpoints/30000" \
    --assets "$formal/assets" --compilation-cache "$train/g0-30k-smoke-20261125.axFvaG/jax_cache" \
    --host 127.0.0.1 --port "$port" >"$o/policy.log" 2>&1 &
p=$!
cleanup() {
    if kill -0 "$p" 2>/dev/null; then kill -TERM "$p"; fi
    wait "$p" 2>/dev/null || true
}
trap cleanup EXIT
for try in {1..80}; do
    if curl -fsS --max-time 2 "http://127.0.0.1:$port/health" > "$o/policy.json" 2>/dev/null; then break; fi
    if ! kill -0 "$p" 2>/dev/null; then tail -20 "$o/policy.log"; exit 4; fi
    sleep 1
done
grep -q '/checkpoints/30000' "$o/policy.json"
export PYTHONPATH="$o/candidate:$coll/source:$a:$sim/mujoco_orchard:$sim/venv/lib/python3.12/site-packages"
export MUJOCO_GL=egl GRIP_POLICY_LOCK="$o/policy.lock"
printf '%s\n' '[["L1-A","Apple_001",5200000],["L1-A","Apple_005",5200004],["L3-A","Apple_005",5200008]]' > "$o/cases-a.json"
printf '%s\n' '[["L5-A","Apple_002",5200013],["L1-A","Apple_007",5200005],["L2-A","Apple_010",5200009]]' > "$o/cases-b.json"
runset() {
    local group=$1 gpu=$2 result=0
    MUJOCO_EGL_DEVICE_ID="$gpu" python3 -P -u "$o/probe.py" "$o/cases-$group.json" run --mode vla --anchor-source perception \
        --policy-url "http://127.0.0.1:$port" --sam3-url http://127.0.0.1:23851 --out "$o/set-$group" || result=$?
    echo "$result" > "$o/set-$group.exit"
    test -s "$o/set-$group/summary.json"
}
runset a 5 >"$o/set-a.log" 2>&1 &
j1=$!
runset b 6 >"$o/set-b.log" 2>&1 &
j2=$!
export E2E_SHARDS=2 E2E_POLICY_LOCK="$GRIP_POLICY_LOCK"
export VLLM_CACHE_ROOT="$r/cache/memharvest_v33/vllm-cache" TOKENIZERS_PARALLELISM=false
env CUDA_VISIBLE_DEVICES=5 MUJOCO_EGL_DEVICE_ID=5 E2E_SHARD=0 python3 -P -u "$o/e2e/run_30k_cases.py" \
    --policy-url "http://127.0.0.1:$port" --sam3-url http://127.0.0.1:23851 --limit 7 \
    --out "$o/e2e/group-a" >"$o/e2e/group-a.log" 2>&1 &
j3=$!
env CUDA_VISIBLE_DEVICES=6 MUJOCO_EGL_DEVICE_ID=6 E2E_SHARD=1 python3 -P -u "$o/e2e/run_30k_cases.py" \
    --policy-url "http://127.0.0.1:$port" --sam3-url http://127.0.0.1:23851 --limit 7 \
    --out "$o/e2e/group-b" >"$o/e2e/group-b.log" 2>&1 &
j4=$!
python3 -P -u "$o/validate_mechanics.py" "$r" "$coll" >"$o/mechanics.jsonl" 2>"$o/mechanics.log" &
j5=$!
status=0
wait "$j1" || status=1
wait "$j2" || status=1
wait "$j3" || status=1
wait "$j4" || status=1
wait "$j5" || status=1
if (( status == 0 )); then
    python3 -P "$o/e2e/score_30k_cases.py" --out "$o/e2e" --scenes "$coll/scenes.json" \
        --reference /tmp/memharvest_v33_closedloop_bjl20/showcase_v2_10 >"$o/e2e/audit.log" 2>&1 || status=1
fi
echo "$status" > "$o/exit-code"
exit "$status"
