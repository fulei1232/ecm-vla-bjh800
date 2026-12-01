#!/usr/bin/env bash
set -euo pipefail
out=$1
r=/media/fulei/fuleivla/ecm_vla
a=$r/harvest_agent/v33
p=/media/fulei/fuleivla/adaptive_evidence_acquisition_20261009/vendor/robomme_policy_learning
sim=$r/cache/memharvest_v33/simulation
collection=$r/runs/memharvest_v33_collection_v2_20261124
run=$r/runs/memharvest_v33_pi05_20261124
formal=$run/formal-h800
port=23852
export PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 NO_PROXY=127.0.0.1,localhost no_proxy=127.0.0.1,localhost
export OPENPI_DATA_HOME=/media/fulei/fuleivla/acm_vla/cache/openpi HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false
export VLLM_CACHE_ROOT="$r/cache/memharvest_v33/vllm-cache"
export http_proxy=http://192.168.32.28:18000 https_proxy=http://192.168.32.28:18000
export TZ=Asia/Shanghai
if curl -fsS --max-time 2 "http://127.0.0.1:$port/health" >/dev/null 2>&1; then echo 'policy port already running'; exit 2; fi
curl -fsS --max-time 3 http://127.0.0.1:23851/health > "$out/perception.json"
env CUDA_VISIBLE_DEVICES=4 JAX_PLATFORMS=cuda XLA_PYTHON_CLIENT_MEM_FRACTION=0.75 \
    PYTHONPATH="$a:$p/src:$p/packages/openpi-client/src" \
    "$p/.venv/bin/python" -u "$a/pi05_policy.py" serve --checkpoint "$formal/checkpoints/30000" \
    --assets "$formal/assets" --compilation-cache "$run/g0-30k-smoke-20261125.axFvaG/jax_cache" \
    --host 127.0.0.1 --port "$port" >"$out/policy.log" 2>&1 &
worker=$!
echo "$worker" > "$out/policy.pid"
cleanup() {
    if kill -0 "$worker" 2>/dev/null; then kill -TERM "$worker"; fi
    wait "$worker" 2>/dev/null || true
}
trap cleanup EXIT
for try in {1..80}; do
    if curl -fsS --max-time 2 "http://127.0.0.1:$port/health" > "$out/policy.json" 2>/dev/null; then break; fi
    if ! kill -0 "$worker" 2>/dev/null; then tail -20 "$out/policy.log"; exit 4; fi
    sleep 1
done
grep -q '/checkpoints/30000' "$out/policy.json"
export PYTHONPATH="$collection/source:$a:$sim/mujoco_orchard:$sim/venv/lib/python3.12/site-packages"
export MUJOCO_GL=egl E2E_SHARDS=2 E2E_POLICY_LOCK="$out/policy.lock"
env CUDA_VISIBLE_DEVICES=5 MUJOCO_EGL_DEVICE_ID=5 E2E_SHARD=0 python3 -u "$out/run_30k_cases.py" \
    --policy-url "http://127.0.0.1:$port" --sam3-url http://127.0.0.1:23851 --limit 7 --resume \
    --out "$out/group-a" >"$out/group-a.log" 2>&1 &
a_pid=$!
env CUDA_VISIBLE_DEVICES=6 MUJOCO_EGL_DEVICE_ID=6 E2E_SHARD=1 python3 -u "$out/run_30k_cases.py" \
    --policy-url "http://127.0.0.1:$port" --sam3-url http://127.0.0.1:23851 --limit 7 --resume \
    --out "$out/group-b" >"$out/group-b.log" 2>&1 &
b_pid=$!
printf '%s\n' "$a_pid" "$b_pid" > "$out/case-pids"
status=0
wait "$a_pid" || status=1
wait "$b_pid" || status=1
echo "$status" >"$out/exit-code"
exit "$status"
