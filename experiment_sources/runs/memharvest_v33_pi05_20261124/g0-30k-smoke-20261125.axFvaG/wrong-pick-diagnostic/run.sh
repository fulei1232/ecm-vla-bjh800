#!/usr/bin/env bash
set -euo pipefail
out=$1
g0=$(dirname "$out")
r=/media/fulei/fuleivla/ecm_vla
a=$r/harvest_agent/v33
p=/media/fulei/fuleivla/adaptive_evidence_acquisition_20261009/vendor/robomme_policy_learning
sim=$r/cache/memharvest_v33/simulation
collection=$r/runs/memharvest_v33_collection_v2_20261124
formal=$r/runs/memharvest_v33_pi05_20261124/formal-h800
port=23852
export PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 NO_PROXY=127.0.0.1,localhost no_proxy=127.0.0.1,localhost
export OPENPI_DATA_HOME=/media/fulei/fuleivla/acm_vla/cache/openpi HF_HUB_OFFLINE=1
export http_proxy=http://192.168.32.28:18000 https_proxy=http://192.168.32.28:18000
if curl -fsS --max-time 2 "http://127.0.0.1:$port/health" >/dev/null 2>&1; then exit 2; fi
env CUDA_VISIBLE_DEVICES=4 JAX_PLATFORMS=cuda XLA_PYTHON_CLIENT_MEM_FRACTION=0.75 \
    PYTHONPATH="$a:$p/src:$p/packages/openpi-client/src" \
    "$p/.venv/bin/python" -u "$a/pi05_policy.py" serve --checkpoint "$formal/checkpoints/30000" \
    --assets "$formal/assets" --compilation-cache "$g0/jax_cache" \
    --host 127.0.0.1 --port "$port" >"$out/policy.log" 2>&1 &
worker=$!
printf '%s\n' "$worker" > "$out/policy.pid"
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
export MUJOCO_GL=egl MUJOCO_EGL_DEVICE_ID=5
python3 -u "$out/diagnose_target.py" --repo "$r" --collection "$collection" \
    --sam3-url http://127.0.0.1:23851 --policy-url "http://127.0.0.1:$port" \
    --prior "$g0/results/trials.jsonl" --out "$out/paired.json"
