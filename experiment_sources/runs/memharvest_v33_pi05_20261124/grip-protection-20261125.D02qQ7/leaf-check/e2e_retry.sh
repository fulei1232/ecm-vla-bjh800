#!/usr/bin/env bash
set -euo pipefail
r=/media/fulei/fuleivla/ecm_vla
train=$r/runs/memharvest_v33_pi05_20261124
q=$train/grip-protection-20261125.D02qQ7/leaf-check
a=$r/harvest_agent/v33
c=$r/runs/memharvest_v33_collection_v2_20261124
s=$r/cache/memharvest_v33/simulation
p=/media/fulei/fuleivla/adaptive_evidence_acquisition_20261009/vendor/robomme_policy_learning
port=23852
export HF_HUB_OFFLINE=1 PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1
export OPENPI_DATA_HOME=/media/fulei/fuleivla/acm_vla/cache/openpi
export VLLM_CACHE_ROOT="$r/cache/memharvest_v33/vllm-cache" TOKENIZERS_PARALLELISM=false
export NO_PROXY=127.0.0.1,localhost no_proxy=127.0.0.1,localhost
if curl -fsS --max-time 2 "http://127.0.0.1:$port/health" >/dev/null 2>&1; then exit 2; fi
env CUDA_VISIBLE_DEVICES=4 JAX_PLATFORMS=cuda XLA_PYTHON_CLIENT_MEM_FRACTION=0.75 PYTHONPATH="$a:$p/src:$p/packages/openpi-client/src" \
    "$p/.venv/bin/python" -u "$a/pi05_policy.py" serve --checkpoint "$train/formal-h800/checkpoints/30000" \
    --assets "$train/formal-h800/assets" --compilation-cache "$train/g0-30k-smoke-20261125.axFvaG/jax_cache" \
    --host 127.0.0.1 --port "$port" >"$q/e2e-retry-policy.log" 2>&1 &
worker=$!
trap 'kill -TERM "$worker" 2>/dev/null || true; wait "$worker" 2>/dev/null || true' EXIT
for try in {1..80}; do
    if curl -fsS --max-time 2 "http://127.0.0.1:$port/health" >"$q/e2e-retry-policy.json" 2>/dev/null; then break; fi
    if ! kill -0 "$worker" 2>/dev/null; then exit 4; fi
    sleep 1
done
grep -q '/checkpoints/30000' "$q/e2e-retry-policy.json"
env CUDA_VISIBLE_DEVICES=5 MUJOCO_EGL_DEVICE_ID=5 MUJOCO_GL=egl \
    PYTHONPATH="$q/candidate:$c/source:$a:$s/mujoco_orchard:$s/venv/lib/python3.12/site-packages" \
    python3 -P -u "$q/e2e_retry.py" --policy-url "http://127.0.0.1:$port" --sam3-url http://127.0.0.1:23851 \
    --out "$q/e2e-retry/group-a"
