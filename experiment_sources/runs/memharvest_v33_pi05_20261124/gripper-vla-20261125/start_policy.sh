#!/usr/bin/env bash
set -euo pipefail
r=/media/fulei/fuleivla/ecm_vla
o=$r/runs/memharvest_v33_pi05_20261124/gripper-vla-20261125
a=$r/harvest_agent/v33
policy=/media/fulei/fuleivla/adaptive_evidence_acquisition_20261009/vendor/robomme_policy_learning
train=$r/runs/memharvest_v33_pi05_20261124
export PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1
export NO_PROXY=127.0.0.1,localhost no_proxy=127.0.0.1,localhost
export OPENPI_DATA_HOME=/media/fulei/fuleivla/acm_vla/cache/openpi HF_HUB_OFFLINE=1
export http_proxy=http://192.168.32.28:18000 https_proxy=http://192.168.32.28:18000
export CUDA_VISIBLE_DEVICES=4 JAX_PLATFORMS=cuda XLA_PYTHON_CLIENT_MEM_FRACTION=0.75
export PYTHONPATH="$a:$policy/src:$policy/packages/openpi-client/src"
exec "$policy/.venv/bin/python" -u "$a/pi05_policy.py" serve \
    --checkpoint "$train/formal-h800/checkpoints/30000" --assets "$train/formal-h800/assets" \
    --compilation-cache "$train/g0-30k-smoke-20261125.axFvaG/jax_cache" --host 127.0.0.1 --port 23852
