#!/usr/bin/env bash
set -euo pipefail
repo=/media/fulei/fuleivla/ecm_vla
scope=$repo/runs/memharvest_v33_geo_ph_pi05_20261127
prepared=$repo/runs/memharvest_v33_dagger_ft20k_20261126/prepared
policy=/media/fulei/fuleivla/adaptive_evidence_acquisition_20261009/vendor/robomme_policy_learning
exec 9>"$scope/train.lock"
flock -n 9
mapfile -t idle < <(nvidia-smi --query-gpu=index,name,memory.used --format=csv,noheader,nounits |
    awk -F, '$2 ~ /H800/ && $3 < 128 {print $1}')
test "${idle[*]}" = '0 1 2'
export PYTHONPATH="$scope/source:$repo/harvest_agent/v33:$policy/src:$policy/packages/openpi-client/src"
export CUDA_VISIBLE_DEVICES=0,1,2 JAX_PLATFORMS=cuda XLA_PYTHON_CLIENT_MEM_FRACTION=0.90
export OPENPI_DATA_HOME=/media/fulei/fuleivla/acm_vla/cache/openpi HF_HUB_OFFLINE=1
export PYTHONDONTWRITEBYTECODE=1 TOKENIZERS_PARALLELISM=false OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1
export http_proxy=http://192.168.32.28:18000 https_proxy=http://192.168.32.28:18000
export NO_PROXY=127.0.0.1,localhost no_proxy=127.0.0.1,localhost
"$policy/.venv/bin/python" "$scope/source/check_batches_geo.py"
exec "$policy/.venv/bin/python" -u "$scope/source/train_geo_ph_pi05.py" \
    --prepared "$prepared" \
    --base "$repo/cache/memharvest_v33/weights/pi05_base" \
    --geo-anchors "$scope/geo_anchors.json" \
    --geo-stats "$scope/train/assets/geo_stats.json" \
    --out "$scope/train" \
    --compilation-cache "$scope/jax_cache" \
    --steps 20000 --micro-batch 33 --first-checkpoint 100 --checkpoint-interval 1000
