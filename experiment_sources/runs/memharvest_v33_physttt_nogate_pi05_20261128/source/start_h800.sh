#!/usr/bin/env bash
set -euo pipefail
repo=/media/fulei/fuleivla/ecm_vla
scope=$repo/runs/memharvest_v33_physttt_nogate_pi05_20261128
prepared=$repo/runs/memharvest_v33_dagger_ft20k_20261126/prepared
policy=/media/fulei/fuleivla/adaptive_evidence_acquisition_20261009/vendor/robomme_policy_learning
cd "$scope"
export TMPDIR="$scope/tmp" TMP="$scope/tmp" TEMP="$scope/tmp"
export XDG_CACHE_HOME="$scope/cache" HF_HOME="$scope/cache/huggingface"
export CUDA_CACHE_PATH="$scope/cache/cuda" MPLCONFIGDIR="$scope/cache/matplotlib"
exec 9>"$scope/train.lock"
flock -n 9
export CUDA_VISIBLE_DEVICES=0,1,2
export JAX_PLATFORMS=cuda
export XLA_PYTHON_CLIENT_MEM_FRACTION=.88
export OPENPI_DATA_HOME="$scope/cache/openpi"
export HF_HUB_OFFLINE=1
export OMP_NUM_THREADS=4
export OPENBLAS_NUM_THREADS=1
export PYTHONDONTWRITEBYTECODE=1
export PYTHONPATH="$scope/source:$policy/src:$policy/packages/openpi-client/src"
export http_proxy=http://192.168.32.28:18000 https_proxy=http://192.168.32.28:18000
export NO_PROXY=127.0.0.1,localhost no_proxy=127.0.0.1,localhost
exec "$policy/.venv/bin/python" -u "$scope/source/train_physttt_rel_pi05.py" --prepared "$prepared" \
    --base "$repo/cache/memharvest_v33/weights/pi05_base" \
    --physttt-anchors "$scope/physttt_anchors.json" \
    --geo-stats "$scope/train/assets/geo_stats.json" \
    --out "$scope/train" --compilation-cache "$scope/jax_cache" \
    --steps 20000 --micro-batch 33 --first-checkpoint 100 --checkpoint-interval 2000
