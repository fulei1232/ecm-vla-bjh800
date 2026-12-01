#!/usr/bin/env bash
set -euo pipefail

repo=/media/fulei/fuleivla/ecm_vla
run=$repo/runs/memharvest_v33_pi05_20261124
policy=/media/fulei/fuleivla/adaptive_evidence_acquisition_20261009/vendor/robomme_policy_learning

exec 9>"$run/train-h800.lock"
flock -n 9
test -s "$run/l20-paused.json"
test -s "$run/prepared/validated.json"
test -s "$run/benchmark-h800/three-mb33/completed.json"
mapfile -t idle < <(nvidia-smi --query-gpu=index,name,memory.used --format=csv,noheader,nounits |
    awk -F, '$2 ~ /H800/ && $3 < 128 {print $1}')
test "${idle[*]}" = '0 1 2'

export PYTHONPATH="$policy/src:$policy/packages/openpi-client/src"
export CUDA_VISIBLE_DEVICES=0,1,2 JAX_PLATFORMS=cuda XLA_PYTHON_CLIENT_MEM_FRACTION=0.90
export OPENPI_DATA_HOME=/media/fulei/fuleivla/acm_vla/cache/openpi HF_HUB_OFFLINE=1
export PYTHONDONTWRITEBYTECODE=1 TOKENIZERS_PARALLELISM=false OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1
export http_proxy=http://192.168.32.28:18000 https_proxy=http://192.168.32.28:18000

printf 'Starting formal pi0.5 training on 3 H800 at %s\n' "$(date -Iseconds)"
exec "$policy/.venv/bin/python" -u "$run/source/train_pi05_h800.py" --prepared "$run/prepared" \
    --base "$repo/cache/memharvest_v33/weights/pi05_base" --out "$run/formal-h800" \
    --compilation-cache "$run/benchmark-h800/jax_cache" --steps 30000 --micro-batch 33 \
    --first-checkpoint 100 --checkpoint-interval 1000
