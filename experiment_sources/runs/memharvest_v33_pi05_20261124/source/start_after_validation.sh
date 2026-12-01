#!/usr/bin/env bash
set -euo pipefail

repo=/media/fulei/fuleivla/ecm_vla
run=$repo/runs/memharvest_v33_pi05_20261124
collection=$repo/runs/memharvest_v33_collection_v2_20261124
policy=/media/fulei/fuleivla/adaptive_evidence_acquisition_20261009/vendor/robomme_policy_learning

exec 9>"$run/train.lock"
flock -n 9
printf 'Waiting for collection completion and the full camera manifest\n'
until [[ -s "$run/prepared/validated.json" ]]; do
    if ! kill -0 "$(cat "$run/prepare.pid")" 2>/dev/null; then
        printf 'Camera verification exited without a passing manifest\n' >&2
        exit 2
    fi
    sleep 10
done
test "$(cat "$collection/status")" = COMPLETED
test -s "$run/smoke/completed.json"
test -s "$repo/cache/memharvest_v33/weights/pi05_base/download-manifest.json"

while true; do
    mapfile -t available < <(nvidia-smi --query-gpu=index,memory.used --format=csv,noheader,nounits |
        awk -F, '$1 < 7 && $2 < 128 {print $1}')
    if (("${#available[@]}" >= 4)); then break; fi
    printf 'Waiting for four free training GPUs, currently %s free\n' "${#available[@]}"
    sleep 15
done
export CUDA_VISIBLE_DEVICES
CUDA_VISIBLE_DEVICES=$(IFS=,; printf '%s' "${available[*]:0:4}")
printf 'Starting formal pi0.5 training on GPU %s at %s\n' "$CUDA_VISIBLE_DEVICES" "$(date -Iseconds)"
export PYTHONPATH="$policy/src:$policy/packages/openpi-client/src"
export OPENPI_DATA_HOME=/root/.cache/openpi HF_HUB_OFFLINE=1 JAX_PLATFORMS=cuda XLA_PYTHON_CLIENT_MEM_FRACTION=0.9
export PYTHONDONTWRITEBYTECODE=1 TOKENIZERS_PARALLELISM=false OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1
export http_proxy=http://192.168.32.28:18000 https_proxy=http://192.168.32.28:18000
exec "$policy/.venv/bin/python" -u "$run/source/train_pi05.py" --prepared "$run/prepared" \
    --base "$repo/cache/memharvest_v33/weights/pi05_base" --out "$run/formal" --steps 30000
