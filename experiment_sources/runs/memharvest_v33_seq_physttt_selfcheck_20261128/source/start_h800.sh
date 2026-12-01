#!/usr/bin/env bash
set -euo pipefail
source /media/fulei/fuleivla/ecm_vla/runs/memharvest_v33_seq_physttt_selfcheck_20261128/source/env.sh
exec 9>"$scope/train.lock"
flock -n 9
printf '%s\n' "$$" > "$scope/train.pid"
exec "$policy/.venv/bin/python" -u "$scope/source/train_seq_physttt.py" \
 --prepared /media/fulei/fuleivla/ecm_vla/runs/memharvest_v33_dagger_ft20k_20261126/prepared \
 --base /media/fulei/fuleivla/ecm_vla/cache/memharvest_v33/weights/pi05_base \
 --steps 20000 --micro-batch 32 --seed 20261128 --first-checkpoint 100 --checkpoint-interval 1000
