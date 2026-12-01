#!/usr/bin/env bash
set -euo pipefail
R=/media/fulei/fuleivla/ecm_vla/runs/robomme_physttt_m2_20261129
name=${1:?m2_ours or m2_nogate}
. "$R/source/env.sh" "$name"
test -f "$R/audit/tests.json"
"$M2_PYTHON" -B -c 'import json; from pathlib import Path; assert json.loads(Path("audit/tests.json").read_text())["all_passed"]'
if test -f "$M2_WORK/pid"; then
    old_pid=$(cat "$M2_WORK/pid")
    if kill -0 "$old_pid" 2>/dev/null; then echo "Existing PID $old_pid"; exit 1; fi
fi
flags=()
if test "$name" = m2_nogate; then flags+=(--disable-vis-gate); fi
nohup setsid "$M2_PYTHON" -B -u "$R/source/train_robomme_physttt.py" \
    --run "$name" --steps 20000 --micro-batch 36 --seed 20261129 \
    --first-checkpoint 2000 --checkpoint-interval 4000 --p-occ .30 "${flags[@]}" \
    < /dev/null > "$M2_WORK/train.log" 2>&1 &
echo $! > "$M2_WORK/pid"
cat "$M2_WORK/pid"
