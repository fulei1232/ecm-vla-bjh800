#!/usr/bin/env bash
set -Eeuo pipefail

BASE=/media/fulei/fuleivla/ecm_vla/runs/memharvest_v33_harness_recovery_20261126
RUNS=/media/fulei/fuleivla/ecm_vla/runs
A6="$RUNS/memharvest_v33_seq_physttt_v2_20261129/train"
CKPT="$A6/checkpoints/20000"
ASSETS="$A6/assets"
OUT="$BASE/source-v3/m1-a6v2-20k"
PLAN18="$RUNS/memharvest_v33_dagger_ft20k_20261126/interim-6000-20261126/plan.json"
PLAN54="$BASE/plans/plan_ood_54.json"

cd "$BASE"
mkdir -p "$OUT" "$BASE/source-v3/.m1-tmp"
exec 9>"$BASE/source-v3/m1-a6v2-20k.lock"
flock -n 9

export PYTHONDONTWRITEBYTECODE=1
export CUDA_VISIBLE_DEVICES=''
export TMPDIR="$BASE/source-v3/.m1-tmp"
trap 'echo "A6V2_SUITE_FAILED line=$LINENO exit=$?"' ERR

echo "[$(date -Is)] WAITING for A6-v2 checkpoint 20000 at $CKPT"
deadline=$(( $(date +%s) + 14400 ))
while true; do
    ready=$(/usr/bin/python3 - "$A6/last-checkpoint.json" "$CKPT" <<'PY'
import json, sys
from pathlib import Path
lc = Path(sys.argv[1])
ckpt = Path(sys.argv[2])
ok = False
if lc.is_file() and (ckpt / '_CHECKPOINT_METADATA').is_file() and (ckpt / 'params').is_dir():
    try:
        data = json.loads(lc.read_text())
        ok = int(data.get('step', 0)) >= 20000
    except Exception:
        ok = False
print('1' if ok else '0')
PY
)
    if [[ "$ready" == "1" ]]; then
        echo "[$(date -Is)] DETECTED A6-v2 checkpoint 20000 ready; settling 15s..."
        sleep 15
        break
    fi
    if [[ $(date +%s) -ge $deadline ]]; then
        echo "[$(date -Is)] TIMEOUT waiting for A6-v2 checkpoint 20000"
        exit 124
    fi
    sleep 60
done

[[ -d "$CKPT/params" && -f "$ASSETS/norm_stats.json" && -f "$ASSETS/geo_stats.json" ]]

index=0
total=8
while IFS='|' read -r name plan extra_flags; do
    index=$((index + 1))
    if [[ -f "$OUT/$name/comparison.json" ]]; then
        echo "[$index/$total] SKIP already completed $name"
        continue
    fi
    [[ ! -e "$OUT/$name" ]] || { echo "Removing stale incomplete dir $OUT/$name"; rm -rf "$OUT/$name"; }
    selected_plan=$PLAN18
    [[ "$plan" == 18 ]] || selected_plan=$PLAN54
    args=(
        --name "source-v3/m1-a6v2-20k/$name"
        --plan "$selected_plan"
        --checkpoint-dir "$CKPT"
        --assets-dir "$ASSETS"
        --checkpoint-step 20000
        --policy-mode seq_physttt_v2
        --geo-stats "$ASSETS/geo_stats.json"
        --vlm-gpu auto
        --policy-gpu auto
        --isolated-sam3
        --dump-trace
    )
    if [[ -n "$extra_flags" ]]; then
        # shellcheck disable=SC2206
        extra_arr=($extra_flags)
        args+=("${extra_arr[@]}")
    fi
    echo "[$(date -Is)] [$index/$total] START $name"
    /usr/bin/python3 -B -u "$BASE/source-v3/run.py" "${args[@]}"
    echo "[$(date -Is)] [$index/$total] COMPLETED $name"
done <<'QUEUE'
a6v2-20k-ood18-purevla|18|--pure-vla
a6v2-20k-ood18-v31|18|
a6v2-20k-ood18-neuralguard|18|--neural-close-guard
a6v2-20k-ood54-v31|54|
a6v2-20k-ood18-purevla-cf-eta-zero|18|--pure-vla --cf-eta-zero
a6v2-20k-ood18-purevla-cf-force-write|18|--pure-vla --cf-force-write
a6v2-20k-ood18-purevla-cf-shuffle-w|18|--pure-vla --cf-shuffle-w
a6v2-20k-ood18-v31-cf-force-write|18|--cf-force-write
QUEUE

echo "[$(date -Is)] A6V2_20K_SUITE_COMPLETED 8/8"
