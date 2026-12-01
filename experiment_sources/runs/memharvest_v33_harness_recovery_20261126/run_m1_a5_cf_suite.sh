#!/usr/bin/env bash
set -Eeuo pipefail
BASE=/media/fulei/fuleivla/ecm_vla/runs/memharvest_v33_harness_recovery_20261126
RUNS=/media/fulei/fuleivla/ecm_vla/runs
A5="$RUNS/memharvest_v33_physttt_rel_pi05_20261127/train"
CKPT="$A5/checkpoints/20000"
ASSETS="$A5/assets"
OUT="$BASE/source-v3/m1-a5-cf"
PLAN18="$RUNS/memharvest_v33_dagger_ft20k_20261126/interim-6000-20261126/plan.json"

cd "$BASE"
mkdir -p "$OUT" "$BASE/source-v3/.m1-tmp"
exec 9>"$BASE/source-v3/m1-a5-cf.lock"
flock -n 9

export PYTHONDONTWRITEBYTECODE=1
export CUDA_VISIBLE_DEVICES=''
export TMPDIR="$BASE/source-v3/.m1-tmp"
trap 'echo "A5_CF_FAILED line=$LINENO exit=$?"' ERR

index=0
total=4
while IFS='|' read -r name extra_flags; do
    index=$((index + 1))
    if [[ -f "$OUT/$name/comparison.json" ]]; then
        echo "[$index/$total] SKIP $name"
        continue
    fi
    [[ ! -e "$OUT/$name" ]] || rm -rf "$OUT/$name"
    args=(
        --name "source-v3/m1-a5-cf/$name"
        --plan "$PLAN18"
        --checkpoint-dir "$CKPT"
        --assets-dir "$ASSETS"
        --checkpoint-step 20000
        --policy-mode physttt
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
a5-20k-ood18-purevla-cf-eta-zero|--pure-vla --cf-eta-zero
a5-20k-ood18-purevla-cf-force-write|--pure-vla --cf-force-write
a5-20k-ood18-purevla-cf-shuffle-w|--pure-vla --cf-shuffle-w
a5-20k-ood18-v31-trace|
QUEUE

echo "[$(date -Is)] A5_CF_SUITE_COMPLETED 4/4"
