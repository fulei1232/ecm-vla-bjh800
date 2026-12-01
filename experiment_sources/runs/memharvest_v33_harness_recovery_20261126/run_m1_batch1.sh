#!/usr/bin/env bash
set -Eeuo pipefail
BASE=/media/fulei/fuleivla/ecm_vla/runs/memharvest_v33_harness_recovery_20261126
cd "$BASE"
RUNS=/media/fulei/fuleivla/ecm_vla/runs
OUT="$BASE/source-v3/m1-batch1"
PLAN18="$RUNS/memharvest_v33_dagger_ft20k_20261126/interim-6000-20261126/plan.json"
PLAN54="$BASE/plans/plan_ood_54.json"
mkdir -p "$OUT" "$BASE/source-v3/.m1-tmp"
exec 9>"$BASE/source-v3/m1-batch1.lock"
flock -n 9
export PYTHONDONTWRITEBYTECODE=1
export CUDA_VISIBLE_DEVICES=''
export TMPDIR="$BASE/source-v3/.m1-tmp"
trap 'echo "M1_BATCH_FAILED line=$LINENO exit=$?"' ERR
index=0
while IFS='|' read -r name mode model folder plan pure; do
    index=$((index + 1))
    checkpoint="$RUNS/$model/$folder/checkpoints/20000"
    assets="$RUNS/$model/$folder/assets"
    [[ -d "$checkpoint/params" && -f "$assets/norm_stats.json" ]]
    [[ ! -e "$OUT/$name" ]]
    selected_plan=$PLAN18
    [[ "$plan" == 18 ]] || selected_plan=$PLAN54
    args=(--name "source-v3/m1-batch1/$name" --plan "$selected_plan"
          --checkpoint-dir "$checkpoint" --assets-dir "$assets" --checkpoint-step 20000
          --policy-mode "$mode" --vlm-gpu auto --policy-gpu auto --isolated-sam3 --dump-trace)
    if [[ "$mode" != vanilla ]]; then
        args+=(--geo-stats "$assets/geo_stats.json")
    fi
    if [[ "$pure" == true ]]; then
        args+=(--pure-vla)
    fi
    echo "[$index/7] $name"
    /usr/bin/python3 -B -u "$BASE/source-v3/run.py" "${args[@]}"
    echo "[$index/7] COMPLETED $name"
done <<'QUEUE'
relonly-20k-ood54-v31|rel_only|memharvest_v33_rel_only_pi05_20261128|train|54|false
nogate-20k-ood54-v31|physttt_nogate|memharvest_v33_physttt_nogate_pi05_20261128|train|54|false
base-20k-ood18-purevla|vanilla|memharvest_v33_pi05_20261124|formal-h800|18|true
geoph-20k-ood18-purevla|geo_ph|memharvest_v33_geo_ph_pi05_20261127|train|18|true
physttt-20k-ood18-purevla|physttt|memharvest_v33_physttt_rel_pi05_20261127|train|18|true
relonly-20k-ood18-purevla|rel_only|memharvest_v33_rel_only_pi05_20261128|train|18|true
nogate-20k-ood18-purevla|physttt_nogate|memharvest_v33_physttt_nogate_pi05_20261128|train|18|true
QUEUE
echo 'M1_BATCH_COMPLETED 7/7'
