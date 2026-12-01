#!/usr/bin/env bash
set -Eeuo pipefail
BASE=/media/fulei/fuleivla/ecm_vla/runs/memharvest_v33_harness_recovery_20261126
cd "$BASE"
RUNS=/media/fulei/fuleivla/ecm_vla/runs
OUT="$BASE/source-v3/journal-closure"
PLAN0="$BASE/plans/plan_0mm_9.json"
PLAN18="$RUNS/memharvest_v33_dagger_ft20k_20261126/interim-6000-20261126/plan.json"
PLAN54="$BASE/plans/plan_ood_54.json"
mkdir -p "$OUT" "$BASE/source-v3/.m1-tmp"
exec 9>"$BASE/source-v3/journal-closure.lock"
flock -n 9
export PYTHONDONTWRITEBYTECODE=1
export CUDA_VISIBLE_DEVICES=''
export TMPDIR="$BASE/source-v3/.m1-tmp"
trap 'echo "$(date -Is) JOURNAL_CLOSURE_FAILED line=$LINENO exit=$?"' ERR

TOTAL=18
index=0
while IFS='|' read -r name mode model folder plan_kind iso_mode disable_str noise_mm pure_flag; do
    index=$((index + 1))
    checkpoint="$RUNS/$model/$folder/checkpoints/20000"
    assets="$RUNS/$model/$folder/assets"
    [[ -d "$checkpoint/params" && -f "$assets/norm_stats.json" ]]
    if [[ -f "$OUT/$name/comparison.json" ]]; then
        echo "$(date -Is) [$index/$TOTAL] SKIP_DONE $name"
        continue
    fi
    [[ ! -e "$OUT/$name" ]]
    case "$plan_kind" in
        0)  selected_plan=$PLAN0 ;;
        18) selected_plan=$PLAN18 ;;
        54) selected_plan=$PLAN54 ;;
        *)  echo "Invalid plan_kind=$plan_kind" >&2; exit 2 ;;
    esac
    args=(--name "source-v3/journal-closure/$name" --plan "$selected_plan"
          --checkpoint-dir "$checkpoint" --assets-dir "$assets" --checkpoint-step 20000
          --policy-mode "$mode" --isolation-mode "$iso_mode"
          --vlm-gpu auto --policy-gpu auto --isolated-sam3)
    if [[ "$mode" != vanilla && "$mode" != ph_only ]]; then
        [[ -f "$assets/geo_stats.json" ]]
        args+=(--geo-stats "$assets/geo_stats.json")
    fi
    if [[ -n "$disable_str" ]]; then
        read -r -a dis_arr <<< "$disable_str"
        args+=(--disable "${dis_arr[@]}")
    fi
    if [[ "$noise_mm" != "0" ]]; then
        args+=(--depth-noise-mm "$noise_mm")
    fi
    if [[ "$pure_flag" == "true" ]]; then
        args+=(--pure-vla)
    fi
    echo "$(date -Is) [$index/$TOTAL] START $name (mode=$mode plan=$plan_kind iso=$iso_mode disable='$disable_str' noise=$noise_mm pure=$pure_flag)"
    /usr/bin/python3 -B -u "$BASE/source-v3/run.py" "${args[@]}"
    echo "$(date -Is) [$index/$TOTAL] COMPLETED $name"
done <<'QUEUE'
relonly-20k-0mm-v31|rel_only|memharvest_v33_rel_only_pi05_20261128|train|0|depth_aware||0|false
nogate-20k-0mm-v31|physttt_nogate|memharvest_v33_physttt_nogate_pi05_20261128|train|0|depth_aware||0|false
physttt-20k-ood18-no-isolation|physttt|memharvest_v33_physttt_rel_pi05_20261127|train|18|none||0|false
a6v3-20k-ood18-purevla|seq_physttt_v3|memharvest_v33_seq_physttt_v3_20261129|train|18|depth_aware||0|true
a6v3-20k-ood18-v31|seq_physttt_v3|memharvest_v33_seq_physttt_v3_20261129|train|18|depth_aware||0|false
physttt-20k-ood18-no-preclose|physttt|memharvest_v33_physttt_rel_pi05_20261127|train|18|depth_aware|preclose_guard|0|false
physttt-20k-ood18-no-detach|physttt|memharvest_v33_physttt_rel_pi05_20261127|train|18|depth_aware|detach cautious_memory|0|false
physttt-20k-ood18-no-driftback|physttt|memharvest_v33_physttt_rel_pi05_20261127|train|18|depth_aware|drift_back|0|false
physttt-20k-ood18-telemetry-only|physttt|memharvest_v33_physttt_rel_pi05_20261127|train|18|depth_aware|diagnosis|0|false
geoph-20k-ood18-noise15-v31|geo_ph|memharvest_v33_geo_ph_pi05_20261127|train|18|depth_aware||15.0|false
geoph-20k-ood18-noise25-v31|geo_ph|memharvest_v33_geo_ph_pi05_20261127|train|18|depth_aware||25.0|false
scratch-20k-ood54-v31|vanilla|memharvest_v33_dagger_scratch20k_20261127|train|54|depth_aware||0|false
phonly-20k-ood54-v31|ph_only|memharvest_v33_ph_only_pi05_20261127|train|54|depth_aware||0|false
a5-noocc-20k-ood18-purevla|physttt|memharvest_v33_physttt_rel_noocc_20261130|train|18|depth_aware||0|true
a5-noocc-20k-ood54-v31|physttt|memharvest_v33_physttt_rel_noocc_20261130|train|54|depth_aware||0|false
a5-seed2-20k-0mm-v31|physttt|memharvest_v33_physttt_rel_seed2_20261130|train|0|depth_aware||0|false
a5-seed2-20k-ood18-purevla|physttt|memharvest_v33_physttt_rel_seed2_20261130|train|18|depth_aware||0|true
a5-seed2-20k-ood54-v31|physttt|memharvest_v33_physttt_rel_seed2_20261130|train|54|depth_aware||0|false
QUEUE
echo "$(date -Is) JOURNAL_CLOSURE_COMPLETED 18/18"
