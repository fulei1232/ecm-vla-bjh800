#!/usr/bin/env bash
set -euo pipefail

BASE=/media/fulei/fuleivla/ecm_vla/runs/memharvest_v33_harness_recovery_20261126
RUN_PY=$BASE/source-v3/run.py
PLAN0=$BASE/plans/plan_0mm_9.json
PLAN54=$BASE/plans/plan_ood_54.json

A6_CKPT=/media/fulei/fuleivla/ecm_vla/runs/memharvest_v33_seq_physttt_selfcheck_20261128/train/checkpoints/20000
A6_ASSETS=/media/fulei/fuleivla/ecm_vla/runs/memharvest_v33_seq_physttt_selfcheck_20261128/train/assets

A5A_CKPT=/media/fulei/fuleivla/ecm_vla/runs/memharvest_v33_rel_only_pi05_20261128/train/checkpoints/20000
A5A_ASSETS=/media/fulei/fuleivla/ecm_vla/runs/memharvest_v33_rel_only_pi05_20261128/train/assets

A5B_CKPT=/media/fulei/fuleivla/ecm_vla/runs/memharvest_v33_physttt_nogate_pi05_20261128/train/checkpoints/20000
A5B_ASSETS=/media/fulei/fuleivla/ecm_vla/runs/memharvest_v33_physttt_nogate_pi05_20261128/train/assets

echo "=== [1/7] A6 SeqPhysTTT-SelfCheck 20k (neural-close-guard) on 18-case OOD ==="
/usr/bin/python3 -u "$RUN_PY" --name seq-physttt-20k-ood18-v31 --checkpoint-dir "$A6_CKPT" --assets-dir "$A6_ASSETS" --checkpoint-step 20000 --policy-mode seq_physttt --geo-stats "$A6_ASSETS/geo_stats.json" --neural-close-guard

echo "=== [2/7] A6 SeqPhysTTT-SelfCheck 20k (neural-close-guard) on calibrated 0mm ==="
/usr/bin/python3 -u "$RUN_PY" --name seq-physttt-20k-0mm-v31 --plan "$PLAN0" --checkpoint-dir "$A6_CKPT" --assets-dir "$A6_ASSETS" --checkpoint-step 20000 --policy-mode seq_physttt --geo-stats "$A6_ASSETS/geo_stats.json" --neural-close-guard

echo "=== [3/7] A5a Rel-Only 20k on 18-case OOD ==="
/usr/bin/python3 -u "$RUN_PY" --name relonly-20k-ood18-v31 --checkpoint-dir "$A5A_CKPT" --assets-dir "$A5A_ASSETS" --checkpoint-step 20000 --policy-mode rel_only --geo-stats "$A5A_ASSETS/geo_stats.json"

echo "=== [4/7] A5b PhysTTT-NoGate 20k on 18-case OOD ==="
/usr/bin/python3 -u "$RUN_PY" --name nogate-20k-ood18-v31 --checkpoint-dir "$A5B_CKPT" --assets-dir "$A5B_ASSETS" --checkpoint-step 20000 --policy-mode physttt_nogate --geo-stats "$A5B_ASSETS/geo_stats.json"

echo "=== [5/7] A6 SeqPhysTTT-SelfCheck 20k (neural-close-guard) on 54-case expanded OOD ==="
/usr/bin/python3 -u "$RUN_PY" --name seq-physttt-20k-ood54-v31 --plan "$PLAN54" --checkpoint-dir "$A6_CKPT" --assets-dir "$A6_ASSETS" --checkpoint-step 20000 --policy-mode seq_physttt --geo-stats "$A6_ASSETS/geo_stats.json" --neural-close-guard

echo "=== [6/7] A5a Rel-Only 20k on 54-case expanded OOD ==="
/usr/bin/python3 -u "$RUN_PY" --name relonly-20k-ood54-v31 --plan "$PLAN54" --checkpoint-dir "$A5A_CKPT" --assets-dir "$A5A_ASSETS" --checkpoint-step 20000 --policy-mode rel_only --geo-stats "$A5A_ASSETS/geo_stats.json"

echo "=== [7/7] A5b PhysTTT-NoGate 20k on 54-case expanded OOD ==="
/usr/bin/python3 -u "$RUN_PY" --name nogate-20k-ood54-v31 --plan "$PLAN54" --checkpoint-dir "$A5B_CKPT" --assets-dir "$A5B_ASSETS" --checkpoint-step 20000 --policy-mode physttt_nogate --geo-stats "$A5B_ASSETS/geo_stats.json"

echo "=== ALL 7 FINAL SHOWDOWN EVALUATIONS COMPLETED ==="
