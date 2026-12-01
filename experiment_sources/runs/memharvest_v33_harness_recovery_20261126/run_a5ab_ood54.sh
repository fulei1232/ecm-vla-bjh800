#!/usr/bin/env bash
set -euo pipefail
BASE=/media/fulei/fuleivla/ecm_vla/runs/memharvest_v33_harness_recovery_20261126
RUN_PY=$BASE/source-v3/run.py
PLAN54=$BASE/plans/plan_ood_54.json

A5A_CKPT=/media/fulei/fuleivla/ecm_vla/runs/memharvest_v33_rel_only_pi05_20261128/train/checkpoints/20000
A5A_ASSETS=/media/fulei/fuleivla/ecm_vla/runs/memharvest_v33_rel_only_pi05_20261128/train/assets

A5B_CKPT=/media/fulei/fuleivla/ecm_vla/runs/memharvest_v33_physttt_nogate_pi05_20261128/train/checkpoints/20000
A5B_ASSETS=/media/fulei/fuleivla/ecm_vla/runs/memharvest_v33_physttt_nogate_pi05_20261128/train/assets

echo "=== [1/2] A5a Rel-Only 20k on 54-case expanded OOD ==="
/usr/bin/python3 -u "$RUN_PY" --name relonly-20k-ood54-v31 --plan "$PLAN54" --checkpoint-dir "$A5A_CKPT" --assets-dir "$A5A_ASSETS" --checkpoint-step 20000 --policy-mode rel_only --geo-stats "$A5A_ASSETS/geo_stats.json"

echo "=== [2/2] A5b PhysTTT-NoGate 20k on 54-case expanded OOD ==="
/usr/bin/python3 -u "$RUN_PY" --name nogate-20k-ood54-v31 --plan "$PLAN54" --checkpoint-dir "$A5B_CKPT" --assets-dir "$A5B_ASSETS" --checkpoint-step 20000 --policy-mode physttt_nogate --geo-stats "$A5B_ASSETS/geo_stats.json"

echo "=== A5a & A5b 54-CASE OOD COMPLETED ==="
