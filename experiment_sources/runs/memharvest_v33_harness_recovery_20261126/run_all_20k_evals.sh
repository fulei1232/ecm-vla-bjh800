#!/usr/bin/env bash
set -euo pipefail

BASE=/media/fulei/fuleivla/ecm_vla/runs/memharvest_v33_harness_recovery_20261126
RUN_PY=$BASE/source-v3/run.py
PLAN0=$BASE/plans/plan_0mm_9.json

TTT_CKPT=/media/fulei/fuleivla/ecm_vla/runs/memharvest_v33_physttt_rel_pi05_20261127/train/checkpoints/20000
TTT_ASSETS=/media/fulei/fuleivla/ecm_vla/runs/memharvest_v33_physttt_rel_pi05_20261127/train/assets

PH_CKPT=/media/fulei/fuleivla/ecm_vla/runs/memharvest_v33_ph_only_pi05_20261127/train/checkpoints/20000
PH_ASSETS=/media/fulei/fuleivla/ecm_vla/runs/memharvest_v33_ph_only_pi05_20261127/train/assets

GEO_CKPT=/media/fulei/fuleivla/ecm_vla/runs/memharvest_v33_geo_ph_pi05_20261127/train/checkpoints/20000
GEO_ASSETS=/media/fulei/fuleivla/ecm_vla/runs/memharvest_v33_geo_ph_pi05_20261127/train/assets

echo "=== [1/6] PhysTTT-Rel-pi0.5 20k on calibrated plan_0mm_9 ==="
/usr/bin/python3 -u "$RUN_PY" --name physttt-20k-0mm-v31 --plan "$PLAN0" --checkpoint-dir "$TTT_CKPT" --assets-dir "$TTT_ASSETS" --checkpoint-step 20000 --policy-mode physttt --geo-stats "$TTT_ASSETS/geo_stats.json"

echo "=== [2/6] PhysTTT-Rel-pi0.5 20k on 18-case OOD (50/100mm) ==="
/usr/bin/python3 -u "$RUN_PY" --name physttt-20k-ood18-v31 --checkpoint-dir "$TTT_CKPT" --assets-dir "$TTT_ASSETS" --checkpoint-step 20000 --policy-mode physttt --geo-stats "$TTT_ASSETS/geo_stats.json"

echo "=== [3/6] PH-Only-pi0.5 20k on calibrated plan_0mm_9 ==="
/usr/bin/python3 -u "$RUN_PY" --name phonly-20k-0mm-v31 --plan "$PLAN0" --checkpoint-dir "$PH_CKPT" --assets-dir "$PH_ASSETS" --checkpoint-step 20000 --policy-mode ph_only

echo "=== [4/6] PH-Only-pi0.5 20k on 18-case OOD (50/100mm) ==="
/usr/bin/python3 -u "$RUN_PY" --name phonly-20k-ood18-v31 --checkpoint-dir "$PH_CKPT" --assets-dir "$PH_ASSETS" --checkpoint-step 20000 --policy-mode ph_only

echo "=== [5/6] World-Geo-PH-pi0.5 20k on calibrated plan_0mm_9 ==="
/usr/bin/python3 -u "$RUN_PY" --name geoph-20k-0mm-v31 --plan "$PLAN0" --checkpoint-dir "$GEO_CKPT" --assets-dir "$GEO_ASSETS" --checkpoint-step 20000 --policy-mode geo_ph --geo-stats "$GEO_ASSETS/geo_stats.json"

echo "=== [6/6] World-Geo-PH-pi0.5 20k on 18-case OOD (50/100mm) ==="
/usr/bin/python3 -u "$RUN_PY" --name geoph-20k-ood18-v31 --checkpoint-dir "$GEO_CKPT" --assets-dir "$GEO_ASSETS" --checkpoint-step 20000 --policy-mode geo_ph --geo-stats "$GEO_ASSETS/geo_stats.json"

echo "=== ALL 6 FINAL 20k EVALUATIONS COMPLETED ==="
