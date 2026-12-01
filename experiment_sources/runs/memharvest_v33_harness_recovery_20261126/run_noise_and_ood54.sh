#!/usr/bin/env bash
set -euo pipefail

BASE=/media/fulei/fuleivla/ecm_vla/runs/memharvest_v33_harness_recovery_20261126
RUN_PY=$BASE/source-v3/run.py
PLAN54=$BASE/plans/plan_ood_54.json

TTT_CKPT=/media/fulei/fuleivla/ecm_vla/runs/memharvest_v33_physttt_rel_pi05_20261127/train/checkpoints/20000
TTT_ASSETS=/media/fulei/fuleivla/ecm_vla/runs/memharvest_v33_physttt_rel_pi05_20261127/train/assets

GEO_CKPT=/media/fulei/fuleivla/ecm_vla/runs/memharvest_v33_geo_ph_pi05_20261127/train/checkpoints/20000
GEO_ASSETS=/media/fulei/fuleivla/ecm_vla/runs/memharvest_v33_geo_ph_pi05_20261127/train/assets

BASE_CKPT=/media/fulei/fuleivla/ecm_vla/runs/memharvest_v33_pi05_20261124/formal-h800/checkpoints/20000
BASE_ASSETS=/media/fulei/fuleivla/ecm_vla/runs/memharvest_v33_pi05_20261124/formal-h800/assets

echo "=== [1/5] PhysTTT-Rel-pi0.5 20k on 18-case OOD @ 15mm outdoor depth noise ==="
/usr/bin/python3 -u "$RUN_PY" --name physttt-20k-ood18-noise15-v31 --checkpoint-dir "$TTT_CKPT" --assets-dir "$TTT_ASSETS" --checkpoint-step 20000 --policy-mode physttt --geo-stats "$TTT_ASSETS/geo_stats.json" --depth-noise-mm 15.0

echo "=== [2/5] PhysTTT-Rel-pi0.5 20k on 18-case OOD @ 25mm outdoor depth noise ==="
/usr/bin/python3 -u "$RUN_PY" --name physttt-20k-ood18-noise25-v31 --checkpoint-dir "$TTT_CKPT" --assets-dir "$TTT_ASSETS" --checkpoint-step 20000 --policy-mode physttt --geo-stats "$TTT_ASSETS/geo_stats.json" --depth-noise-mm 25.0

echo "=== [3/5] PhysTTT-Rel-pi0.5 20k on 54-case expanded OOD ==="
/usr/bin/python3 -u "$RUN_PY" --name physttt-20k-ood54-v31 --plan "$PLAN54" --checkpoint-dir "$TTT_CKPT" --assets-dir "$TTT_ASSETS" --checkpoint-step 20000 --policy-mode physttt --geo-stats "$TTT_ASSETS/geo_stats.json"

echo "=== [4/5] World-Geo-PH-pi0.5 20k on 54-case expanded OOD ==="
/usr/bin/python3 -u "$RUN_PY" --name geoph-20k-ood54-v31 --plan "$PLAN54" --checkpoint-dir "$GEO_CKPT" --assets-dir "$GEO_ASSETS" --checkpoint-step 20000 --policy-mode geo_ph --geo-stats "$GEO_ASSETS/geo_stats.json"

echo "=== [5/5] Base-20k on 54-case expanded OOD ==="
/usr/bin/python3 -u "$RUN_PY" --name base20k-ood54-v31 --plan "$PLAN54" --checkpoint-dir "$BASE_CKPT" --assets-dir "$BASE_ASSETS" --checkpoint-step 20000 --policy-mode vanilla

echo "=== ALL 5 NOISE-PK & OOD-54 EVALUATIONS COMPLETED ==="
