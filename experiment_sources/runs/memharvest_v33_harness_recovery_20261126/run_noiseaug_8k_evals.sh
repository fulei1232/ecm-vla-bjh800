#!/usr/bin/env bash
set -euo pipefail

BASE=/media/fulei/fuleivla/ecm_vla/runs/memharvest_v33_harness_recovery_20261126
RUN_PY=$BASE/source-v3/run.py
PLAN0=$BASE/plans/plan_0mm_9.json
CKPT=/media/fulei/fuleivla/ecm_vla/runs/memharvest_v33_physttt_rel_noiseaug_20261128/train/checkpoints/8000
ASSETS=/media/fulei/fuleivla/ecm_vla/runs/memharvest_v33_physttt_rel_noiseaug_20261128/train/assets

echo "=== [1/4] PhysTTT-Rel-NoiseAug 8k on 18-case OOD @ 15mm outdoor depth noise ==="
/usr/bin/python3 -u "$RUN_PY" --name physttt-noiseaug-8k-ood18-noise15-v31 --checkpoint-dir "$CKPT" --assets-dir "$ASSETS" --checkpoint-step 8000 --policy-mode physttt --geo-stats "$ASSETS/geo_stats.json" --depth-noise-mm 15.0

echo "=== [2/4] PhysTTT-Rel-NoiseAug 8k on 18-case OOD @ 25mm outdoor depth noise ==="
/usr/bin/python3 -u "$RUN_PY" --name physttt-noiseaug-8k-ood18-noise25-v31 --checkpoint-dir "$CKPT" --assets-dir "$ASSETS" --checkpoint-step 8000 --policy-mode physttt --geo-stats "$ASSETS/geo_stats.json" --depth-noise-mm 25.0

echo "=== [3/4] PhysTTT-Rel-NoiseAug 8k on 18-case OOD @ 0mm clean ==="
/usr/bin/python3 -u "$RUN_PY" --name physttt-noiseaug-8k-ood18-v31 --checkpoint-dir "$CKPT" --assets-dir "$ASSETS" --checkpoint-step 8000 --policy-mode physttt --geo-stats "$ASSETS/geo_stats.json"

echo "=== [4/4] PhysTTT-Rel-NoiseAug 8k on calibrated plan_0mm_9 ==="
/usr/bin/python3 -u "$RUN_PY" --name physttt-noiseaug-8k-0mm-v31 --plan "$PLAN0" --checkpoint-dir "$CKPT" --assets-dir "$ASSETS" --checkpoint-step 8000 --policy-mode physttt --geo-stats "$ASSETS/geo_stats.json"

echo "=== ALL 4 NOISEAUG-8K EVALUATIONS COMPLETED ==="
