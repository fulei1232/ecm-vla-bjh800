#!/usr/bin/env bash
set -euo pipefail

repo=$1
run=$2
src="$repo/harvest_agent/v33"
cache="$repo/cache/memharvest_v33"
sim="$cache/simulation"
sam="$cache/sam3-runtime"
cfg="$repo/runs/memharvest_v33_preflight_20261123/layout-candidates.json"
eg2="$repo/fruit_picking/assets/rm75b_eg2/rm75b_eg2.urdf"
weights="$cache/weights/SAM3-Fingsinz/sam3.pt"
revision=31cb7e624e4fe95301b1be1d4e809111593d2e45
seed=5210000
count=400

mkdir -- "$run"
mkdir -p -- "$run/frames" "$run/source/harness"
cp -- "$0" "$run/launch.sh"
cp -- "$src/"{i0_validate.py,orchard.py,perception.py,layout_candidates.py,scan.py} "$run/source/"
cp -- "$src/harness/isolate.py" "$run/source/harness/"
cp -- "$cfg" "$run/layouts.json"
sha256sum "$repo/memharvest_v3_3.md" "$run/layouts.json" "$run/launch.sh" "$run/source/"*.py \
    "$run/source/harness/isolate.py" "$sim/mujoco_orchard/placement.json" "$eg2" > "$run/inputs.sha256"
python3 - "$run" "$revision" <<'PY'
import json
import sys
from pathlib import Path

run, revision = sys.argv[1:]
protocol = dict(
    stage='I0', scene_count=400, seed_start=5210000, seed_end=5210399, layouts=5, per_layout=80,
    resolution=[640, 480], poses=['rest', 'target approach'],
    normal_dim_gray_approach_probability=[0.8, 0.1, 0.1], diameter_mm=[50, 58, 62], jitter_cap_mm=25,
    distractor_present_probability=0.7, sam3_prompt='apple', sam3_confidence_threshold=0.5,
    rest_scan_anchors_reused_in_approach=True, sam3_meta_revision=revision,
    sam3_sha256='9999e2341ceef5e136daa386eecb55cb414446a00ac2b55eb2dfd2f7c3cf8c9e',
    radius_scale=1.15, stem_extension_mm=12, primary_padding_mm=0, sensitivity_padding_mm=4,
    missed_nominal_slot_radius_mm=56, retained_opacity_below=0.99,
    aggregation='sum error pixels / sum eligible pixels across both frames of each scene',
    thresholds=[0.02, 0.02, 0.01], offscreen_multisamples=0,
    capture_retry='The earlier EGL render aborted when multisampling blended instance IDs. All scenes recaptured.'
)
with (Path(run) / 'preregistration.json').open('x') as f:
    json.dump(protocol, f, indent=2)
    f.write('\n')
PY

printf 'Run directory %s\n' "$run"
export PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export MUJOCO_GL=egl MUJOCO_EGL_DEVICE_ID=0
pids=()
for layout in 1 2 3 4 5; do
    "$sim/venv/bin/python" -u "$run/source/i0_validate.py" capture \
        --orchard "$sim/mujoco_orchard" --eg2 "$eg2" --layouts "$run/layouts.json" \
        --layout "$layout" --seed-start "$seed" --count "$count" --frames "$run/frames" \
        > "$run/render-layout-$layout.log" 2>&1 &
    pids+=("$!")
done
code=0
for pid in "${pids[@]}"; do
    wait "$pid" || code=1
done
if [[ $code -ne 0 ]]; then
    tail -12 "$run/"render-layout-*.log
    exit "$code"
fi
printf 'Captured %s scenes\n' "$(find "$run/frames" -maxdepth 1 -name '*.npz' | wc -l)"

gpu=$(nvidia-smi --query-gpu=index,memory.used,utilization.gpu --format=csv,noheader,nounits \
    | awk -F, '$2<50 && $3==0 { print $1 }' | tail -1)
test -n "$gpu"
printf 'SAM3 GPU %s\n' "$gpu"
export CUDA_VISIBLE_DEVICES="$gpu" PYTHONPATH="$sam/source-$revision" HF_HUB_OFFLINE=1 TORCH_FORCE_WEIGHTS_ONLY_LOAD=1
"$sam/venv/bin/python" -u "$run/source/i0_validate.py" evaluate \
    --weights "$weights" --frames "$run/frames" --out "$run" --seed-start "$seed" --count "$count" \
    2>&1 | tee "$run/evaluate.log"
