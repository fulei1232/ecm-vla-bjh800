#!/usr/bin/env bash
set -euo pipefail
r=/media/fulei/fuleivla/ecm_vla
o=$r/runs/memharvest_v33_pi05_20261124/gripper-vla-20261125
coll=$r/runs/memharvest_v33_collection_v2_20261124
sim=$r/cache/memharvest_v33/simulation
export PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1
export NO_PROXY=127.0.0.1,localhost no_proxy=127.0.0.1,localhost
export PYTHONPATH="$o/tactile:$coll/source:$r/harvest_agent/v33:$sim/mujoco_orchard:$sim/venv/lib/python3.12/site-packages"
export MUJOCO_GL=egl MUJOCO_EGL_DEVICE_ID=5 GRIP_POLICY_LOCK="$o/policy.lock"
for attempt in {1..120}; do
    if curl -fsS --max-time 2 http://127.0.0.1:23852/health > "$o/policy.json" 2>/dev/null; then break; fi
    sleep 1
done
grep -q '/checkpoints/30000' "$o/policy.json"
for design in stock wide_friction; do
    export GRIP_DESIGN=$design
    code=0
    python3 -P -u "$o/probe.py" "$o/perception-cases.json" run --mode vla --anchor-source perception --sam3-url http://127.0.0.1:23851 \
        --policy-url http://127.0.0.1:23852 --out "$o/perception-$design" > "$o/perception-$design.log" 2>&1 || code=$?
    echo "$code" > "$o/perception-$design.exit"
    test -s "$o/perception-$design/summary.json"
done
