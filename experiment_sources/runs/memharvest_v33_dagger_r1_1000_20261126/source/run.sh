#!/bin/bash
set -euo pipefail
repo=/media/fulei/fuleivla/ecm_vla
scope="$repo/runs/memharvest_v33_dagger_r1_1000_20261126"
export PYTHONPATH="$scope/source:$scope/source/runtime:$repo/runs/memharvest_v33_collection_v2_20261124/source:$repo/harvest_agent/v33:$repo/cache/memharvest_v33/simulation/mujoco_orchard:$repo/cache/memharvest_v33/simulation/venv/lib/python3.12/site-packages"
export MUJOCO_GL=egl MUJOCO_EGL_DEVICE_ID=5 OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
export NO_PROXY=127.0.0.1,localhost no_proxy=127.0.0.1,localhost
if [[ "$1" == "expand" ]]; then exec python3 -P "$scope/source/expand_plan.py"; fi
if [[ "$1" == "audit" ]]; then exec python3 -P "$scope/source/audit_physics.py"; fi
exec python3 -P "$scope/source/collect_dagger.py" "$@" --root "$scope"
