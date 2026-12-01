#!/bin/bash
set -euo pipefail
repo=/media/fulei/fuleivla/ecm_vla
scope="$repo/runs/memharvest_v33_pi05_20261124/generalization20k-20261126"
export PYTHONPATH="$repo/runs/memharvest_v33_collection_v2_20261124/source:$repo/harvest_agent/v33:$repo/cache/memharvest_v33/simulation/mujoco_orchard:$repo/cache/memharvest_v33/simulation/venv/lib/python3.12/site-packages"
export MUJOCO_GL=egl MUJOCO_EGL_DEVICE_ID="${2:-5}" OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
export NO_PROXY=127.0.0.1,localhost no_proxy=127.0.0.1,localhost
exec python3 -P "$scope/source/generalize.py" run --out "$scope/dynamic" --worker "${1:-0}" --workers 2
