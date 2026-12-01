#!/usr/bin/env bash
set -euo pipefail
repo=/media/fulei/fuleivla/ecm_vla
app="$repo/harvest_agent/v33/interactive"
runtime="$repo/cache/memharvest_v33/simulation"
d="$repo/runs/memharvest_v33_interactive"
export PYTHONPATH="$repo/runs/memharvest_v33_collection_v2_20261124/source:$repo/harvest_agent/v33:$runtime/mujoco_orchard:$runtime/venv/lib/python3.12/site-packages"
export CUDA_VISIBLE_DEVICES=7 MUJOCO_GL=egl MUJOCO_EGL_DEVICE_ID=7 OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 TOKENIZERS_PARALLELISM=false PYTHONDONTWRITEBYTECODE=1 HF_HUB_OFFLINE=1 VLLM_CACHE_ROOT="$repo/cache/memharvest_v33/vllm-cache"
mkdir -p "$d"
if [ -f /opt/memharvest-tailscale/tailscale-start.py ]; then
  python3 /opt/memharvest-tailscale/tailscale-start.py || echo 'Tailscale startup failed; check its log.' >&2
fi
if [ -f "$d/lan-server.pid" ] && kill -0 "$(cat "$d/lan-server.pid")" 2>/dev/null; then
  echo 'Interactive server already running'
  exit 1
fi
nohup setsid python3 -u "$app/server.py" --repo "$repo" --host 10.108.2.94 --port 23860 > "$d/lan-server.log" 2>&1 </dev/null &
echo $! > "$d/lan-server.pid"
