#!/usr/bin/env bash
set -euo pipefail

repo=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../.." && pwd)
cache="$repo/cache/memharvest_v33"
runtime=${1:-"$cache/simulation"}
archive=${MEMHARVEST_ORCHARD_ZIP:-/media/fulei/mujoco_orchard_RM75.zip}
wheelhouse="$cache/mujoco-wheels"

mkdir -p -- "$runtime"
if [[ ! -f "$runtime/mujoco_orchard/scene.xml" ]]; then
    staging=$(mktemp -d "$runtime/.orchard.XXXXXX")
    python3 -m zipfile -e "$archive" "$staging"
    mv -T -- "$staging/mujoco_orchard" "$runtime/mujoco_orchard"
    rmdir -- "$staging"
fi
if [[ ! -x "$runtime/venv/bin/python" ]]; then
    uv venv --python /usr/bin/python3 "$runtime/venv"
fi
if ! "$runtime/venv/bin/python" -c 'import mujoco; assert mujoco.__version__ == "3.12.0"' 2>/dev/null; then
    UV_CACHE_DIR="$runtime/uv-cache" uv pip install --offline --no-index --find-links "$wheelhouse" \
        --python "$runtime/venv/bin/python" -r "$runtime/mujoco_orchard/requirements.txt"
fi
printf '%s\n' "$runtime"
