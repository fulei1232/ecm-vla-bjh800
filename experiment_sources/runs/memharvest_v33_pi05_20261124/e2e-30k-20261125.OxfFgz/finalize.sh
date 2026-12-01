#!/usr/bin/env bash
set -euo pipefail
o=$1
r=/media/fulei/fuleivla/ecm_vla
p=$(cat "$o/run.pid")
until test -s "$o/exit-code"; do
  kill -0 "$p" 2>/dev/null || exit 4
  sleep 5
done
test "$(cat "$o/exit-code")" = 0
test -s "$o/group-a/showcase_summary.json"
test -s "$o/group-b/showcase_summary.json"
env PYTHONDONTWRITEBYTECODE=1 PYTHONPATH="$r/harvest_agent/v33" python3 "$o/score_30k_cases.py" \
   --out "$o" --scenes "$r/runs/memharvest_v33_collection_v2_20261124/scenes.json" \
   --reference /tmp/memharvest_v33_closedloop_bjl20/showcase_v2_10
python3 - "$o" <<'PY'
from pathlib import Path
import json, sys
o=Path(sys.argv[1])
caps={p.stem:p for p in o.glob('group-*/ep*.mp4')}
record=json.loads((o/'audit.json').read_text())
assert len(caps)==len(record['current'])==14
assert all(p in caps and caps[p].stat().st_size>1024 for p in (c['slug'] for c in record['current']))
(o/'concat-order.txt').write_text(''.join(f"file '{caps[row['slug']]}'\n" for row in record['current']))
PY
ffmpeg -n -v error -f concat -safe 0 -i "$o/concat-order.txt" -c copy -movflags +faststart "$o/30k-full-chain-14-episodes.mp4"
ffprobe -v error -show_entries format=duration,size -of json "$o/30k-full-chain-14-episodes.mp4" > "$o/video-info.json"
