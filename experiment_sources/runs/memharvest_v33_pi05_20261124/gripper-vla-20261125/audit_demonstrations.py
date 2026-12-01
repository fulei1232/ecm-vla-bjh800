"""Audit all pick metadata and raw/prepared motion for every scene-target pair."""

from collections import Counter
import json
from pathlib import Path
import numpy as np


repo = Path('/media/fulei/fuleivla/ecm_vla')
raw = repo / 'data/memharvest_v33_collection_v2_20261124'
prepared = repo / 'runs/memharvest_v33_pi05_20261124/prepared'
out = repo / 'runs/memharvest_v33_pi05_20261124/gripper-vla-20261125/demonstration-audit.json'
records = [json.loads(p.read_text()) for p in sorted(raw.glob('S*.json'))]
stats = {'count': len(records), 'booleans': {}, 'statistics': {}, 'motion_checks': []}
for key in ('success', 'controlled_touchdown', 'release_floor_supported', 'held_at_release'):
    stats['booleans'][key] = dict(Counter(str(r.get(key)) for r in records))
for key in ('release_floor_clearance_m', 'post_open_descent_m', 'touchdown_speed_m_s',
            'contact_free_s', 'release_floor_support_n'):
    stats['statistics'][key] = dict(zip(('min', 'p50', 'p95', 'max'),
                                       np.percentile([r[key] for r in records], [0, 50, 95, 100]).tolist()))
seen = set()
for record in records:
    pair = record['scene'], record['target']
    if pair in seen:
        continue
    seen.add(pair)
    with np.load(raw / (record['id'] + '.npz')) as sample:
        times, actions, states = sample['time_s'], sample['action'], sample['state']
    motion = np.load(prepared / (record['id'] + '.motion.npy'), mmap_mode='r')
    equal = bool(np.array_equal(motion[:, 0], states) and np.array_equal(motion[:, 1], actions))
    opening = (actions[:, 7] + 1) * .02
    release = np.searchsorted(times, record['release_time_s'])
    # Smooth opening starts from the preceding holding command.
    rises = np.flatnonzero((np.arange(len(times)) >= release) & (opening > opening[release - 1] + .0002))
    first = int(rises[0]) if len(rises) else None
    delay = float(times[first] - record['release_time_s']) if first is not None else None
    assert equal and delay is not None and 0 <= delay <= .3, record['id']
    stats['motion_checks'].append(dict(episode=record['id'], scene=pair[0], target=pair[1],
                                      raw_prepared_identical=equal, first_open_after_support_s=delay))
out.write_text(json.dumps(stats, ensure_ascii=False, indent=2))
print(json.dumps({k: v for k, v in stats.items() if k != 'motion_checks'}))
print('Raw/prepared motion and support-before-opening verified:', len(seen))
