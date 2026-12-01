"""Extract exact 3D target anchors (center_m, radius_m) for all 4,450 validated episodes."""
import json
from pathlib import Path
import numpy as np

REPO = Path('/media/fulei/fuleivla/ecm_vla')
PREPARED = REPO / 'runs/memharvest_v33_dagger_ft20k_20261126/prepared'
COLL = REPO / 'runs/memharvest_v33_collection_v2_20261124'
DAGGER = REPO / 'runs/memharvest_v33_dagger_r1_1000_20261126'
OUT = REPO / 'runs/memharvest_v33_geo_ph_pi05_20261127/train/assets'
OUT.mkdir(parents=True, exist_ok=True)


def main():
    scenes_data = json.loads((COLL / 'scenes.json').read_text())
    slot_lookup = {}
    for sc in scenes_data['scenes']:
        for slot in sc['slots']:
            if not slot.get('present', True):
                continue
            diam = float(slot.get('diameter_mm') or 60.0)
            slot_lookup[(sc['id'], slot['id'])] = (
                [float(v) for v in slot['center_m']],
                diam / 2000.0,
            )

    records = json.loads((PREPARED / 'validated.json').read_text())['records']
    anchors = {}
    pick_centers = []
    pick_radii = []
    for rec in records:
        ep = rec['episode']
        scene = rec['scene']
        target = rec['target']
        grp = rec['sampling_group']
        nom_center, radius = slot_lookup[(scene, target)]
        if grp == 'D':
            meta = json.loads((DAGGER / 'episodes' / ep / 'accepted.json').read_text())
            assert meta['scene'] == scene and meta['target'] == target, (ep, meta)
            center = [float(v) for v in meta['center_m']]
        else:
            center = nom_center
        assert len(center) == 3 and np.isfinite(center).all() and 0.015 <= radius <= 0.060
        anchors[ep] = dict(center_m=center, radius_m=radius, kind=rec['kind'], sampling_group=grp)
        if rec['kind'] == 'S':
            pick_centers.append(center)
            pick_radii.append(radius)

    assert len(anchors) == 4450
    c_arr = np.asarray(pick_centers, dtype=np.float32)
    r_arr = np.asarray(pick_radii, dtype=np.float32)
    stats = dict(
        center_mean=c_arr.mean(axis=0).tolist(),
        center_std=np.maximum(c_arr.std(axis=0), 0.05).tolist(),
        center_min=c_arr.min(axis=0).tolist(),
        center_max=c_arr.max(axis=0).tolist(),
        radius_mean=float(r_arr.mean()),
        radius_std=float(max(r_arr.std(), 0.005)),
        episodes=len(anchors),
        pick_episodes=len(pick_centers),
    )
    (OUT / 'geo_stats.json').write_text(json.dumps(stats, indent=2) + '\n')
    (OUT.parent.parent / 'geo_anchors.json').write_text(json.dumps(anchors) + '\n')
    print(json.dumps(stats, indent=2))


if __name__ == '__main__':
    main()
