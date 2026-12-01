"""Publish only accepted expert continuations alongside the original S/R data."""
from collections import Counter
import hashlib
import json
from pathlib import Path
import numpy as np

REPO = Path('/media/fulei/fuleivla/ecm_vla')
ROOT = REPO / 'runs/memharvest_v33_dagger_ft20k_20261126'
FORMAL = REPO / 'runs/memharvest_v33_pi05_20261124'
DAGGER = REPO / 'runs/memharvest_v33_dagger_r1_1000_20261126'


def main():
    formal = json.loads((FORMAL / 'prepared/validated.json').read_text())
    dagger = json.loads((DAGGER / 'prepared/validated.json').read_text())
    audit = json.loads((DAGGER / 'motion-audit.json').read_text())
    assert (DAGGER / 'status').read_text().strip() == dagger['status'] == 'COMPLETED'
    assert audit['episodes'] == 1000 and audit['passed']
    assert formal['episodes'] == {'S': 3000, 'R': 450} and dagger['episodes'] == {'S': 1000, 'R': 0}
    prepared = ROOT / 'prepared'
    prepared.mkdir(parents=True, exist_ok=True)
    records = []
    centers = []
    superseded_surplus_tags = []
    for source, manifest, supplemental in [(FORMAL, formal, False), (DAGGER, dagger, True)]:
        for item in manifest['records']:
            record = dict(item, sampling_group='D' if supplemental else item['kind'])
            episode = record['episode']
            if supplemental:
                dest = source / 'episodes' / episode
                meta = json.loads((dest / 'accepted.json').read_text())
                assert meta['expert_labels_only'] and meta['handoff_state_exact'] and meta['success']
                assert not any((dest / name).exists() for name in ('rejected.json', 'quarantined.json'))
                surplus = dest / 'surplus.json'
                if surplus.exists():
                    # A later accepted retry supersedes an earlier quota-only rejection.
                    previous = json.loads(surplus.read_text())
                    assert surplus.stat().st_mtime_ns < (dest / 'accepted.json').stat().st_mtime_ns
                    assert previous['success'] and all(previous[k] == meta[k] for k in ('id', 'target', 'center_m', 'scene'))
                    superseded_surplus_tags.append(episode)
                centers.append(meta['center_m'])
            for extension in ('rgb.npy', 'motion.npy'):
                path = source / 'prepared' / f'{episode}.{extension}'
                assert path.exists()
                array = np.load(path, mmap_mode='r', allow_pickle=False)
                expected = (record['frames'], 2, 256, 256, 3) if extension == 'rgb.npy' else (record['frames'], 2, 8)
                assert array.shape == expected
                assert array.dtype == (np.uint8 if extension == 'rgb.npy' else np.float32)
                if extension == 'motion.npy':
                    assert np.isfinite(array).all()
                if supplemental:
                    assert path.resolve() == (dest / f'expert.{extension}').resolve()
                link = prepared / f'{episode}.{extension}'
                if not link.exists():
                    link.symlink_to(path)
                assert link.resolve() == path.resolve()
            records.append(record)
    assert len(records) == len({r['episode'] for r in records}) == 4450
    assert Counter(r['sampling_group'] for r in records) == {'D': 1000, 'S': 3000, 'R': 450}
    plan = FORMAL / 'harness-generalization-20261126/plan.json'
    heldout = np.array([r['center_m'] for r in json.loads(plan.read_text())])
    distance = np.linalg.norm(np.array(centers)[:, None] - heldout[None], axis=-1).min()
    assert distance >= .020
    payload = dict(status='COMPLETED', episodes={'S': 4000, 'R': 450},
                   sampling_groups={'D': 1000, 'S': 3000, 'R': 450}, records=records,
                   frames_by_group={g: sum(r['frames'] for r in records if r['sampling_group'] == g) for g in ('D', 'S', 'R')},
                   source_manifest_sha256={str(s / 'prepared/validated.json'): hashlib.sha256((s / 'prepared/validated.json').read_bytes()).hexdigest() for s in (FORMAL, DAGGER)},
                   heldout_plan_sha256=hashlib.sha256(plan.read_bytes()).hexdigest(),
                   superseded_surplus_tags=superseded_surplus_tags,
                   heldout_min_distance_mm=float(distance * 1000))
    temp = prepared / 'validated.pending'
    temp.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + '\n')
    temp.replace(prepared / 'validated.json')
    print(json.dumps({k: v for k, v in payload.items() if k != 'records'}))


if __name__ == '__main__':
    main()
