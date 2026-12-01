"""Screen jittered fruit positions against the orchard's hard collision geometry."""

import argparse
import json
from collections import Counter
from pathlib import Path

import mujoco as mj
import numpy as np

from layout_candidates import sample_positions
from orchard import install_eg2, resize_fruit
from scan import REST, add_basket


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--orchard', type=Path, required=True)
    parser.add_argument('--eg2', type=Path, required=True)
    parser.add_argument('--layouts', type=Path, required=True)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--jitter-mm', type=float)
    parser.add_argument('--reject-overlap', action='store_true')
    args = parser.parse_args()
    cfg = json.loads(args.layouts.read_text())
    names = [fruit['id'] for fruit in json.loads((args.orchard / 'tree_manifest.json').read_text())['apples']]
    spec = mj.MjSpec.from_file(str(args.orchard / 'scene.xml'))
    install_eg2(spec, args.eg2)
    add_basket(spec)
    resize_fruit(spec, names, max(cfg['diameter_mm']))
    model = spec.compile()
    data = mj.MjData(model)
    arm = [model.joint(f'joint_{i}').qposadr.item() for i in range(1, 8)]
    jaws = [model.joint(f'jaw_{side}').qposadr.item() for side in ('left', 'right')]
    fruit_ids = {n: model.geom(f'{n}_contact').id for n in names}
    all_fruit = set(fruit_ids.values())
    leaves = {i for i in range(model.ngeom) if model.geom(i).name.startswith('Leaf_')}
    prepared = []
    for layout in cfg['layouts']:
        slots = layout['slots']
        names_here = [s['id'] for s in slots]
        qidx = np.array([model.joint(n + '_free').qposadr.item() for n in names_here])[:, None] + np.arange(3)
        prepared.append((qidx, [s['nominal_center_m'] for s in slots], {fruit_ids[n] for n in names_here}))

    rng = np.random.default_rng(5200100)
    contacts = Counter()
    failed = rejected = 0
    max_overlap = 0.0
    jitter_m = cfg['jitter_cap_m'] if args.jitter_mm is None else args.jitter_mm / 1000

    def find_overlaps(idx, positions, active):
        nonlocal max_overlap
        mj.mj_resetData(model, data)
        data.qpos[arm] = REST
        data.qpos[jaws] = 0.04
        data.qpos[idx] = positions
        mj.mj_kinematics(model, data)
        mj.mj_comPos(model, data)
        mj.mj_collision(model, data)
        colliding = False
        inactive = all_fruit - active
        for contact in data.contact[:data.ncon]:
            first, second = map(int, contact.geom)
            pair = {first, second}
            if contact.dist >= -0.0005 or not (pair & active) or pair & (inactive | leaves):
                continue
            g1, g2 = model.geom(first).name, model.geom(second).name
            contacts[' / '.join(sorted([g1, g2]))] += 1
            max_overlap = max(max_overlap, -contact.dist)
            colliding = True
        return colliding

    for i in range(1000):
        idx, centers, active = prepared[i % len(prepared)]
        for _ in range(32 if args.reject_overlap else 1):
            if not find_overlaps(idx, sample_positions(centers, jitter_m, rng), active):
                break
            rejected += int(args.reject_overlap)
        else:
            failed += 1

    report = dict(samples=1000, hard_overlap_scenes=failed, hard_overlap_threshold_m=0.0005,
                  rejected_candidates=rejected, maximum_candidate_overlap_m=float(max_overlap),
                  candidate_contact_pairs=contacts.most_common(), jitter_m=jitter_m,
                  scope='Kinematic check at rest of active fruit versus hard geometry, no weld stepping')
    with args.out.open('x') as output:
        json.dump(report, output, indent=2)
    print(json.dumps(report), flush=True)


if __name__ == '__main__':
    main()
