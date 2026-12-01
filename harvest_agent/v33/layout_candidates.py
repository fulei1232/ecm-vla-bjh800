"""Propose five fixed layouts from the slots that passed each pilot diameter."""

import argparse
import json
from collections import Counter
from itertools import combinations
from math import dist
from pathlib import Path

import numpy as np


def sample_positions(centers, jitter_m, rng):
    directions = rng.normal(size=(len(centers), 3))
    directions /= np.linalg.norm(directions, axis=1, keepdims=True)
    return np.asarray(centers) + directions * jitter_m * rng.random((len(centers), 1))**(1 / 3)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--orchard', type=Path, required=True)
    parser.add_argument('--scan', type=Path, action='append', required=True)
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    paths = json.loads((args.orchard / 'placement.json').read_text())['paths']
    scans = [json.loads(path.read_text()) for path in args.scan]
    if not all(scan['gripper'] == 'EG2' for scan in scans):
        parser.error('Each reachability report must use EG2')
    diameters = sorted(scan['diameter_mm'] for scan in scans)
    common = set.intersection(*(set(scan['usable']) for scan in scans))
    points = {name: paths[name]['position_m'] for name in sorted(common)}
    jitter_m = 0.025
    nominal_min = 0.10 + 2 * jitter_m
    used = Counter()
    sets = []
    for count in (6, 5, 5, 5, 4):
        candidates = [slots for slots in combinations(points, count) if slots not in sets
                      and all(dist(points[a], points[b]) >= nominal_min for a, b in combinations(slots, 2))]
        if not candidates:
            raise RuntimeError(f'Cannot build a distinct {count}-slot layout from {len(points)} common slots')
        chosen = min(candidates, key=lambda names: (sum(used[n] for n in names), tuple(used[n] for n in names), names))
        used.update(chosen)
        sets.append(chosen)

    rng = np.random.default_rng(5200100)
    observed_min = float('inf')
    for i in range(1000):
        slots = sets[i % len(sets)]
        realized = sample_positions([points[n] for n in slots], jitter_m, rng)
        observed_min = min(observed_min, min(dist(a, b) for a, b in combinations(realized, 2)))
    assert observed_min >= 0.10
    report = dict(pilot=True, diameter_mm=diameters, jitter_cap_m=jitter_m, allowed_min_spacing_m=0.10,
                  nominal_min_spacing_m=nominal_min, sampled_position_sets=1000,
                  sampled_min_spacing_m=observed_min, simulator_reset_checks=0,
                  layouts=[{'id': i + 1, 'slots': [{'id': n, 'nominal_center_m': points[n]} for n in slots]}
                           for i, slots in enumerate(sets)])
    with args.out.open('x') as output:
        json.dump(report, output, indent=2)
    print(f'{len(sets)} layouts, {len(used)} used slots, minimum sampled spacing {observed_min:.3f} m')


if __name__ == '__main__':
    main()
