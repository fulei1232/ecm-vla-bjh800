"""Build 0mm retention plan, 54-trial multi-seed OOD plan, 72-trial full plan, and exact NN distance audit."""
from copy import deepcopy
import json
from pathlib import Path
import numpy as np

REPO = Path('/media/fulei/fuleivla/ecm_vla')
COLL = REPO / 'runs/memharvest_v33_collection_v2_20261124'
DAGGER = REPO / 'runs/memharvest_v33_dagger_r1_1000_20261126'
BASE = REPO / 'runs/memharvest_v33_harness_recovery_20261126'
PLANS = BASE / 'plans'
PLANS.mkdir(parents=True, exist_ok=True)


def main():
    ood18 = json.loads((REPO / 'runs/memharvest_v33_dagger_ft20k_20261126/interim-6000-20261126/plan.json').read_text())
    scenes = {s['id']: s for s in json.loads((COLL / 'scenes.json').read_text())['scenes']}

    # 1. Exact train-to-test 3D Euclidean nearest-neighbor distance audit (R1-M3 / R2-M2)
    dagger_recs = json.loads((DAGGER / 'prepared/validated.json').read_text())['records']
    d_centers = []
    for rec in dagger_recs:
        meta = json.loads((DAGGER / 'episodes' / rec['episode'] / 'accepted.json').read_text())
        d_centers.append(meta['center_m'])
    d_centers = np.asarray(d_centers, dtype=np.float64)

    s_centers = np.asarray([
        slot['center_m'] for sc in scenes.values() for slot in sc['slots'] if slot.get('present')
    ], dtype=np.float64)
    all_train = np.concatenate([s_centers, d_centers], axis=0)

    dist_audit = {}
    for shift in (50, 100):
        subset = [c for c in ood18 if c['shift_mm'] == shift]
        pts = np.asarray([c['center_m'] for c in subset], dtype=np.float64)
        nn_d = np.linalg.norm(pts[:, None, :] - d_centers[None, :, :], axis=-1).min(axis=1) * 1000.0
        nn_all = np.linalg.norm(pts[:, None, :] - all_train[None, :, :], axis=-1).min(axis=1) * 1000.0
        dist_audit[f'{shift}mm'] = dict(
            n=len(subset),
            nn_to_dagger_D_mm=dict(
                min=round(float(nn_d.min()), 2),
                q25=round(float(np.percentile(nn_d, 25)), 2),
                median=round(float(np.median(nn_d)), 2),
                q75=round(float(np.percentile(nn_d, 75)), 2),
                max=round(float(nn_d.max()), 2),
            ),
            nn_to_all_train_mm=dict(
                min=round(float(nn_all.min()), 2),
                q25=round(float(np.percentile(nn_all, 25)), 2),
                median=round(float(np.median(nn_all)), 2),
                q75=round(float(np.percentile(nn_all, 75)), 2),
                max=round(float(nn_all.max()), 2),
            ),
        )
    (PLANS / 'train_test_distance_audit.json').write_text(json.dumps(dist_audit, indent=2) + '\n')

    # 2. Build 0mm retention plan (exact same 9 targets as OOD18, at nominal center_m)
    gen27_path = REPO / 'runs/memharvest_v33_pi05_20261124/generalization20k-20261126/plan.json'
    gen27 = {c['id']: c for c in json.loads(gen27_path.read_text())} if gen27_path.is_file() else {}
    plan_0mm = []
    seen_targets = set()
    for c in ood18:
        key = (c['scene'], c['target'])
        if key in seen_targets:
            continue
        seen_targets.add(key)
        slot = next(s for s in scenes[c['scene']]['slots'] if s['id'] == c['target'])
        cid = f"{c['target']}-000mm"
        row = deepcopy(c)
        row['id'] = cid
        row['shift_mm'] = 0
        row['center_m'] = list(slot['center_m'])
        row['delta_m'] = [0.0, 0.0, 0.0]
        row['nearest_training_mm'] = 0.0
        if cid in gen27 and 'seed' in gen27[cid]:
            row['seed'] = gen27[cid]['seed']
        plan_0mm.append(row)
    (PLANS / 'plan_0mm_9.json').write_text(json.dumps(plan_0mm, ensure_ascii=False, indent=2) + '\n')

    # 3. Build 54-trial multi-seed OOD plan (18 OOD cases x 3 seeds: +0, +1000, +2000)
    plan_54 = []
    for rep, offset in enumerate((0, 1000, 2000)):
        for c in ood18:
            row = deepcopy(c)
            row['base_id'] = c['id']
            row['replicate'] = rep
            row['id'] = c['id'] if rep == 0 else f"{c['id']}-s{rep}"
            row['seed'] = int(c['seed']) + offset
            plan_54.append(row)
    (PLANS / 'plan_ood_54.json').write_text(json.dumps(plan_54, ensure_ascii=False, indent=2) + '\n')

    # 4. Build 72-trial full plan (9 x 2 seeds 0mm = 18 + 54 OOD = 72)
    plan_72 = []
    for rep, offset in enumerate((0, 1000)):
        for c in plan_0mm:
            row = deepcopy(c)
            row['base_id'] = c['id']
            row['replicate'] = rep
            row['id'] = c['id'] if rep == 0 else f"{c['id']}-s{rep}"
            row['seed'] = int(c['seed']) + offset
            plan_72.append(row)
    plan_72.extend(plan_54)
    (PLANS / 'plan_full_72.json').write_text(json.dumps(plan_72, ensure_ascii=False, indent=2) + '\n')

    print('=== TRAIN-TEST DISTANCE AUDIT ===')
    print(json.dumps(dist_audit, indent=2))
    print(f'Created plan_0mm_9 ({len(plan_0mm)}), plan_ood_54 ({len(plan_54)}), plan_full_72 ({len(plan_72)})')


if __name__ == '__main__':
    main()
