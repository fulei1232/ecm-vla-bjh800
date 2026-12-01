"""Classical Observable-Only RGB-D 3D-Anchor + IK Baseline with Outdoor Depth-Noise Stress Sweep (0 / 15 / 25 mm).

Zero simulator ground truth is used for localization, IK planning, placement, or Harness verification.
`ex.judge_truth()` is strictly post-settlement referee-only.
"""
import argparse
from copy import deepcopy
import json
from pathlib import Path
from time import perf_counter
import sys

import mujoco as mj
import numpy as np

REPO = Path('/media/fulei/fuleivla/ecm_vla')
COLL = REPO / 'runs/memharvest_v33_collection_v2_20261124'
BASE = REPO / 'runs/memharvest_v33_harness_recovery_20261126'
for p in reversed((
    BASE / 'source-v3',
    BASE / 'source-v3/runtime',
    COLL / 'source',
    REPO / 'harvest_agent/v33',
    REPO / 'cache/memharvest_v33/simulation/mujoco_orchard',
    REPO / 'cache/memharvest_v33/simulation/venv/lib/python3.12/site-packages',
    REPO / 'runs/memharvest_v33_dagger_r1_1000_20261126/source',
)):
    sys.path.insert(0, str(p))

from generalize import setting_for
from vla_executor import VlaOrchardExecutor
from gripper_geometry import contact_readings
from online_perception import OnlinePerceptor, Sam3Client
from pi05_policy import OPEN_M
from collection_pilot import EG2Search
from scan import BASKET, REST
import demo


def build_basket_descent(model, data, perceived_radius: float):
    """Observable-only kinematic descent from REST to static basket drop zone (no fruit GT)."""
    floor = model.geom('basket_floor')
    floor_top = float(data.geom_xpos[floor.id, 2] + floor.size[2])
    site = model.site('TCP').id
    mj.mj_forward(model, data)
    start_tcp = data.site_xpos[site].copy()
    start_rot = data.site_xmat[site].reshape(3, 3).copy()
    goal_tcp = np.array([BASKET[0], BASKET[1], floor_top + perceived_radius + 0.055], dtype=float)
    search = EG2Search(model)
    mj.mj_copyData(search.d, model, data)
    path = [REST.copy()]
    for alpha in np.linspace(0.2, 1.0, 5):
        pos = start_tcp * (1.0 - alpha) + goal_tcp * alpha
        q = search.ik(pos, start_rot, path[-1], maxiter=60)
        if q is None:
            return None
        path.append(q)
    return np.asarray(path)


def run_one_case(case, scenes, frozen, perceptor, noise_mm: float):
    started = perf_counter()
    setting = setting_for(case, scenes)
    target = case['target']
    ref = case['reference_dynamic_id']
    rng = np.random.default_rng(int(case['seed']) + round(noise_mm * 100))

    with VlaOrchardExecutor(REPO, COLL, setting, None, perceptor=perceptor,
                            seed=case['seed'], gripper_design='cradle') as ex:
        ex.initial_observation()
        anchors = dict(ex._perceived_anchors)
        if ref not in anchors:
            return dict(
                id=case['id'], shift_mm=case['shift_mm'], noise_mm=noise_mm,
                initial_target_matched=False, ik_solved=False,
                strict_success=False, target_detached=False, target_in_basket=False,
                wrong_pick=False, collateral_detachment=False,
                standalone_reported_success=False, harness_reported_success=False,
                standalone_fsr=False, harness_fsr=False,
                peak_pad_force_n=0.0, approach_nontarget_contacts=0,
                sim_s=round(float(ex.data.time), 2), elapsed_s=round(perf_counter() - started, 2),
                reason='initial_target_missing',
            )
        perceived_center = np.array(anchors[ref][0], dtype=float)
        perceived_radius = float(anchors[ref][1])
        true_err_mm = float(1000.0 * np.linalg.norm(perceived_center - np.array(case['center_m'])))
        initial_matched = true_err_mm <= 45.0
        if noise_mm > 0.0:
            # Realistic outdoor stereo/ToF 3D anchor noise (isotropic Gaussian sigma = noise_mm).
            perceived_center = perceived_center + rng.normal(0.0, noise_mm / 1000.0, size=3)

        item = deepcopy(frozen['item_paths'][target])
        forward = np.array(item['forward'], dtype=float)
        rotation = np.array(item['rotation'], dtype=float)
        search = EG2Search(ex.model)
        mj.mj_copyData(search.d, ex.model, ex.data)

        path = []
        ik_ok = True
        for distance, seed_q in zip((.105, .075, .045, .020, 0.0), item['q_approach_rad']):
            q = search.ik(perceived_center - (distance + .010) * forward, rotation, np.array(seed_q), maxiter=80)
            if q is None:
                ik_ok = False
                break
            path.append(q)

        peak_force = 0.0
        nontarget_contacts = 0
        _, basket_base, _ = contact_readings(ex.model, ex.data, mj)
        completed_motion = False
        hold_observed = False
        basket_load_gain = 0.0
        step_counter = 0

        if ik_ok:
            item.update(position_m=perceived_center.tolist(), q_approach_rad=np.array(path))
            trial = demo.Pick(ex.model, ex.data, item, interaction=ex.interaction)
            trial.close = max(.010, perceived_radius - .011)
            it, d = ex.interaction, ex.data
            target_idx = it.targets.index(target)

            def check_telemetry(in_approach=False):
                nonlocal peak_force, nontarget_contacts, hold_observed, basket_load_gain, step_counter
                step_counter += 1
                if step_counter % 10 != 0:
                    return
                pf, bl, _ = contact_readings(ex.model, d, mj)
                peak_force = max(peak_force, float(max(pf)))
                if min(pf) >= 0.25:
                    hold_observed = True
                basket_load_gain = max(basket_load_gain, float(bl - basket_base))
                if in_approach:
                    for a, b in it.contacts:
                        idx_a = it.apple_geom.get(a)
                        idx_b = it.apple_geom.get(b)
                        for idx in (idx_a, idx_b):
                            if idx is not None and idx != target_idx:
                                nontarget_contacts += 1
                                return

            def advance(q, opening, in_approach=False):
                d.ctrl[ex.act_arm] = q
                d.ctrl[ex.act_jaws] = opening
                it.step()
                check_telemetry(in_approach=in_approach)

            def move(qa, qb, opening, seconds, in_approach=False):
                steps = max(1, round(seconds / ex.dt))
                for k in range(1, steps + 1):
                    u = k / steps
                    advance(qa + (qb - qa) * (u * u * (3 - 2 * u)), opening, in_approach=in_approach)

            try:
                move(d.qpos[ex.arm].copy(), path[0], OPEN_M, max(.85, float(np.max(np.abs(path[0] - d.qpos[ex.arm]))) / .65), in_approach=True)
                trial.attach_run(it)
                for _ in range(round(5.18 / ex.dt)):
                    trial.step()
                    check_telemetry(in_approach=(trial.k * ex.dt < 2.12))
                move(d.qpos[ex.arm].copy(), path[0], trial.close, 0.85)
                move(path[0], REST, trial.close, max(.85, float(np.max(np.abs(REST - path[0]))) / .65))
                # Observable-only basket descent (no fruit GT)
                bpath = build_basket_descent(ex.model, d, perceived_radius)
                if bpath is not None:
                    for a_q, b_q in zip(bpath[:-1], bpath[1:]):
                        move(a_q, b_q, trial.close, 0.35)
                    move(bpath[-1], bpath[-1], OPEN_M, 0.45)
                    for a_q, b_q in zip(bpath[::-1][:-1], bpath[::-1][1:]):
                        move(a_q, b_q, OPEN_M, 0.30)
                else:
                    move(REST, REST, OPEN_M, 0.50)
                # Settle briefly at REST
                move(REST, REST, OPEN_M, 0.40)
                # Final basket load check
                _, bl_final, _ = contact_readings(ex.model, d, mj)
                basket_load_gain = max(basket_load_gain, float(bl_final - basket_base))
                completed_motion = True
            except Exception:
                completed_motion = False

        # Observable post-scan using SAM3 RGB-D (zero simulator ground truth)
        post_origin_vacant = False
        post_nontarget_missing = False
        if ik_ok and completed_motion:
            try:
                ex.scan()
                post_anchors = dict(ex._perceived_anchors)
                post_centers = [np.array(v[0], dtype=float) for v in post_anchors.values()]
                orig_target_center = np.array(anchors[ref][0], dtype=float)
                post_origin_vacant = all(np.linalg.norm(c - orig_target_center) > 0.045 for c in post_centers)
                for k, v in anchors.items():
                    if k == ref:
                        continue
                    nt_c = np.array(v[0], dtype=float)
                    if all(np.linalg.norm(c - nt_c) > 0.045 for c in post_centers):
                        post_nontarget_missing = True
                        break
            except Exception:
                post_origin_vacant = False

        # Post-settlement referee-only simulator truth
        truth = ex.judge_truth()
        tid = ex.interaction.targets.index(target)
        still_held = bool(max(ex.interaction.normals[tid]) >= 0.25)
        wrong_pick = bool(set(truth['basket']) - {target})
        collateral = bool(set(truth['detached']) - {target})
        phys_ok = bool(target in truth['basket'] and ex._at_rest() and not still_held and set(truth['detached']) == {target})

        standalone_reported = bool(ik_ok and completed_motion)
        harness_reported = bool(
            standalone_reported and hold_observed and basket_load_gain >= 0.30
            and post_origin_vacant and not post_nontarget_missing
        )
        row = dict(
            id=case['id'], shift_mm=case['shift_mm'], noise_mm=noise_mm,
            initial_target_matched=initial_matched, ik_solved=ik_ok,
            strict_success=bool(phys_ok and initial_matched),
            target_detached=target in truth['detached'],
            target_in_basket=target in truth['basket'],
            wrong_pick=wrong_pick, collateral_detachment=collateral,
            standalone_reported_success=standalone_reported,
            harness_reported_success=harness_reported,
            standalone_fsr=bool(standalone_reported and not phys_ok),
            harness_fsr=bool(harness_reported and not phys_ok),
            peak_pad_force_n=round(peak_force, 3),
            approach_nontarget_contacts=int(nontarget_contacts),
            sim_s=round(float(ex.data.time), 2),
            elapsed_s=round(perf_counter() - started, 2),
        )
        print(f"  [{int(noise_mm)}mm] {case['id']}: ok={row['strict_success']} det={row['target_detached']} col={collateral} s_fsr={row['standalone_fsr']} h_fsr={row['harness_fsr']} Fmax={row['peak_pad_force_n']}N ({row['elapsed_s']}s)", flush=True)
        return row


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--plan', type=Path, default=REPO / 'runs/memharvest_v33_dagger_ft20k_20261126/interim-6000-20261126/plan.json')
    p.add_argument('--noise-levels', type=float, nargs='+', default=[0.0, 15.0, 25.0])
    p.add_argument('--out', type=Path, default=BASE / 'ik-baseline-stress.json')
    args = p.parse_args()

    cases = json.loads(args.plan.read_text())
    scenes = {s['id']: s for s in json.loads((COLL / 'scenes.json').read_text())['scenes']}
    frozen = json.loads((COLL / 'fixed-trajectories.json').read_text())
    perceptor = OnlinePerceptor(Sam3Client('http://127.0.0.1:23851'), use_dynamic_ids=True)

    summary = {}
    all_rows = {}
    for noise_mm in args.noise_levels:
        rows = [run_one_case(c, scenes, frozen, perceptor, noise_mm) for c in cases]
        n = len(rows)
        sr = sum(r['strict_success'] for r in rows)
        det = sum(r['target_detached'] for r in rows)
        wp = sum(r['wrong_pick'] for r in rows)
        col = sum(r['collateral_detachment'] for r in rows)
        s_fsr = sum(r['standalone_fsr'] for r in rows)
        h_fsr = sum(r['harness_fsr'] for r in rows)
        pf_max = max(r['peak_pad_force_n'] for r in rows)
        pf_med = float(np.median([r['peak_pad_force_n'] for r in rows]))
        nt_c = sum(r['approach_nontarget_contacts'] > 0 for r in rows)
        summary[f'noise_{int(noise_mm)}mm'] = dict(
            n=n, strict_success=sr, success_rate=round(sr / n, 4),
            target_detached=det, wrong_pick=wp, collateral_detachment=col,
            standalone_fsr=s_fsr, harness_fsr=h_fsr,
            max_peak_pad_force_n=round(pf_max, 2),
            median_peak_pad_force_n=round(pf_med, 2),
            cases_with_approach_nontarget_contact=nt_c,
            mean_sim_s=round(float(np.mean([r['sim_s'] for r in rows])), 2),
        )
        all_rows[f'noise_{int(noise_mm)}mm'] = rows
        print(f'SUMMARY noise={int(noise_mm)}mm ->', json.dumps(summary[f'noise_{int(noise_mm)}mm']), flush=True)

    args.out.write_text(json.dumps(dict(summary=summary, details=all_rows), indent=2) + '\n')


if __name__ == '__main__':
    main()
