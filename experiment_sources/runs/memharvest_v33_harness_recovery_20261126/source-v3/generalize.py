"""Position-only paired 20k evaluation. IK/truth are used solely by the referee."""
import argparse
from copy import deepcopy
import fcntl
import hashlib
import json
import os
from pathlib import Path
from time import perf_counter
from types import SimpleNamespace

import numpy as np
from PIL import Image

from vla_executor import VlaOrchardExecutor, build_non_target_slots, camera_from_mujoco
from pi05_policy import Pi05PolicyClient
from online_perception import OnlinePerceptor, Sam3Client, project_sphere
from harness.isolate import isolate
from collection_pilot import EG2Search
import collection_pilot

# Translate the fruit's stem anchor together with its body. Leaving the old anchor
# changes the stem lever arm and gives shifted fruit different passive motion.
_scene_model = collection_pilot.scene_model
def translated_scene_model(args, setting, *args2, edit_spec=None, **kwargs):
    def edit(spec):
        if edit_spec is not None:
            edit_spec(spec)
        for slot in setting['slots']:
            if slot.get('present') and 'nominal_center_m' in slot:
                delta = np.array(slot['center_m']) - np.array(slot['nominal_center_m'])
                spec.equality('stem_' + slot['id']).data[:3] += delta
    return _scene_model(args, setting, *args2, edit_spec=edit, **kwargs)
collection_pilot.scene_model = translated_scene_model

REPO = Path('/media/fulei/fuleivla/ecm_vla')
COLL = REPO / 'runs/memharvest_v33_collection_v2_20261124'


def dump(path, obj):
    path.write_text(json.dumps(obj, ensure_ascii=False, indent=2) + '\n')


def setting_for(case, scenes):
    setting = deepcopy(scenes[case['scene']])
    for slot in setting['slots']:
        if slot['id'] == case['target']:
            slot['nominal_center_m'] = slot['center_m'][:]
            slot['center_m'] = case['center_m'][:]
    return setting


def plan(out):
    scenes = json.loads((COLL / 'scenes.json').read_text())['scenes']
    paths = json.loads((COLL / 'fixed-trajectories.json').read_text())['item_paths']
    centers = np.array([p['position_m'] for p in paths.values()])
    cases = []
    for idx, (target, path) in enumerate(sorted(paths.items())):
        setting = next(s for s in scenes if any(t['id'] == target and t['present'] for t in s['slots']))
        slot = next(t for t in setting['slots'] if t['id'] == target)
        p = np.array(slot['center_m'])
        rng = np.random.default_rng(20261126 + idx)
        directions = rng.normal(size=(160, 3))
        directions /= np.linalg.norm(directions, axis=1)[:, None]
        # Prefer sideways and camera-facing perturbations, without selecting on policy success.
        directions[:, 1] = -abs(directions[:, 1])
        with VlaOrchardExecutor(REPO, COLL, setting, None, gripper_design='cradle') as ex:
            search = EG2Search(ex.model)
            search.pads = set(ex.interaction.pads)
            search.d.qpos[:] = ex.data.qpos
            body_id = ex.model.body(target).id
            adr = ex.model.jnt_qposadr[ex.model.body_jntadr[body_id]]
            cam = camera_from_mujoco(ex.model, ex.data, ex.env_cam_id, 640, 480)
            ignored = set(ex.interaction.leaf_geom)
            target_geom = ex.model.geom(target + '_contact').id
            for shift in (0, 50, 100):
                rejected = {}
                candidates = [np.zeros(3)] if shift == 0 else directions * (shift / 1000)
                chosen = None
                for delta in candidates:
                    qcenter = p + delta
                    if shift and np.min(np.linalg.norm(centers - qcenter, axis=1)) < .030:
                        rejected['near_training_position'] = rejected.get('near_training_position', 0) + 1
                        continue
                    proj = project_sphere(cam, qcenter, slot['diameter_mm'] / 2000)
                    if proj is None or not (30 < proj[0] < 610 and 30 < proj[1] < 450):
                        rejected['camera_bounds'] = rejected.get('camera_bounds', 0) + 1
                        continue
                    if any(np.linalg.norm(qcenter - np.array(t['center_m'])) <
                           (slot['diameter_mm'] + t['diameter_mm']) / 2000 + .012
                           for t in setting['slots'] if t['present'] and t['id'] != target):
                        rejected['fruit_overlap'] = rejected.get('fruit_overlap', 0) + 1
                        continue
                    search.d.qpos[adr:adr + 3] = qcenter
                    q = np.array(path['q_approach_rad'][-1])
                    checks = []
                    for distance in (0, .02, .045, .075, .105):
                        q = search.ik(qcenter - distance * np.array(path['forward']),
                                      np.array(path['rotation']), q, maxiter=100)
                        if q is None:
                            break
                        search.set_pose(q)
                        ex._mj.mj_collision(ex.model, search.d)
                        bad = []
                        for contact in search.d.contact[:search.d.ncon]:
                            a, b = map(int, contact.geom)
                            if contact.dist >= -.0005 or a in ignored or b in ignored:
                                continue
                            # Target/hand contacts belong to the grasp test, including existing
                            # housing contact at the nominal TCP center; do not select on them.
                            if target_geom in (a, b) and (a in search.arm_geom or b in search.arm_geom):
                                continue
                            if a in search.arm_geom or b in search.arm_geom or target_geom in (a, b):
                                bad.append([ex.model.geom(a).name, ex.model.geom(b).name])
                        if bad:
                            break
                        checks.append(q.copy())
                    if len(checks) != 5 and shift != 0:
                        rejected['ik_or_hard_contact'] = rejected.get('ik_or_hard_contact', 0) + 1
                        continue
                    chosen = dict(center_m=qcenter.tolist(), delta_m=delta.tolist(),
                                  nearest_training_mm=float(1000 * np.min(np.linalg.norm(centers-qcenter, axis=1))),
                                  ik_approach_waypoints=len(checks), baseline_contacts=bad if shift == 0 else [],
                                  rejected_candidates=rejected)
                    break
                if chosen is None:
                    raise RuntimeError(f'No geometry-valid position: {target} {shift} {rejected}')
                case = dict(id=f'{target}-{shift:03d}mm', target=target, scene=setting['id'],
                            seed=6200000 + idx, shift_mm=shift, gripper='cradle', **chosen)
                cases.append(case)
                print(case['id'], chosen, flush=True)
    assert len(cases) == 27
    for c in cases:
        assert abs(np.linalg.norm(c['delta_m']) * 1000 - c['shift_mm']) < 1e-6
    dump(out / 'plan.json', cases)


class Observed(VlaOrchardExecutor):
    def __init__(self, *args, **kwargs):
        self.frames = []
        self.states = []
        super().__init__(*args, **kwargs)

    def _step_physics(self, arm_ctrl, jaw_ctrl_m):
        super()._step_physics(arm_ctrl, jaw_ctrl_m)
        fruit = {}
        floor = self.model.geom('basket_floor')
        floor_top = self.data.geom_xpos[floor.id, 2] + floor.size[2]
        for i, name in enumerate(self.interaction.targets):
            g = self.model.geom(name + '_contact')
            rz = np.linalg.norm(self.data.geom_xmat[g.id].reshape(3, 3)[2] * g.size)
            fruit[name] = dict(xyz=self.data.geom_xpos[g.id].tolist(),
                               floor_clearance_mm=float(1000*(self.data.geom_xpos[g.id, 2]-rz-floor_top)),
                               pads=self.interaction.normals[i].tolist(),
                               attached=bool(self.data.eq_active[self.interaction.welds[i]]))
        self.frames.append(dict(t=float(self.data.time), skill=getattr(self.policy, 'last_skill', None),
                                tcp=self.data.site_xpos[self.tcp_site].tolist(), jaw_cmd=float(jaw_ctrl_m),
                                jaw_pos=self.data.qpos[self.jaws].tolist(), fruit=fruit))
        if len(self.frames) % 4 == 0:
            self.states.append((self.data.qpos.copy(), self.data.eq_active.copy(), float(self.data.time)))


def run(out, worker, workers):
    cases = json.loads((out / 'plan.json').read_text())
    scenes = {s['id']: s for s in json.loads((COLL / 'scenes.json').read_text())['scenes']}
    policy = Pi05PolicyClient(os.environ.get('GEN_POLICY_URL', 'http://127.0.0.1:23850'))
    health = policy.health()
    assert health['checkpoint'].endswith('/checkpoints/20000'), health
    dump(out / f'policy-{worker}.json', health)
    original = policy.predict

    def predict(*args, **kwargs):
        policy.last_skill = kwargs.get('skill')
        with (out / os.environ.get('GEN_POLICY_LOCK', 'policy.lock')).open('a') as lock:
            fcntl.flock(lock, fcntl.LOCK_EX)
            return original(*args, **kwargs)
    policy.predict = predict
    perceptor = OnlinePerceptor(Sam3Client('http://127.0.0.1:23851'), use_dynamic_ids=True)
    for index, case in enumerate(cases):
        if index % workers != worker:
            continue
        dest = out / case['id']
        dest.mkdir(exist_ok=True)
        if (dest / 'result.json').exists():
            continue
        start = perf_counter()
        setting = setting_for(case, scenes)
        target = case['target']
        with Observed(REPO, COLL, setting, policy, perceptor=perceptor,
                      seed=case['seed'], gripper_design=case['gripper'],
                      max_pick_steps=600, evidence_dir=dest / 'perception') as ex:
            target_gid = ex.model.geom(target + '_contact').id
            start_pos = ex.data.geom_xpos[target_gid].copy()
            assert np.linalg.norm(start_pos - case['center_m']) < .002, (start_pos, case)
            # Independent data copy verifies the stem constraint retains the moved position.
            check = ex._mj.MjData(ex.model)
            ex._mj.mj_copyData(check, ex.model, ex.data)
            for _ in range(round(.25 / ex.dt)):
                ex._mj.mj_step(ex.model, check)
            stem_drift_mm = float(np.linalg.norm(check.geom_xpos[target_gid] - start_pos)*1000)
            # Existing soft rotational stem constraints allow small passive sway.
            assert stem_drift_mm < 25, (case['id'], stem_drift_mm)
            with (out / 'sam3.lock').open('a') as lock:
                fcntl.flock(lock, fcntl.LOCK_EX)
                ex.initial_observation()
            # This is a known-target control experiment: the referee maps the chosen
            # physical fruit to an actually detected dynamic ID. Only observed anchors
            # enter isolation/receipts; no true coordinates enter the policy/controller.
            distances = {sid: float(np.linalg.norm(np.array(a[0])-start_pos))
                         for sid,a in ex._perceived_anchors.items()}
            dynamic_id = min(distances, key=distances.get) if distances else None
            detected = dynamic_id is not None and distances[dynamic_id] <= .045
            rgb, depth, wrist, cam = ex.render_sensors()
            non_targets = build_non_target_slots(dynamic_id if detected else target, setting['slots'], ex._perceived_anchors,
                                                 radius_padding_m=ex.radius_padding_m,
                                                 stem_extension_m=ex.stem_extension_m)
            isolated, opacity = isolate(rgb, depth, cam, non_targets, depth_kind='z')
            for name, im in [('environment', rgb), ('isolated', isolated), ('wrist', wrist)]:
                Image.fromarray(im).save(dest / f'initial-{name}.png')
            ex.env_renderer.enable_segmentation_rendering()
            seg = ex.env_renderer.render()
            ex.env_renderer.disable_segmentation_rendering()
            gids = np.where(ex.model.geom_bodyid == ex.model.body(target).id)[0]
            mask = np.isin(seg[..., 0], gids) & (seg[..., 1] == int(ex._mj.mjtObj.mjOBJ_GEOM))
            visible_px = int(mask.sum())
            erased_fraction = float(np.mean(opacity[mask] > .5)) if visible_px else None
            anchor_error = distances[dynamic_id]*1000 if detected else None
            events = list(ex.pick(dynamic_id, cycle=1)) if detected else [dict(type='PERCEPTION_TARGET_MISSING')]
            truth = ex.judge_truth()
            trace = ex.traces[-1] if detected else SimpleNamespace(released_in_basket=False,
                        timed_out=False, vetoed=False, hold_lost=False, released=False, steps=0, home_steps=0)
            tindex = ex.interaction.targets.index(target)
            pads = ex.interaction.normals[tindex]
            still_held = bool(max(pads) >= .25)
            strict = bool(target in truth['basket'] and trace.released_in_basket and ex._at_rest()
                          and not trace.timed_out and not trace.vetoed and not trace.hold_lost
                          and not still_held and set(truth['detached']) == {target})
            initial_center = np.array(case['center_m'])
            original_center = initial_center - np.array(case['delta_m'])
            before_detach = [f for f in ex.frames if f['skill'] == 'S' and f['fruit'][target]['attached']]
            close = next((f for f in before_detach if f['jaw_cmd'] < .032), None)
            row = dict(**case, policy=health, perception_mode='dynamic', target_dynamic_id=dynamic_id if detected else None,
                       detected_anchors=ex._perceived_anchors, execution_started=detected,
                       elapsed_s=round(perf_counter()-start, 2),
                       stem_drift_mm=stem_drift_mm, visible_px=visible_px,
                       target_erased_fraction=erased_fraction, target_detected=detected,
                       anchor_error_mm=anchor_error, target_detached=target in truth['detached'],
                       target_in_basket=target in truth['basket'], still_held=still_held,
                       released_in_basket=trace.released_in_basket, released=trace.released,
                       returned_open=bool(detected and ex._at_rest()), strict_success=strict,
                       timed_out=trace.timed_out, hold_lost=trace.hold_lost,
                       wrong_pick=bool(set(truth['basket'])-{target}),
                       collateral_detachment=bool(set(truth['detached'])-{target}),
                       steps=trace.steps, home_steps=trace.home_steps, truth=truth, events=events,
                       closest_tcp_before_detach_mm=min((float(np.linalg.norm(np.array(f['tcp'])-initial_center)*1000)
                                                       for f in before_detach), default=None),
                       first_close_new_mm=float(np.linalg.norm(np.array(close['tcp'])-initial_center)*1000) if close else None,
                       first_close_old_mm=float(np.linalg.norm(np.array(close['tcp'])-original_center)*1000) if close else None)
            dump(dest / 'trace.json', ex.frames)
            if ex.states:
                np.savez_compressed(dest / 'replay.npz', qpos=np.array([s[0] for s in ex.states]),
                                    eq_active=np.array([s[1] for s in ex.states]), times=np.array([s[2] for s in ex.states]))
            dump(dest / 'result.json', row)
            print(json.dumps({k: row[k] for k in ('id', 'elapsed_s', 'target_detected', 'target_detached',
                                                    'target_in_basket', 'strict_success', 'timed_out')}, ensure_ascii=False), flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('mode', choices=['plan', 'run'])
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--worker', type=int, default=0)
    parser.add_argument('--workers', type=int, default=1)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    if args.mode == 'plan':
        plan(args.out)
    else:
        run(args.out, args.worker, args.workers)
