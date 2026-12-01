"""First intervention-DAgger round: 20k learner states, verified expert continuations.

Simulator truth is permitted only for expert planning and collection QA. Learner
inputs use real SAM anchors. Policy-prefix actions are audit data, never labels.
"""
import argparse
from collections import Counter, deque
from copy import deepcopy
import fcntl
import json
import os
from pathlib import Path
import time

import mujoco as mj
import numpy as np
from PIL import Image

from generalize import REPO, COLL, setting_for, dump
from vla_executor import VlaOrchardExecutor, build_non_target_slots
from pi05_policy import Pi05PolicyClient, action_to_ctrl, resized_environment, OPEN_M
from online_perception import OnlinePerceptor, Sam3Client, project_sphere
from harness.isolate import isolate
from collection_pilot import EG2Search
from formal_collection import render, write_episode
from scan import REST, BASKET, HALF, HEIGHT
from place_low import place_low, PlacementPathUnavailable
import demo
import collection_pilot


_resize_fruit = collection_pilot.resize_fruit
def resize_training_fruit(spec, names, diameter_mm):
    """Support the new 54 mm training size without changing production assets."""
    if diameter_mm != 54:
        return _resize_fruit(spec,names,diameter_mm)
    _resize_fruit(spec,names,62)
    scale = 54/62
    for name in names:
        fruit = spec.geom(f'{name}_contact')
        fruit.size *= scale
        fruit.pos *= scale
        fruit.mass *= scale**3
        for mesh_name in (name, f'Calyx_{name.rsplit("_",1)[1]}'):
            mesh = spec.mesh(mesh_name)
            if mesh is not None:
                mesh.scale *= scale
        assert np.isclose(max(fruit.size),.027)
collection_pilot.resize_fruit = resize_training_fruit


class Reject(RuntimeError):
    pass


def distance_bin(case):
    return '20-50' if case['shift_mm'] < 50 else '50-100' if case['shift_mm'] < 100 else '100-150'


def eligible(case, counts, protocol):
    scene_cap = protocol.get('large_max_per_scene',protocol['max_per_scene']) if distance_bin(case)=='100-150' else protocol['max_per_scene']
    return (counts['accepted'] < protocol['accepted_goal']
            and counts['distance_bins'].get(distance_bin(case),0) < protocol['distance_bin_quotas'][distance_bin(case)]
            and counts['scenes'].get(case['scene'],0) < scene_cap
            and counts['targets'].get(case['target'],0) < protocol['max_per_target'])


class ExpertSearch(EG2Search):
    def __init__(self, ex):
        super().__init__(ex.model)
        mj.mj_copyData(self.d, ex.model, ex.data)
        self.pads = set(ex.interaction.pads)
        self.leaves = set(ex.interaction.leaf_geom)

    def collision(self, q, target=None, opening=OPEN_M):
        self.set_pose(q, opening)
        mj.mj_collision(self.m, self.d)
        for c in self.d.contact[:self.d.ncon]:
            a, b = map(int, c.geom)
            if c.dist > -.00015 or not (a in self.arm_geom or b in self.arm_geom):
                continue
            if a in self.leaves or b in self.leaves:
                continue
            if target in (a, b) and (a in self.pads or b in self.pads):
                continue
            return self.m.geom(a).name, self.m.geom(b).name
        return None


def route(search, start, goal, frozen):
    poses = [np.asarray(start), np.asarray(goal), REST,
             *[np.asarray(q) for name, q in frozen['poses'].items() if name != 'rest']]
    previous = {0: None}
    queue = deque([0])
    while queue:
        i = queue.popleft()
        for j, q in enumerate(poses):
            if j in previous or not search.path_clear([poses[i], q], None, OPEN_M):
                continue
            previous[j] = i
            if j == 1:
                indices = [1]
                while previous[indices[-1]] is not None:
                    indices.append(previous[indices[-1]])
                return [poses[k] for k in indices[::-1]]
            queue.append(j)
    raise Reject('no collision-free connection from learner state')


def expert_plan(ex, target, frozen):
    item = deepcopy(frozen['item_paths'][target])
    center = ex.data.geom_xpos[ex.model.geom(target + '_contact').id].copy()
    search = ExpertSearch(ex)
    forward, rotation = np.array(item['forward']), np.array(item['rotation'])
    path = []
    for distance, seed in zip((.105, .075, .045, .020, 0), item['q_approach_rad']):
        q = search.ik(center - (distance + .010) * forward, rotation, np.array(seed), maxiter=100)
        if q is None or search.collision(q, ex.model.geom(target + '_contact').id):
            raise Reject('expert approach IK or hard collision')
        path.append(q)
    if not search.path_clear(path, ex.model.geom(target + '_contact').id):
        raise Reject('expert approach path collision')
    item.update(position_m=center.tolist(), q_approach_rad=np.array(path))
    incoming = route(search, ex.data.qpos[ex.arm], path[0], frozen)
    outgoing = route(search, path[0], REST, frozen)
    return item, incoming, outgoing


def plan(root):
    scenes = json.loads((COLL / 'scenes.json').read_text())['scenes']
    heldout = json.loads((REPO / 'runs/memharvest_v33_pi05_20261124/harness-generalization-20261126/plan.json').read_text())
    heldout_xyz = np.array([c['center_m'] for c in heldout])
    old_xyz = np.array([p['position_m'] for p in json.loads((COLL / 'fixed-trajectories.json').read_text())['item_paths'].values()])
    jobs = []
    rng = np.random.default_rng(2026112607)
    for index in range(450):
        scene = scenes[index % len(scenes)]
        active = [s for s in scene['slots'] if s['present']]
        slot = active[(index // len(scenes)) % len(active)]
        low, high = ((.025, .045), (.045, .075), (.075, .10))[(index // len(scenes)) % 3]
        for _ in range(1000):
            direction = rng.normal(size=3)
            direction[1] = -abs(direction[1])
            delta = direction / np.linalg.norm(direction) * rng.uniform(low, high)
            center = np.array(slot['center_m']) + delta
            if min(np.linalg.norm(heldout_xyz-center, axis=1)) < .020:
                continue
            if min(np.linalg.norm(old_xyz-center, axis=1)) < .020:
                continue
            if any(np.linalg.norm(center-np.array(s['center_m'])) < (slot['diameter_mm']+s['diameter_mm'])/2000+.012
                   for s in active if s['id'] != slot['id']):
                continue
            break
        else:
            raise RuntimeError('candidate sampling exhausted')
        jobs.append(dict(id=f'D{index:04d}', scene=scene['id'], target=slot['id'], seed=7260000+index,
                         center_m=center.tolist(), delta_m=delta.tolist(), shift_mm=float(np.linalg.norm(delta)*1000),
                         heldout_distance_mm=float(min(np.linalg.norm(heldout_xyz-center, axis=1))*1000),
                         max_learner_steps=(60, 90, 120)[(index // 15) % 3]))
    root.mkdir(parents=True, exist_ok=True)
    with (root / 'plan.json').open('x') as f:
        json.dump(jobs, f, indent=2)
    dump(root / 'protocol.json', dict(round=1, method='intervention DAgger', accepted_goal=50,
         learner_checkpoint=20000, gripper='cradle', old_test_exclusion_m=.020,
         learner='real SAM dynamic anchors; S policy; 4 actions/chunk; alpha=.5; 10 Hz',
         intervention='stall, closing while off target, or 6/9/12 s budget; no reset at handoff',
         expert='simulation-truth IK plus existing physical pick and low-placement controller',
         labels='expert continuation only; no learner prefix actions; 10 Hz absolute joint targets plus jaw',
         acceptance='only intended fruit detached, floor-supported low placement, open and back at rest, no hard collisions',
         training_started=False, evaluation_points_are_not_training_data=True))


def learner(ex, target, dest, root, case):
    with (root / 'sam.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        ex.initial_observation()
    center = ex.data.geom_xpos[ex.model.geom(target+'_contact').id]
    distances = {k: np.linalg.norm(np.array(v[0])-center) for k, v in ex._perceived_anchors.items()}
    sid = min(distances, key=distances.get) if distances else None
    if sid is None or distances[sid] > .045:
        raise Reject('target not detected by SAM')
    non_targets = build_non_target_slots(sid, ex.setting['slots'], ex._perceived_anchors,
                                        radius_padding_m=ex.radius_padding_m, stem_extension_m=ex.stem_extension_m)
    rgb, depth, wrist, cam = ex.render_sensors()
    isolated, opacity = isolate(rgb, depth, cam, non_targets, depth_kind='z')
    ex.env_renderer.enable_segmentation_rendering()
    seg = ex.env_renderer.render()
    ex.env_renderer.disable_segmentation_rendering()
    gids = np.where(ex.model.geom_bodyid == ex.model.body(target).id)[0]
    mask = np.isin(seg[..., 0], gids) & (seg[..., 1] == int(mj.mjtObj.mjOBJ_GEOM))
    if mask.sum() < 40 or np.mean(opacity[mask] > .5) > .1:
        raise Reject('target invisible or erased by isolation')
    fruits = []
    for slot in ex.setting['slots']:
        if not slot['present']:
            continue
        fgids = np.where(ex.model.geom_bodyid == ex.model.body(slot['id']).id)[0]
        fmask = np.isin(seg[...,0],fgids) & (seg[...,1] == int(mj.mjtObj.mjOBJ_GEOM))
        fruits.append(dict(target=slot['id'],visible=int(fmask.sum()),unmasked=int((opacity[fmask]<.5).sum())))
    ambiguous = [f for f in fruits if f['target'] != target and f['unmasked'] >= 40 and f['unmasked'] > .1*f['visible']]
    dump(dest/'isolation-audit.json', dict(episode=case['id'],passed=not ambiguous,fruits=fruits,ambiguous=ambiguous))
    if ambiguous:
        raise Reject('non-target fruit remains visible after SAM isolation')
    for key, value in [('environment', rgb), ('isolated', isolated), ('wrist', wrist)]:
        Image.fromarray(value).save(dest / f'initial-{key}.png')
    rows, raw_actions, tcp = [], [], []
    prev = ex.data.qpos[ex.arm].copy()
    reason = 'budget'
    for step in range(case['max_learner_steps']):
        if step % 4 == 0:
            rgb, depth, wrist, cam = ex.render_sensors()
            isolated, _ = isolate(rgb, depth, cam, non_targets, depth_kind='z')
            # Same lock as the earlier evaluation clients for the persistent 20k service.
            with Path(os.environ['DAGGER_POLICY_LOCK']).open('a') as lock:
                fcntl.flock(lock, fcntl.LOCK_EX)
                chunk = ex.policy.predict(resized_environment(isolated), wrist, ex.current_state_8(),
                                          skill='S', seed=case['seed']*10000+500+step)
        action = chunk[step % 4]
        arm, jaw = action_to_ctrl(action, prev, smooth_alpha=.5)
        rows.append((ex.data.qpos.copy(), ex.data.qvel.copy(), ex.data.ctrl.copy(), ex.data.eq_active.copy(), float(ex.data.time)))
        raw_actions.append(np.asarray(action[:8]).copy())
        ex._step_physics(arm, jaw)
        prev = arm
        tcp.append(ex.data.site_xpos[ex.tcp_site].copy())
        if ex.interaction.events:
            raise Reject('learner detached a fruit before intervention')
        distance = float(np.linalg.norm(tcp[-1]-np.array(ex._perceived_anchors[sid][0])))
        if step >= 8 and jaw < .032 and distance > .055:
            reason = 'off_target_closing'
            break
        if step >= 39 and np.max(np.linalg.norm(np.array(tcp[-20:])-tcp[-1], axis=1)) < .006 and distance > .045:
            reason = 'stalled_short_or_offset'
            break
    if np.linalg.norm(ex.data.qpos[ex.arm]-REST) < .15:
        raise Reject('learner did not leave rest')
    if ex.interaction.contacts:
        raise Reject('learner is in hard contact at intervention')
    np.savez_compressed(dest / 'learner-prefix.npz', qpos=np.array([r[0] for r in rows]),
                        qvel=np.array([r[1] for r in rows]), ctrl=np.array([r[2] for r in rows]),
                        eq_active=np.array([r[3] for r in rows]), time_s=[r[4] for r in rows],
                        action=np.array(raw_actions), tcp=np.array(tcp))
    flag = mj.mjtState.mjSTATE_INTEGRATION
    state = np.empty(mj.mj_stateSize(ex.model, flag))
    mj.mj_getState(ex.model, ex.data, state, flag)
    np.savez_compressed(dest / 'handoff.npz', integration_state=state, state_spec=int(flag),
                        qpos=ex.data.qpos, qvel=ex.data.qvel, ctrl=ex.data.ctrl, eq_active=ex.data.eq_active,
                        time_s=ex.data.time, interaction_rest=ex.interaction.rest,
                        interaction_over_time=ex.interaction.over_time, interaction_bilateral_time=ex.interaction.bilateral_time)
    return non_targets, dict(reason=reason, learner_steps=step+1, learner_time_s=float(ex.data.time),
                            target_dynamic_id=sid, anchors=ex._perceived_anchors,
                            tcp_target_distance_mm=distance*1000, target_visible_pixels=int(mask.sum()),
                            target_erased_fraction=float(np.mean(opacity[mask] > .5)))


def expert(ex, target, frozen):
    item, incoming, outgoing = expert_plan(ex, target, frozen)
    trial = demo.Pick(ex.model, ex.data, item, interaction=ex.interaction)
    radius = ex.model.geom(target+'_contact').size[0]
    trial.close = max(.010, radius-.011)
    if target == 'Apple_010' and radius > .030:
        trial.close -= .0035
    it, d = ex.interaction, ex.data
    start = float(d.time)
    samples, commands = [], []
    hard = set()
    original_step = it.step
    physics_steps = 0

    def recorded_step():
        nonlocal physics_steps
        if physics_steps % ex.substeps_per_step == 0:
            samples.append((d.qpos.copy(), d.qvel.copy(), d.eq_active.copy(), float(d.time)-start,
                            ex.current_state_8().copy()))
        result = original_step()
        physics_steps += 1
        if physics_steps % ex.substeps_per_step == 0:
            commands.append(np.r_[d.ctrl[ex.act_arm], 2*d.ctrl[ex.act_jaws].mean()/OPEN_M-1])
        for a, b in it.contacts:
            if trial.index in (it.apple_geom.get(a), it.apple_geom.get(b)) and (a in it.pads or b in it.pads):
                continue
            hard.add(tuple(sorted((ex.model.geom(a).name, ex.model.geom(b).name))))
        return result

    it.step = recorded_step

    def advance(q, opening):
        d.ctrl[ex.act_arm] = q
        d.ctrl[ex.act_jaws] = opening
        it.step()

    def move(qa, qb, opening, seconds):
        for k in range(1, round(seconds/ex.dt)+1):
            u = k/round(seconds/ex.dt)
            advance(qa+(qb-qa)*(u*u*(3-2*u)), opening)

    try:
        # A real transition from learner qpos/velocity; no reset, teleport or reweld.
        qa = d.qpos[ex.arm].copy()
        jaw = float(d.ctrl[ex.act_jaws].mean())
        for k in range(1, round(.4/ex.dt)+1):
            advance(qa, jaw+(OPEN_M-jaw)*k/round(.4/ex.dt))
        for a, b in zip(incoming, incoming[1:]):
            move(a, b, OPEN_M, max(.85, np.max(abs(b-a))/.65))
        trial.attach_run(it)
        for _ in range(round(5.18/ex.dt)):
            trial.step()
        if [e['apple'] for e in it.events] != [target]:
            raise Reject('expert did not detach only the intended fruit')
        for a, b in zip(outgoing, outgoing[1:]):
            move(a, b, trial.close, max(.85, np.max(abs(b-a))/.65))
        move(REST, REST, trial.close, .45)
        placement = place_low(ex.model, d, trial, advance, OPEN_M)
        # All training frames have exactly one complete 100 ms action interval.
        while physics_steps % ex.substeps_per_step:
            advance(REST, OPEN_M)
    finally:
        it.step = original_step
    truth = ex.judge_truth()
    passed = (truth['detached'] == [target] and truth['basket'] == [target] and ex._at_rest()
              and placement['controlled_touchdown'] and placement['release_floor_supported']
              and placement['post_open_descent_m'] < .006 and not hard
              and max(it.normals[trial.index]) < .25)
    outcome = dict(success=bool(passed), detached=truth['detached'], basket_confirmed_gt=target in truth['basket'],
                   rest_error_rad=truth['rest_error_rad'], hard_contacts=sorted(hard), **placement)
    if not passed:
        raise Reject('expert completion rejected: '+json.dumps(outcome))
    assert len(samples) == len(commands) and len(samples) > 20
    low = dict(time_s=np.array([s[3] for s in samples]), state=np.array([s[4] for s in samples], dtype=np.float32),
               action=np.array(commands, dtype=np.float32), qpos=np.array([s[0] for s in samples]),
               qvel=np.array([s[1] for s in samples]), eq_active=np.array([s[2] for s in samples]),
               expert_mask=np.ones(len(samples), dtype=bool))
    return outcome, low


def prepare(dest, raw, non_targets, ex):
    count = len(raw['time_s'])
    _, _, _, camera = ex.render_sensors()
    path = dest / 'expert.rgb.npy'
    frames = np.lib.format.open_memmap(path.with_suffix('.part'), mode='w+', dtype=np.uint8, shape=(count,2,256,256,3))
    for i in range(count):
        image, _ = isolate(raw['environment_rgb'][i], raw['environment_depth_z_m'][i], camera, non_targets, depth_kind='z')
        frames[i, 0] = resized_environment(image)
        frames[i, 1] = raw['wrist_rgb'][i]
    frames.flush()
    del frames
    path.with_suffix('.part').replace(path)
    np.save(dest / 'expert.motion.npy', np.stack([raw['state'], raw['action']], axis=1), allow_pickle=False)


def run(root, worker, workers):
    cases = json.loads((root/'plan.json').read_text())
    scenes = {s['id']:s for s in json.loads((COLL/'scenes.json').read_text())['scenes']}
    frozen = json.loads((COLL/'fixed-trajectories.json').read_text())
    protocol = json.loads((root/'protocol.json').read_text())
    policy = Pi05PolicyClient(os.environ['DAGGER_POLICY_URL'])
    health = policy.health()
    assert health['checkpoint'].endswith('/checkpoints/20000')
    for i, case in enumerate(cases):
        if i % workers != worker:
            continue
        counts = json.loads((root/'counts.json').read_text())
        if counts['accepted'] >= protocol['accepted_goal']:
            break
        if not eligible(case, counts, protocol):
            continue
        dest = root/'episodes'/case['id']
        dest.mkdir(parents=True, exist_ok=True)
        if (dest/'accepted.json').exists() or (dest/'rejected.json').exists():
            continue
        start = time.monotonic()
        setting = setting_for(case, scenes)
        for slot in setting['slots']:
            if slot['id'] == case['target']:
                slot.update(case.get('target_appearance', {}))
        dump(dest/'case.json', case | {'setting':setting})
        try:
            with VlaOrchardExecutor(REPO, COLL, setting, policy, gripper_design='cradle', seed=case['seed'],
                                   perceptor=OnlinePerceptor(Sam3Client('http://127.0.0.1:23851'), use_dynamic_ids=True),
                                   evidence_dir=dest/'perception') as ex:
                if 'initial_arm_delta_rad' in case:
                    ex.data.qpos[ex.arm] = REST + np.array(case['initial_arm_delta_rad'])
                    ex.data.ctrl[ex.act_arm] = ex.data.qpos[ex.arm]
                    mj.mj_forward(ex.model, ex.data)
                    ex.interaction.calibrate()
                    search = ExpertSearch(ex)
                    if search.collision(ex.data.qpos[ex.arm], None):
                        raise Reject('initial arm perturbation collision')
                # Cheap geometric rejection before invoking the policy.
                expert_plan(ex, case['target'], frozen)
                non_targets, handoff = learner(ex, case['target'], dest, root, case)
                dump(dest/'intervention.json', handoff)
                outcome, raw = expert(ex, case['target'], frozen)
                checkpoint = np.load(dest/'handoff.npz', allow_pickle=False)
                assert np.array_equal(raw['qpos'][0], checkpoint['qpos'])
                assert np.array_equal(raw['qvel'][0], checkpoint['qvel'])
                assert np.array_equal(raw['eq_active'][0], checkpoint['eq_active'])
                images = render(ex.model, mj.MjData(ex.model), ex.env_renderer, ex.wrist_renderer,
                                (ex.env_cam_id, ex.wrist_cam_id), raw['qpos'])
                raw.update(images)
                raw.update(slot_centers_m=np.array([s['center_m'] for s in setting['slots']]),
                           slot_present=np.array([s['present'] for s in setting['slots']]),
                           slot_radius_m=np.array([s.get('diameter_mm',62)/2000 for s in setting['slots']]))
                assert all(len(raw[k]) == len(raw['state']) for k in ('environment_rgb','environment_depth_z_m','wrist_rgb','action'))
                assert np.isfinite(raw['environment_depth_z_m']).all() and raw['environment_depth_z_m'].min() > 0
                write_episode(dest/'expert.npz', raw)
                prepare(dest, raw, non_targets, ex)
                meta = case | outcome | dict(kind='S', records=len(raw['state']), sample_hz=10, intervention=handoff,
                     policy=health, slot_ids=[s['id'] for s in setting['slots']], gripper='cradle',
                     language='pick the fruit, place it in the basket, and return to the rest pose.',
                     expert_labels_only=True, handoff_state_exact=True,
                     distance_bin=distance_bin(case),
                     target_appearance=next({k:s[k] for k in ('diameter_mm','ripeness_score','color')}
                                            for s in setting['slots'] if s['id']==case['target']),
                     bytes=(dest/'expert.npz').stat().st_size, wall_s=round(time.monotonic()-start,2))
                with (root/'accept.lock').open('a') as lock:
                    fcntl.flock(lock, fcntl.LOCK_EX)
                    counts = json.loads((root/'counts.json').read_text())
                    if not eligible(case, counts, protocol):
                        dump(dest/'surplus.json', meta)
                        status = 'SURPLUS'
                    else:
                        dump(dest/'accepted.json', meta)
                        counts['accepted'] += 1
                        for key, value in [('distance_bins',distance_bin(case)),('scenes',case['scene']),('targets',case['target'])]:
                            counts[key][value] = counts[key].get(value,0)+1
                        dump(root/'counts.pending', counts)
                        (root/'counts.pending').replace(root/'counts.json')
                        status = 'ACCEPT'
                print(status, case['id'], case['scene'], case['target'], handoff['reason'], meta['records'], flush=True)
        except (Reject, PlacementPathUnavailable) as error:
            dump(dest/'rejected.json', case | dict(reason=str(error), wall_s=round(time.monotonic()-start,2)))
            print('REJECT', case['id'], str(error)[:250], flush=True)
        except Exception as error:
            dump(dest/'error.json', case | dict(error=repr(error)))
            raise


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('command', choices=('plan','run'))
    p.add_argument('--root', type=Path, required=True)
    p.add_argument('--worker', type=int, default=0)
    p.add_argument('--workers', type=int, default=1)
    a = p.parse_args()
    plan(a.root) if a.command == 'plan' else run(a.root, a.worker, a.workers)
