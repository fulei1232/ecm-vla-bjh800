"""Single specified fruit, using the old SAPIEN robot, camera and basket physics."""
from common import *
from copy import deepcopy
import numpy as np
from fruit_picking.layout import sample_layout, twig_clear, FRONT_CAMERA_EYE, FRONT_CAMERA_TARGET
from eval_episode import make_env, _front_wrist_state, GUARD
from memory_management.fruit_rescue_platform import guard_v2

BASE_SEEDS = (4100000, 4100016, 4100032)


def image_order(layout):
    forward = FRONT_CAMERA_TARGET - FRONT_CAMERA_EYE
    forward = forward / np.linalg.norm(forward)
    right = np.cross(forward, [0., 0., 1.])
    right /= np.linalg.norm(right)
    def x(i):
        p = np.asarray(layout.fruits[i]['pos']) - FRONT_CAMERA_EYE
        return float(p @ right / (p @ forward))
    return sorted(range(len(layout.fruits)), key=lambda i: (x(i), -layout.fruits[i]['pos'][2]))


def geometry(layout_id, seed):
    base = sample_layout('count', BASE_SEEDS[layout_id])
    order = image_order(base)
    rng = np.random.default_rng(seed)
    for rejected in range(2000):
        layout = deepcopy(base)
        delta = rng.uniform(-.025, .025, (len(base.fruits), 3))
        for i, (fruit, twig) in enumerate(zip(layout.fruits, layout.twigs)):
            fruit['pos'] = (np.asarray(fruit['pos']) + delta[i]).tolist()
            for key in ('end', 'stem_top'):
                twig[key] = np.asarray(twig[key]) + delta[i]
        for leaf in layout.leaves:
            i = leaf['twig']
            start, end = np.asarray(base.twigs[i]['start']), np.asarray(base.twigs[i]['end'])
            fraction = np.clip(np.dot(np.asarray(leaf['pos'])-start, end-start) / np.dot(end-start, end-start), 0, 1)
            leaf['pos'] = np.asarray(leaf['pos']) + fraction * delta[i]
        positions = np.asarray([f['pos'] for f in layout.fruits])
        distances = np.linalg.norm(positions[:,None] - positions[None,:], axis=-1) + np.eye(len(positions))
        if distances.min() < .09 or image_order(layout) != order:
            continue
        if not all(twig_clear(t, layout.fruits, owner=i) for i,t in enumerate(layout.twigs)):
            continue
        layout.n_pick = 1
        layout.targets = order
        layout.instruction = prompt(1)
        return layout, order, dict(seed=seed, rejections=rejected, offsets_m=delta.tolist())
    raise RuntimeError(f'No valid jitter for layout {layout_id}, seed {seed}')


class Trial:
    def __init__(self):
        self.env, _ = make_env('count')
        self.u = self.env.unwrapped

    def reset(self, row):
        import fruit_picking.task_v2_env as module
        layout, order, audit = geometry(row['layout'], row['geometry_seed'])
        self.target = order[row['number']-1]
        layout.targets = [self.target]
        layout.instruction = prompt(row['number'])
        original = module.task_layout
        module.task_layout = lambda *args, **kwargs: deepcopy(layout)
        try:
            self.env.reset(seed=row['geometry_seed'], options={'reconfigure': True})
        finally:
            module.task_layout = original
        self.u = self.env.unwrapped
        self.u.v2_wind_plan['absolute_step'] = 100000
        # This is a one-fruit targeting diagnostic, not a change to native Count scoring.
        self.u._replenish = lambda grasped, tcp: None
        self.order, self.audit = order, audit
        self.images, self.wrists, self.states, self.centers = [], [], [], []
        self.trace, self.commands, self.phases, self.tcp = [], [], [], []
        self.receipt_streak = 0
        self.correct_picked = self.delivered = False
        self.capture()
        rest = np.asarray(self.u.agent.keyframes['rest'].qpos)
        for _ in range(30):
            self.step(np.r_[rest[:7], 1.], 'observe', guard=False)
        assert self.u.control_steps == 30 and not self.trace[-1]['terminated']
        assert not any(self.u.attached[:self.u.original_slots])
        self.initial = self.facts()
        self.initial_hash = hashlib.sha256(b''.join(a.tobytes() for a in (
            self.images[-1], self.wrists[-1], self.states[-1]))).hexdigest()
        return self

    def capture(self):
        obs = self.u.get_obs()
        front, wrist, state = _front_wrist_state(self.u, obs)
        seg = obs['sensor_data']['front_camera']['segmentation'][0,...,0].cpu().numpy()
        centers = []
        for i in self.order:
            yy, xx = np.nonzero(seg == int(self.u.fruits[i].per_scene_id[0]))
            centers.append([float(xx.mean()) if len(xx) else -1., float(yy.mean()) if len(yy) else -1., len(xx)])
        self.images.append(front)
        self.wrists.append(wrist)
        self.states.append(state)
        self.centers.append(np.asarray(centers, np.float32))

    def facts(self):
        n = self.u.original_slots
        q = self.u.agent.robot.get_qpos()[0].cpu().numpy()
        return dict(t=int(self.u.control_steps), q=q.tolist(),
            tcp=self.u.agent.tcp_pose.p[0].cpu().numpy().tolist(),
            detached=list(map(bool, self.u.attached[:n])),
            basket=self.u.in_basket()[:n].tolist(), fruit_positions=self.u.fruit_positions()[:n].tolist())

    def step(self, command, phase='model', guard=True):
        command = np.asarray(command, np.float32)
        assert command.shape == (8,) and np.isfinite(command).all()
        raw = command.copy()
        clipped = projected = False
        if guard:
            command, audit = guard_v2(command, self.u.agent.robot.get_qpos()[0].cpu().numpy(), GUARD)
            clipped, projected = bool(audit['guard_clipped']), bool(audit['guard_projection'])
        _, _, term, trunc, info = self.env.step(np.asarray(command, np.float32))
        now = self.facts()
        picked = np.flatnonzero(now['detached']).tolist()
        self.correct_picked = picked == [self.target]
        released_inside = self.correct_picked and now['basket'][self.target] and self.target not in self.u._grasped()
        self.receipt_streak = self.receipt_streak + 1 if released_inside else 0
        self.delivered = self.receipt_streak >= self.u.v2_spec.receipt_steps
        self.commands.append(np.asarray(command, np.float32))
        self.phases.append(phase)
        self.tcp.append(now['tcp'])
        self.trace.append(dict(**now, raw_action=raw.tolist(), executed_action=np.asarray(command).tolist(),
            phase=phase, terminated=bool(term), truncated=bool(trunc), reason=info.get('v2_reason'),
            guard_clipped=clipped, guard_projection=projected, receipt_streak=self.receipt_streak))
        self.capture()
        return self.trace[-1]

    def save_frames(self, path):
        np.savez_compressed(path, front=np.stack(self.images), wrist=np.stack(self.wrists),
            state=np.stack(self.states), centers=np.stack(self.centers),
            commands=np.stack(self.commands), tcp=np.asarray(self.tcp), phase=np.asarray(self.phases))

    def result(self):
        return dict(target_actor=self.target, number_to_actor=self.order, geometry=self.audit,
            initial=self.initial, initial_sha256=self.initial_hash,
            initial_visible_centers=self.centers[30].tolist(),
            correct_picked=bool(self.correct_picked), specified_in_basket=bool(self.delivered),
            steps=len(self.trace)-30, final=self.trace[-1], trace=self.trace[30:],
            first16_tcp=self.tcp[30:46], first16_commands=[x.tolist() for x in self.commands[30:46]])

    def close(self):
        self.env.close()
