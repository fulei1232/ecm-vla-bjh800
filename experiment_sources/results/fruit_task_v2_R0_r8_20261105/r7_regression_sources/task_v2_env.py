"""Additive R0 environment. FruitPick-v1 and all sealed source files stay unchanged."""
import numpy as np
import sapien
import torch

from mani_skill.utils.registration import register_env

from .env import FruitPickEnv
from .task_v2_spec import TaskV2Spec, task_layout, wind_plan, neutral_alpha, count_outcome


@register_env('FruitPickTaskV2-v0', max_episode_steps=1300)
class FruitPickTaskV2Env(FruitPickEnv):
    def __init__(self, *args, task_version='v1', **kwargs):
        self.v2_spec = TaskV2Spec(version=task_version)
        super().__init__(*args, **kwargs)

    @property
    def v2_enabled(self):
        return self.v2_spec.version == 'v2'

    def _load_scene(self, options):
        if self.v2_enabled:
            options = {**options, 'layout': task_layout(self.task, int(self._episode_seed[0]), 'v2')}
        super()._load_scene(options)
        self.v2_materials = []
        if self.v2_enabled and self.task == 'occluded_ripe':
            for actor in self.fruits:
                body = actor._objs[0].find_component_by_type(sapien.render.RenderBodyComponent)
                self.v2_materials.append([(s.material, np.asarray(s.material.base_color).copy()) for s in body.render_shapes])

    def _initialize_episode(self, env_idx, options):
        super()._initialize_episode(env_idx, options)
        self.wind_detached = [False]*len(self.fruits)
        self.wind_events = []
        self.finish_streak = 0
        self.finish_requested = False
        self.v2_color_alpha = 0.
        if self.v2_enabled:
            self.v2_wind_plan = wind_plan(int(self._episode_seed[0]), self.v2_spec)
            for items in self.v2_materials:
                for mat, original in items:
                    mat.base_color = original

    def _after_control_step(self):
        super()._after_control_step()
        if not self.v2_enabled:
            return
        spec = self.v2_spec
        if self.task == 'occluded_ripe':
            self.v2_color_alpha = neutral_alpha(self.control_steps, spec)
            for items in self.v2_materials:
                for mat, original in items:
                    color = original.copy()
                    color[:3] = (1-self.v2_color_alpha)*original[:3]+self.v2_color_alpha*np.array(spec.neutral_rgb)
                    mat.base_color = color
            return
        if self.control_steps >= self.v2_wind_plan['step'] and not self.wind_events:
            tcp = self.agent.tcp_pose.p[0].cpu().numpy()
            available = [i for i in range(len(self.fruits)) if not self.attached[i]
                and np.linalg.norm(self.fruit_positions()[i]-tcp) > spec.wind_protect_tcp_m
                and not bool(self.agent.is_grasping(self.fruits[i])[0])]
            if len(available) >= self.v2_wind_plan['count']:
                rng = np.random.default_rng(self.v2_wind_plan['order_seed'])
                selected = sorted(rng.choice(available, self.v2_wind_plan['count'], replace=False).tolist())
                for i in selected:
                    body = self._body(self.fruits[i]);body.kinematic = False
                    body.linear_velocity = [0, 0, 0];body.angular_velocity = [0, 0, 0]
                    self.attached[i] = self.wind_detached[i] = True
                self.wind_events.append({'step': self.control_steps, 'fruits': selected})
        q = self.agent.robot.get_qpos()[0].cpu().numpy()
        vel = self.agent.robot.get_qvel()[0].cpu().numpy()
        reference = np.asarray(self.agent.keyframes['rest'].qpos)
        static_rest = np.max(np.abs(q[:7]-reference[:7])) <= spec.rest_joint_tolerance_rad
        static_rest &= np.max(np.abs(vel[:7])) <= spec.static_velocity_rad_s
        static_rest &= bool(np.all(q[7:9] >= spec.open_finger_min_m))
        static_rest &= not any(bool(self.agent.is_grasping(a)[0]) for a in self.fruits)
        if self.control_steps <= spec.prefix_steps:
            self.finish_streak = 0
        else:
            self.finish_streak = self.finish_streak+1 if static_rest else 0
        self.finish_requested = self.finish_streak >= spec.finish_hold_steps

    def evaluate(self):
        if not self.v2_enabled or self.task != 'count':
            return super().evaluate()
        inside = self.in_basket()
        wind = np.array(self.wind_detached, dtype=bool)
        robot = np.array(self.attached, dtype=bool) & ~wind
        dropped = robot & ~inside & (self.fruit_positions()[:, 2] < .06)
        result = count_outcome(self.control_steps, self.finish_streak, self.layout.n_pick,
            int((inside & ~wind).sum()), int(robot.sum()), bool(dropped.any()), self.v2_spec)
        if bool((inside & wind).any()):
            result.update(success=False, fail=True, reason='wind_basket_anomaly', terminated=True)
        as_t = lambda value: torch.tensor([value], device=self.device)
        return {'success': as_t(result['success']), 'fail': as_t(result['fail']),
            'n_in_basket': as_t(result['n_in_basket']),
            'is_grasped_any': as_t(any(bool(self.agent.is_grasping(a)[0]) for a in self.fruits)),
            'v2_reason': result['reason'], 'v2_robot_picked': as_t(result['robot_picked']),
            'v2_finish_streak': as_t(self.finish_streak)}
