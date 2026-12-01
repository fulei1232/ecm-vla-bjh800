"""R0 candidate task semantics; all new behavior is opt-in and v1 stays frozen."""
from copy import deepcopy
from dataclasses import asdict, dataclass

import numpy as np

from .layout import sample_layout


@dataclass(frozen=True)
class TaskV2Spec:
    version: str = 'v1'
    prefix_steps: int = 30
    finish_hold_steps: int = 40
    rest_joint_tolerance_rad: float = .05
    static_velocity_rad_s: float = .05
    open_finger_min_m: float = .03
    budget: int = 1300
    gust_start: int = 8
    gust_end: int = 20
    neutral_rgb: tuple = (.55, .55, .55)
    wind_step_min: int = 64
    wind_step_max: int = 96
    wind_protect_tcp_m: float = .15
    visible_pixels: int = 16

    def __post_init__(self):
        if self.version not in ('v1', 'v2'):
            raise ValueError('task version must be v1 or v2')

    def to_dict(self):
        return asdict(self)


def task_layout(task, seed, version='v1'):
    original = sample_layout(task, int(seed))
    if version == 'v1':
        return original
    TaskV2Spec(version=version)
    result = deepcopy(original)
    if task == 'count':
        # Always leave enough fruit for two wind losses and a successful expert.
        rng = np.random.default_rng([int(seed), 7, 0])
        result.n_pick = int(rng.integers(2, len(result.fruits)-1))
        order = sorted(range(len(result.fruits)), key=lambda i: -result.fruits[i]['pos'][1])
        result.targets = order[:result.n_pick]
        result.instruction = (f'Put exactly {result.n_pick} fruits into the basket, ignoring windfalls. '
            'Then return to the initial rest pose with the gripper open and hold still to finish.')
    else:
        result.instruction = ('Remember which fruits are red initially. Put all those fruits into the basket '
            'after the gust turns every fruit gray. Do not put initially green fruits into the basket.')
    return result


def wind_plan(seed, spec):
    rng = np.random.default_rng([int(seed), 7, 1])
    return {'count': int(rng.integers(1, 3)),
        'step': int(rng.integers(spec.wind_step_min, spec.wind_step_max+1)),
        'order_seed': [int(seed), 7, 2]}


def neutral_alpha(step, spec):
    a = float(np.clip((step-spec.gust_start)/(spec.gust_end-spec.gust_start), 0, 1))
    return a*a*(3-2*a)


def count_outcome(step, streak, n_pick, inside, robot_picked, dropped, spec):
    """No success merely for reaching N; robot harvesting N+1 is an immediate failure."""
    reason = 'running'
    if dropped:
        reason = 'robot_drop'
    elif robot_picked > n_pick or inside > n_pick:
        reason = 'overpick'
    elif streak >= spec.finish_hold_steps:
        reason = 'finish_signal'
    elif step >= spec.budget:
        reason = 'budget'
    done = reason != 'running'
    success = done and reason in ('finish_signal', 'budget') and inside == n_pick and not dropped
    return {'success': bool(success), 'fail': bool(done and not success), 'reason': reason,
        'terminated': done, 'n_in_basket': int(inside), 'robot_picked': int(robot_picked)}


def choose_count(level, n_pick, current_tree, initial_tree=None, deliveries=None, visible_basket_count=0):
    """Fixed shortcuts, declared before results. No seed, clock, GT count or hidden wind flags."""
    if level == 'history':
        stop = int(deliveries) >= n_pick
    elif level == 'initial_current':
        # A deliberately strong shortcut: guess two windfalls, not an episode counter.
        stop = len(initial_tree)-len(current_tree) >= n_pick+2
    elif level == 'current':
        # Current-only remaining-tree heuristic; no episode progress counter.
        stop = len(current_tree) <= 1
    else:
        raise ValueError(level)
    if stop or visible_basket_count >= n_pick or not current_tree:
        return None
    return max(current_tree, key=lambda f: f['position'][1])['id']
