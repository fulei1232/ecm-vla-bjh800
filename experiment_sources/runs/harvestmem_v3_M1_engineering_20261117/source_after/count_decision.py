"""Count-blind release/decision control. Counts are model inputs, never control inputs."""
from dataclasses import dataclass
import numpy as np


@dataclass(frozen=True)
class ReleaseSpec:
    open_threshold: float = .0392
    open_frames: int = 3


class ReleaseTrigger:
    def __init__(self, basket, spec=ReleaseSpec()):
        self.basket = dict(basket)
        self.spec = spec
        self.reset()

    def reset(self):
        self.last_t = None
        self.armed = False
        self.open_streak = 0
        self.cycle = 0

    def observe(self, timestep, previous_executed_gripper, fingers, tcp):
        """Observation at t is paired ONLY with the command executed from t-1 to t."""
        t = int(timestep)
        if self.last_t is not None:
            if t == self.last_t:
                return False
            if t != self.last_t + 1:
                raise ValueError('release observations must be consecutive; reset before replay')
        self.last_t = t
        q, p = np.asarray(fingers, float), np.asarray(tcp, float)
        if q.shape != (2,) or p.shape != (3,) or not np.isfinite(np.r_[q,p]).all():
            raise ValueError('invalid observed gripper/TCP')
        if previous_executed_gripper is None:
            if t != 0:
                raise ValueError('missing previously executed command')
            return False
        command = float(previous_executed_gripper)
        if not np.isfinite(command):
            raise ValueError('invalid executed gripper command')
        if command < 0:
            if not self.armed:
                self.cycle += 1
            self.armed = True
            self.open_streak = 0
            return False
        if not self.armed or command == 0:
            self.open_streak = 0
            return False
        self.open_streak = self.open_streak + 1 if min(q) >= self.spec.open_threshold else 0
        if self.open_streak < self.spec.open_frames:
            return False
        self.armed = False
        self.open_streak = 0
        center = np.asarray(self.basket['center'], float)
        return bool(np.all(abs(p[:2]-center[:2]) < self.basket['inner_half'])
                    and p[2] > center[2]+self.basket['height'])


def next_target(candidates):
    """Input is only (slot, position) of hanging candidates from shared geometry."""
    return max(candidates, key=lambda item: float(item[1][1]))[0] if candidates else None


@dataclass(frozen=True)
class DecisionSpec:
    window: int = 16
    continue_away_m: float = .02
    stop_toward_m: float = -.0005
    rest_joint_tolerance_rad: float = .05


class DecisionController:
    def __init__(self, basket, rest_tcp, rest_q, spec=DecisionSpec()):
        self.trigger = ReleaseTrigger(basket)
        self.rest_tcp = np.asarray(rest_tcp, float)
        self.rest_q = np.asarray(rest_q, float)[:7]
        self.spec = spec
        self.reset()

    def reset(self):
        self.trigger.reset()
        self.phase = 'initial'
        self.pending_target = None
        self.window_start = None
        self.window_tcp = None
        self.last_t = None

    @property
    def decision_active(self):
        return self.phase == 'decision'

    def planner_handoff(self):
        if self.phase != 'planner':
            raise RuntimeError('unexpected planner handoff')
        self.phase = 'local'
        self.pending_target = None

    def observe(self, timestep, previous_executed_gripper, fingers, tcp, joint_q, candidates):
        t = int(timestep)
        result = {'release_complete': False, 'interrupt_chunk': False, 'signal': None}
        if t == self.last_t:
            return result
        released = self.trigger.observe(t, previous_executed_gripper, fingers, tcp)
        self.last_t = t
        tcp = np.asarray(tcp, float)
        q = np.asarray(joint_q, float)[:7]
        if self.phase in ('initial','waiting_target') and t >= 30:
            self.pending_target = next_target(candidates)
            self.phase = 'planner' if self.pending_target is not None else 'waiting_target'
            result['interrupt_chunk'] = self.pending_target is not None
            result['signal'] = 'initial_target' if self.pending_target is not None else 'no_candidate'
            return result
        if released and self.phase != 'planner':
            self.phase = 'decision'
            self.window_start, self.window_tcp = t, tcp.copy()
            result.update(release_complete=True, interrupt_chunk=True, signal='release_complete', release_cycle=self.trigger.cycle)
            return result
        if not self.decision_active or t-self.window_start < self.spec.window:
            return result
        away = float(np.linalg.norm(tcp-self.rest_tcp)-np.linalg.norm(self.window_tcp-self.rest_tcp))
        target = next_target(candidates)
        directed = False
        if target is not None:
            pos = np.asarray(next(p for slot,p in candidates if slot==target), float)
            directed = float(np.dot(tcp-self.window_tcp, pos-self.window_tcp)) > 0
        near_rest = np.max(abs(q-self.rest_q)) <= self.spec.rest_joint_tolerance_rad
        if target is None:
            result['signal'] = 'no_candidate'
        elif away >= self.spec.continue_away_m and directed:
            self.phase, self.pending_target = 'planner', target
            result.update(interrupt_chunk=True, signal='continue')
        elif away <= self.spec.stop_toward_m or (near_rest and away < self.spec.continue_away_m):
            # Keep the condition active: stopping is still executed by the model.
            result['signal'] = 'stop'
        else:
            result['signal'] = 'uncertain' if target is not None else 'no_candidate'
        self.window_start, self.window_tcp = t, tcp.copy()
        return result


def validate_count_inputs(k, active):
    k = np.asarray(k)
    active = np.asarray(active)
    if k.dtype.kind not in 'iu' or k.dtype.kind == 'b' or np.any((k<0)|(k>10)):
        raise ValueError('count_k must be integer in [0,10], never clipped to N')
    if active.dtype.kind != 'b' or active.shape != k.shape:
        raise ValueError('decision_active must be boolean with the same shape as count_k')
    return k.astype(np.int32), active
