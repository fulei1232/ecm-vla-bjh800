"""Observation-only gripper-width receipt tracker and N-11 threshold calibration.

Computes APPROACH_ID, GRASP_CLOSE, HOLD_CONFIRMED, HOLD_LOST, HOLD_FAILED,
and RELEASE strictly from observable joint states, FK TCP pose, basket geometry,
and perceived memory anchors — never reading simulator ground truth.
"""

from dataclasses import asdict, dataclass
import json
from pathlib import Path

import numpy as np

from pi05_policy import OPEN_M


@dataclass(frozen=True)
class ReceiptThresholds:
    """Empirically calibrated thresholds for EG2 gripper on 50-62 mm fruit."""
    open_m: float = OPEN_M
    close_cmd_m: float = 0.025
    hold_min_jaw_m: float = 0.0195
    hold_max_jaw_m: float = 0.036
    hold_min_gap_m: float = 0.0025
    empty_jaw_max_m: float = 0.0185
    release_open_m: float = 0.032
    hold_confirm_steps: int = 3
    hold_lost_steps: int = 2
    basket_xy_margin_m: float = 0.04
    basket_z_min_m: float = -0.02
    basket_z_max_m: float = 0.30
    rest_error_rad: float = 0.05
    rest_jaw_min_m: float = 0.034

    def save(self, path: Path):
        Path(path).write_text(json.dumps(asdict(self), indent=2) + '\n', encoding='utf-8')

    @classmethod
    def load(cls, path: Path) -> 'ReceiptThresholds':
        return cls(**json.loads(Path(path).read_text(encoding='utf-8')))


def in_basket_release_zone(tcp_xyz: np.ndarray, basket_center: np.ndarray,
                           basket_half_xy: float | np.ndarray, basket_height: float,
                           thresholds: ReceiptThresholds) -> bool:
    pos = np.asarray(tcp_xyz, dtype=float)
    center = np.asarray(basket_center, dtype=float)
    xy_ok = bool(np.all(np.abs(pos[:2] - center[:2]) <= np.asarray(basket_half_xy, dtype=float) + thresholds.basket_xy_margin_m))
    z_rel = float(pos[2] - center[2])
    z_ok = thresholds.basket_z_min_m <= z_rel <= basket_height + thresholds.basket_z_max_m
    return xy_ok and z_ok


def nearest_anchors(tcp_xyz: np.ndarray, anchors: dict[str, np.ndarray]) -> tuple[str | None, float, float]:
    """Return (nearest_id, d1_m, d2_m) using only perceived memory anchors."""
    if not anchors:
        return None, float('inf'), float('inf')
    pos = np.asarray(tcp_xyz, dtype=float)
    ranked = sorted((float(np.linalg.norm(pos - np.asarray(center, dtype=float))), slot_id)
                    for slot_id, center in anchors.items())
    d1, first = ranked[0]
    d2 = ranked[1][0] if len(ranked) > 1 else 1.0
    return first, d1, d2


class GripperReceiptTracker:
    """Online 10 Hz receipt state machine for one pick cycle."""

    def __init__(self, target: str, cycle: int, anchors: dict[str, np.ndarray],
                 basket_center: np.ndarray, basket_half_xy: float | np.ndarray, basket_height: float,
                 *, thresholds: ReceiptThresholds | None = None, on_event=None):
        self.target = target
        self.cycle = int(cycle)
        self.anchors = {slot_id: np.asarray(center, dtype=float) for slot_id, center in anchors.items()}
        self.basket_center = np.asarray(basket_center, dtype=float)
        self.basket_half_xy = np.asarray(basket_half_xy, dtype=float)
        self.basket_height = float(basket_height)
        self.thresholds = thresholds or ReceiptThresholds()
        self.on_event = on_event

        self._event_seq = 0
        self.events: list[dict] = []
        self.close_initiated = False
        self.vetoed = False
        self.hold_confirmed = False
        self.hold_lost = False
        self.released = False
        self.released_in_basket = False
        self.approached_id: str | None = None
        self.approached_d1: float | None = None
        self.approached_d2: float | None = None

        self._hold_streak = 0
        self._empty_streak = 0
        self._release_wait = 0
        self._released_over_basket = False
        self._basket_observations = 0
        self._basket_load_streak = []

    @property
    def awaiting_basket_load(self):
        return (self.released and self._released_over_basket and self.hold_confirmed
                and not self.hold_lost and not self.released_in_basket and self._basket_observations < 20)

    def observe_basket_load(self, support_n):
        """Verify delayed landing from a stable scale increase, within two seconds at 10 Hz."""
        if not self.awaiting_basket_load:
            return
        self._basket_observations += 1
        if support_n is None or not np.isfinite(support_n) or support_n < .15:
            self._basket_load_streak = []
            return
        self._basket_load_streak.append(float(support_n))
        if len(self._basket_load_streak) >= 3:
            self.released_in_basket = True
            self._emit('BASKET_LOAD_CONFIRMED', source='stable_basket_load_after_release',
                       load_increase_n=round(min(self._basket_load_streak[-3:]),5),
                       stable_frames=3, frames_after_release=self._basket_observations)

    def _emit(self, kind: str, **values) -> dict:
        self._event_seq += 1
        event = dict(type=kind, cycle=self.cycle, event_id=f'{self.cycle}/{self._event_seq}', **values)
        self.events.append(event)
        if self.on_event is not None:
            self.on_event(event)
        return event

    def step(self, tcp_xyz: np.ndarray, jaw_qpos_m: float, jaw_ctrl_m: float,
             close_guard=None, *, pad_forces: tuple[float, float] | None = None,
             basket_support_n: float | None = None,
             release_clearance_m: float | None = None) -> str | None:
        """Process one 10 Hz observation step.

        Returns an abort reason ('veto' or 'hold_lost') if the executor must
        immediately abort the pick, open the gripper, and return to rest.
        """
        t = self.thresholds
        closing = jaw_ctrl_m <= t.close_cmd_m
        jaw_open = jaw_qpos_m >= t.release_open_m or jaw_ctrl_m >= t.release_open_m

        if not self.close_initiated and closing:
            approached, d1, d2 = nearest_anchors(tcp_xyz, self.anchors)
            self.approached_id, self.approached_d1, self.approached_d2 = approached, d1, d2
            if approached is not None:
                self._emit('APPROACH_ID', id=approached, nearest_m=round(d1, 5), second_m=round(d2, 5))
                if close_guard is not None and not close_guard(self.target, approached, d1, d2):
                    self.vetoed = True
                    return 'veto'
            self.close_initiated = True
            self._emit('GRASP_CLOSE', jaw_ctrl_m=round(float(jaw_ctrl_m), 5), jaw_qpos_m=round(float(jaw_qpos_m), 5))

        if not self.close_initiated or self.released or self.hold_lost:
            return None

        if closing and not self.hold_confirmed:
            gap = jaw_qpos_m - jaw_ctrl_m
            holding_now = (t.hold_min_jaw_m <= jaw_qpos_m <= t.hold_max_jaw_m) and (gap >= t.hold_min_gap_m)
            if pad_forces is not None:
                holding_now = min(pad_forces) >= .25
            if holding_now:
                self._hold_streak += 1
                if self._hold_streak >= t.hold_confirm_steps:
                    self.hold_confirmed = True
                    self._emit('HOLD_CONFIRMED', source='bilateral_tactile' if pad_forces is not None else 'gripper_width_receipt',
                               jaw_qpos_m=round(float(jaw_qpos_m), 5), jaw_gap_m=round(float(gap), 5))
            else:
                self._hold_streak = 0
            return None

        if self.hold_confirmed and not self.released:
            if pad_forces is not None and basket_support_n is None:
                # Legacy controlled-placement callers finalize their own receipts.
                return None
            over_basket = in_basket_release_zone(
                tcp_xyz, self.basket_center, self.basket_half_xy, self.basket_height, t
            )
            gap = jaw_qpos_m - jaw_ctrl_m
            releasing_over_basket = over_basket and (
                jaw_open or jaw_ctrl_m > t.close_cmd_m or gap < t.hold_min_gap_m * 0.5
            )
            release_detected = jaw_open or releasing_over_basket
            if pad_forces is not None:
                # Measured contact overrides the width heuristic; never abort a held fruit.
                release_detected = max(pad_forces) < .12 and jaw_ctrl_m > t.close_cmd_m
                if max(pad_forces) >= .12:
                    self._release_wait = 0
            if release_detected:
                # A near-floor release can take one sensor frame to register on the scale.
                if (over_basket and basket_support_n is not None and basket_support_n < .15
                        and release_clearance_m is not None and release_clearance_m <= .010
                        and self._release_wait < 2):
                    self._release_wait += 1
                    return None
                self.released = True
                self._released_over_basket = over_basket
                self.released_in_basket = over_basket and (basket_support_n is None or basket_support_n >= .15)
                self._emit('RELEASE', in_basket=self.released_in_basket, jaw_qpos_m=round(float(jaw_qpos_m), 5),
                           tcp_xyz=[round(float(v), 5) for v in tcp_xyz], over_basket=over_basket,
                           awaiting_basket_load=self.awaiting_basket_load,
                           release_clearance_m=release_clearance_m)
                return None

            # Outside basket release zone: check if fruit genuinely slipped out in transit.
            collapsed = (jaw_qpos_m <= t.empty_jaw_max_m) or (gap < t.hold_min_gap_m * 0.5 and jaw_qpos_m < t.hold_min_jaw_m)
            if pad_forces is not None:
                collapsed = max(pad_forces) < .12
            if collapsed:
                self._empty_streak += 1
                if self._empty_streak >= t.hold_lost_steps:
                    self.hold_lost = True
                    self._emit('HOLD_LOST', jaw_qpos_m=round(float(jaw_qpos_m), 5), jaw_gap_m=round(float(gap), 5))
                    return 'hold_lost'
            else:
                self._empty_streak = 0
        return None

    def confirm_placement(self, evidence: dict):
        self.released = self.released_in_basket = True
        self._emit('RELEASE', in_basket=True, **evidence)

    def lose_protected_grip(self, jaw_qpos_m: float, evidence: dict):
        self.hold_lost = True
        self._emit('HOLD_LOST', source='bilateral_tactile', jaw_qpos_m=round(jaw_qpos_m, 5), **evidence)

    def block_placement(self, reason: str, evidence: dict):
        self._emit('PLACEMENT_BLOCKED', reason=reason, **evidence)

    def finalize(self, *, timed_out: bool = False) -> list[dict]:
        """Finalize end-of-cycle events (HOLD_FAILED / SKILL_TIMEOUT) and return full list."""
        if not self.vetoed and not self.hold_confirmed and self.close_initiated:
            self._emit('HOLD_FAILED', reason='gripper_width_below_hold_band')
        if timed_out:
            self._emit('SKILL_TIMEOUT')
        return list(self.events)


def calibrate_from_prepared(prepared_dir: Path, *, limit: int = 200) -> dict:
    """Inspect prepared S demonstration trajectories to report empirical N-11 jaw bands."""
    prepared = Path(prepared_dir)
    files = sorted(prepared.glob('S*.motion.npy'))[:limit]
    if not files:
        raise FileNotFoundError(f'No S*.motion.npy files found under {prepared}')
    hold_jaws, hold_gaps, open_jaws = [], [], []
    for path in files:
        motion = np.load(path, allow_pickle=False)
        s_jaw = (motion[:, 0, 7] + 1.0) * 0.5 * OPEN_M
        a_jaw = (motion[:, 1, 7] + 1.0) * 0.5 * OPEN_M
        closed = a_jaw <= 0.025
        opened = a_jaw >= 0.035
        if closed.any():
            hold_jaws.append(s_jaw[closed])
            hold_gaps.append(s_jaw[closed] - a_jaw[closed])
        if opened.any():
            open_jaws.append(s_jaw[opened])
    hj = np.concatenate(hold_jaws)
    hg = np.concatenate(hold_gaps)
    oj = np.concatenate(open_jaws)
    return dict(
        episodes=len(files),
        hold_jaw_m_quantiles={k: round(float(v), 5) for k, v in zip(('p01', 'p05', 'p50', 'p95', 'p99'),
                                                                    np.quantile(hj, [0.01, 0.05, 0.5, 0.95, 0.99]))},
        hold_gap_m_quantiles={k: round(float(v), 5) for k, v in zip(('p01', 'p05', 'p50', 'p95', 'p99'),
                                                                    np.quantile(hg, [0.01, 0.05, 0.5, 0.95, 0.99]))},
        open_jaw_m_quantiles={k: round(float(v), 5) for k, v in zip(('p01', 'p05', 'p50', 'p95', 'p99'),
                                                                    np.quantile(oj, [0.01, 0.05, 0.5, 0.95, 0.99]))},
        recommended=asdict(ReceiptThresholds(
            hold_min_jaw_m=round(max(0.019, float(np.quantile(hj, 0.005)) - 0.001), 5),
            hold_min_gap_m=round(max(0.002, float(np.quantile(hg, 0.005)) - 0.001), 5),
        )),
    )
