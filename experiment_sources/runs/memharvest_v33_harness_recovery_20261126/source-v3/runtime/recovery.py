"""Observable progress, identity association and recovery contracts (v3); no simulator state."""
from dataclasses import dataclass
import base64
from io import BytesIO

import numpy as np
from PIL import Image


@dataclass(frozen=True)
class RecoveryConfig:
    progress: bool = True
    drift_back: bool = True
    refresh: bool = True
    detach: bool = True
    adaptive_chunks: bool = False
    diagnosis: bool = True
    telemetry_diagnosis: bool = True
    cautious_memory: bool = True
    preclose_guard: bool = True
    retry_diversification: bool = True
    # 10 Hz control: 12 s without meaningful progress, after at least 12 s.
    stall_steps: int = 120
    progress_m: float = .004
    # Drift-back early stop: after approaching within 250 mm, sustained >40 mm regression for 4 s.
    drift_margin_m: float = .080
    drift_steps: int = 60
    drift_min_approach_m: float = .25
    near_target_m: float = .10
    near_execute_steps: int = 2
    max_diagnoses_per_attempt: int = 2
    anchor_update_m: float = .010
    retry_anchor_update_m: float = .005
    radius_update_m: float = .003
    recovery_rest_streak: int = 10
    retry_smooth_alpha: float = .50
    isolation_mode: str = 'depth_aware'


class ProgressMonitor:
    def __init__(self, config):
        self.config = config
        self.phase = None
        self.best = float('inf')
        self.best_step = 0
        self.last_progress = 0
        self.drift_streak = 0
        self.trigger_reason = None

    def update(self, step, phase, remaining):
        if phase != self.phase:
            self.phase = phase
            self.best = remaining
            self.best_step = step
            self.last_progress = step
            self.drift_streak = 0
            self.trigger_reason = None
        elif remaining < self.best - self.config.progress_m:
            self.best = remaining
            self.best_step = step
            self.last_progress = step
            self.drift_streak = 0
            self.trigger_reason = None

        if (self.config.drift_back and phase == 'approach'
                and self.best < self.config.drift_min_approach_m
                and remaining > self.best + self.config.drift_margin_m):
            self.drift_streak += 1
        else:
            self.drift_streak = 0

        if self.config.drift_back and self.drift_streak >= self.config.drift_steps:
            self.trigger_reason = 'drift_back'
            return True
        if step >= self.config.stall_steps and step - self.last_progress >= self.config.stall_steps:
            self.trigger_reason = 'stagnation'
            return True
        return False

    def defer(self, step):
        self.last_progress = step
        self.drift_streak = 0
        self.trigger_reason = None


def associate_stable(previous, detected, *, max_distance=.045, ambiguity_margin=.012):
    """Mutual, unambiguous nearest match. Missing/ambiguous IDs are never reassigned."""
    matches = {}
    if not previous or not detected:
        return matches
    old_ids, new_ids = list(previous), list(detected)
    distance = np.linalg.norm(
        np.array([previous[k][0] for k in old_ids])[:, None] -
        np.array([detected[k][0] for k in new_ids])[None], axis=2)
    for i, old in enumerate(old_ids):
        ranked = np.argsort(distance[i])
        j = int(ranked[0])
        if distance[i, j] > max_distance or int(np.argmin(distance[:, j])) != i:
            continue
        alternatives = np.delete(distance[:, j], i)
        if (len(ranked) > 1 and distance[i, ranked[1]] - distance[i, j] < ambiguity_margin
                or len(alternatives) and alternatives.min() - distance[i, j] < ambiguity_margin):
            continue
        matches[old] = new_ids[j]
    return matches


def filter_anchor_update(previous, measured, config, *, is_retry=False):
    """Keep small scan-to-scan fitting noise from changing the VLA masking geometry."""
    center, radius = previous
    new_center, new_radius = measured
    center_shift = float(np.linalg.norm(np.asarray(center) - new_center))
    radius_shift = abs(radius - new_radius)
    threshold = (config.retry_anchor_update_m
                 if is_retry and getattr(config, 'retry_diversification', False)
                 else config.anchor_update_m)
    return (new_center if center_shift >= threshold else center,
            new_radius if radius_shift >= config.radius_update_m else radius)


def occupancy_consensus(observations, *, matched_ids=(), segmentation_ok=True, baseline_stats=None):
    keys = set().union(*(o['occupancy'] for o in observations))
    result = {}
    baseline_stats = baseline_stats or {}
    for sid in keys:
        states = [o['occupancy'].get(sid, 'uncertain') for o in observations]
        if sid in matched_ids:
            result[sid] = 'occupied'
            continue
        # Baseline-relative occlusion guard (Harness v3.1): if a slot was already partially
        # occluded at t=0 (init on_fruit_ratio < 0.45), do NOT declare it 'vacant' unless
        # on_fruit_ratio actually dropped sharply and behind_ratio rose significantly vs t=0.
        base = baseline_stats.get(sid)
        if base is not None and base.get('on_fruit_ratio', 1.0) < 0.45:
            init_on = float(base.get('on_fruit_ratio', 0.0))
            init_behind = float(base.get('behind_ratio', 0.0))
            post_ons = [float(o.get('evidence', {}).get(sid, {}).get('stats', {}).get('on_fruit_ratio', 0.0)) for o in observations]
            post_behinds = [float(o.get('evidence', {}).get(sid, {}).get('stats', {}).get('behind_ratio', 0.0)) for o in observations]
            mean_on = float(np.mean(post_ons)) if post_ons else 0.0
            mean_behind = float(np.mean(post_behinds)) if post_behinds else 0.0
            if init_on >= 0.08 and mean_on >= 0.60 * init_on:
                result[sid] = 'occupied'
                continue
            if not (mean_on < 0.35 * max(init_on, 1e-6) and mean_behind >= init_behind + 0.10):
                result[sid] = 'uncertain'
                continue
        if len(states) >= 3 and all(s == 'vacant' for s in states) and segmentation_ok:
            result[sid] = 'vacant'
        elif all(s == 'occupied' for s in states):
            result[sid] = 'occupied'
        else:
            result[sid] = 'uncertain'
    return result


class DetachWitness:
    """Require continuous tactile transport, wrist fruit evidence and a vacant origin.

    Contact positions are the tactile centroid, not simulator object coordinates.
    Ambiguous or occluded evidence remains unconfirmed.
    """
    def __init__(self, origin, radius):
        self.origin = np.asarray(origin, dtype=float)
        self.radius = radius
        self.contact_start = self.tcp_start = None
        self.streak = 0
        self.confirmed = False

    def update(self, tcp, contact, forces, *, origin_vacant, wrist_fruit):
        if self.confirmed:
            return False
        if contact is None or min(forces) < .25:
            self.streak = 0
            self.contact_start = self.tcp_start = None
            return False
        tcp, contact = np.asarray(tcp), np.asarray(contact)
        if self.contact_start is None:
            # Establish identity only at the original observed target.
            if np.linalg.norm(contact - self.origin) > self.radius + .025:
                return False
            self.contact_start, self.tcp_start = contact.copy(), tcp.copy()
        movement = contact - self.contact_start
        co_motion_error = np.linalg.norm(movement - (tcp - self.tcp_start))
        transported = np.linalg.norm(contact - self.origin) > max(.045, 1.5 * self.radius)
        evidence = transported and co_motion_error < .025 and origin_vacant and wrist_fruit
        self.streak = self.streak + 1 if evidence else 0
        if self.streak >= 2:
            self.confirmed = True
            return True
        return False


def classify_telemetry(phase, trigger, telemetry, *, contact, retry_budget):
    """Observable-only deterministic pre-classifier for failure attribution and VLM-free ablation."""
    best = telemetry.get('best_remaining')
    cur = telemetry.get('tcp_to_target_m')
    drift = (float(cur - best) if isinstance(cur, (int, float)) and isinstance(best, (int, float))
             and np.isfinite(cur) and np.isfinite(best) else 0.0)
    if contact:
        if phase == 'contact_without_detach':
            return dict(cause='contact_without_detach', action='stop',
                        note='Sustained tactile contact without verified detachment; stop safely without opening.',
                        source='telemetry')
        return dict(cause='stalled', action='stop',
                    note=f'Contact active during {phase} ({trigger}); fail-closed stop.',
                    source='telemetry')
    if trigger == 'drift_back':
        action = 'reobserve_retry' if retry_budget else 'stop'
        return dict(cause='stalled', action=action,
                    note=f'Approach reached {best*1000:.1f}mm then drifted back by {drift*1000:.1f}mm; '
                         f'{"reobserve and retry" if action == "reobserve_retry" else "stop (no retry budget)"}.',
                    source='telemetry')
    if trigger == 'veto':
        action = 'reobserve_retry' if retry_budget else 'stop'
        return dict(cause='target_lost', action=action,
                    note='Pre-close guard vetoed non-target grasp; reobserve target before retry.',
                    source='telemetry')
    if trigger == 'hold_lost':
        action = 'reobserve_retry' if retry_budget else 'stop'
        return dict(cause='slip', action=action,
                    note='Tactile hold lost before basket release; reobserve scene.',
                    source='telemetry')
    action = 'reobserve_retry' if retry_budget else 'stop'
    return dict(cause='stalled', action=action,
                note=f'No observable progress in {phase} ({trigger}); '
                     f'{"reobserve and retry" if action == "reobserve_retry" else "stop (no retry budget)"}.',
                source='telemetry')


def png_url(rgb):
    buf = BytesIO()
    Image.fromarray(rgb).save(buf, format='PNG')
    return 'data:image/png;base64,' + base64.b64encode(buf.getvalue()).decode('ascii')


def effective_recovery_action(answer, *, contact, retry_budget, telemetry_hint=None):
    """The VLM cannot grant motion permissions OR contradict tactile sensors (Harness v3.1)."""
    action = answer.get('action', 'stop')
    cause = answer.get('cause', 'uncertain')
    if action not in ('continue', 'reobserve_retry', 'stop'):
        return 'stop'
    # Guard 1 (Safety): VLM cannot open/retry while tactile contact is active or budget exhausted.
    if action == 'reobserve_retry' and (contact or not retry_budget):
        return 'stop'
    # Guard 2 (Anti-Hallucination): When tactile force is strictly zero (contact=False),
    # VLM cannot hallucinate contact_without_detach / wrong_fruit_contact to kill a valid retry.
    if (not contact and retry_budget
            and cause in ('contact_without_detach', 'wrong_fruit_contact')
            and action == 'stop'
            and telemetry_hint is not None
            and telemetry_hint.get('action') == 'reobserve_retry'):
        return 'reobserve_retry'
    return action


def target_proximity_veto(tcp_xyz, target_center, target_radius, *, margin_m: float = 0.070) -> bool:
    """Veto jaw closure if TCP is physically too far from the perceived target anchor."""
    if tcp_xyz is None or target_center is None:
        return False
    dist = float(np.linalg.norm(np.asarray(tcp_xyz, dtype=float) - np.asarray(target_center, dtype=float)))
    return dist > float(target_radius) + float(margin_m)
