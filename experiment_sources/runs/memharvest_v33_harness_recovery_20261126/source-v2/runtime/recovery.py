"""Observable progress, identity association and recovery contracts; no simulator state."""
from dataclasses import dataclass
import base64
from io import BytesIO

import numpy as np
from PIL import Image


@dataclass(frozen=True)
class RecoveryConfig:
    progress: bool = True
    refresh: bool = True
    detach: bool = True
    adaptive_chunks: bool = True
    diagnosis: bool = True
    cautious_memory: bool = True
    preclose_guard: bool = True
    # 10 Hz control: 12 s without meaningful progress, after at least 12 s.
    stall_steps: int = 120
    progress_m: float = .004
    near_target_m: float = .10
    near_execute_steps: int = 2
    max_diagnoses_per_attempt: int = 2
    anchor_update_m: float = .010
    radius_update_m: float = .003
    recovery_rest_streak: int = 10


class ProgressMonitor:
    def __init__(self, config):
        self.config = config
        self.phase = None
        self.best = float('inf')
        self.last_progress = 0

    def update(self, step, phase, remaining):
        if phase != self.phase:
            self.phase, self.best, self.last_progress = phase, remaining, step
        elif remaining < self.best - self.config.progress_m:
            self.best, self.last_progress = remaining, step
        return step >= self.config.stall_steps and step - self.last_progress >= self.config.stall_steps

    def defer(self, step):
        self.last_progress = step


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


def filter_anchor_update(previous, measured, config):
    """Keep small scan-to-scan fitting noise from changing the VLA masking geometry."""
    center, radius = previous
    new_center, new_radius = measured
    center_shift = float(np.linalg.norm(np.asarray(center) - new_center))
    radius_shift = abs(radius - new_radius)
    return (new_center if center_shift >= config.anchor_update_m else center,
            new_radius if radius_shift >= config.radius_update_m else radius)


def occupancy_consensus(observations, *, matched_ids=(), segmentation_ok=True):
    keys = set().union(*(o['occupancy'] for o in observations))
    result = {}
    for sid in keys:
        states = [o['occupancy'].get(sid, 'uncertain') for o in observations]
        if sid in matched_ids:
            result[sid] = 'occupied'
        elif len(states) >= 3 and all(s == 'vacant' for s in states) and segmentation_ok:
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


def png_url(rgb):
    buf = BytesIO()
    Image.fromarray(rgb).save(buf, format='PNG')
    return 'data:image/png;base64,' + base64.b64encode(buf.getvalue()).decode('ascii')


def effective_recovery_action(answer, *, contact, retry_budget):
    """The VLM cannot grant motion permissions or override contact/budget guards."""
    action = answer.get('action', 'stop')
    if action not in ('continue', 'reobserve_retry', 'stop'):
        return 'stop'
    if action == 'reobserve_retry' and (contact or not retry_budget):
        return 'stop'
    return action
