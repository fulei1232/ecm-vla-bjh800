"""Estimate one static fruit anchor from a registered detection mask and depth."""

from dataclasses import dataclass

import numpy as np


# Median true-to-fitted diameter ratio on the orchard camera's development split.
ORCHARD_DIAMETER_SCALE = 1.043


@dataclass(frozen=True)
class Anchor:
    center_m: tuple[float, float, float]
    diameter_mm: float
    residual_m: float


def anchor_from_mask(mask, depth, camera, *, depth_kind='z', diameter_scale=1.0):
    """Fit the observed surface and apply the camera profile's diameter calibration."""
    if mask.ndim != 2 or mask.shape != depth.shape or depth_kind not in ('z', 'radial'):
        raise ValueError('Expected a registered instance mask and z or radial depth')
    if not np.isfinite(diameter_scale) or diameter_scale <= 0:
        raise ValueError('Expected a positive finite diameter calibration scale')
    y, x = np.nonzero(mask & np.isfinite(depth) & (depth > 0))
    if len(x) < 24:
        return None
    step = max(1, len(x) // 2048)
    x, y = x[::step], y[::step]
    rays = np.column_stack(((x - camera.cx) / camera.fx, (y - camera.cy) / camera.fy, np.ones(len(x))))
    if depth_kind == 'radial':
        rays /= np.linalg.norm(rays, axis=1, keepdims=True)
    points = rays * depth[y, x, None]
    cutoff = 0.08
    points = points[np.abs(points[:, 2] - np.median(points[:, 2])) < cutoff]
    if len(points) < 24:
        return None

    def fit(cloud):
        origin = cloud.mean(axis=0)
        relative = cloud - origin
        squared = np.square(relative).sum(axis=1)
        params, _, rank, _ = np.linalg.lstsq(np.column_stack((2 * relative, np.ones(len(cloud)))), squared,
                                             rcond=None)
        if rank < 4:
            return None
        rad_sq = params[3] + np.dot(params[:3], params[:3])
        if not 0.018**2 < rad_sq < 0.045**2:
            return None
        return origin + params[:3], np.sqrt(rad_sq)

    fitted = fit(points)
    if fitted is None:
        return None
    center, radius = fitted
    residuals = np.abs(np.linalg.norm(points - center, axis=1) - radius)
    inliers = residuals < max(0.003, np.median(residuals) * 3)
    if np.count_nonzero(inliers) < max(24, len(points) * 0.65):
        return None
    fitted = fit(points[inliers])
    if fitted is None:
        return None
    center, radius = fitted
    residual = float(np.median(np.abs(np.linalg.norm(points[inliers] - center, axis=1) - radius)))
    if residual > 0.003:
        return None
    world = np.linalg.solve(camera.world_to_camera, np.r_[center, 1])[:3]
    return Anchor(tuple(map(float, world)), float(radius * 2000 * diameter_scale), residual)


def associate(anchors, nominal, max_distance_m=0.045):
    """Find a one-to-one assignment, maximizing covered slots before minimizing total distance."""
    if len(nominal) > 6:
        raise ValueError('Expected at most six slots for one layout')
    ids = sorted(nominal)
    assignments = {0: (0.0, ())}
    for index, anchor in enumerate(anchors):
        distances = [np.linalg.norm(np.asarray(anchor.center_m) - nominal[slot]) for slot in ids]
        updated = assignments.copy()
        for occupied, (cost, matched) in assignments.items():
            for index_slot, distance in enumerate(distances):
                bit = 1 << index_slot
                if bit & occupied or distance > max_distance_m:
                    continue
                mask = occupied | bit
                candidate = (cost + distance, (*matched, (ids[index_slot], index)))
                if mask not in updated or candidate < updated[mask]:
                    updated[mask] = candidate
        assignments = updated
    _, pairs = min(assignments.values(), key=lambda entry: (-len(entry[1]), *entry))
    return {slot: anchors[index] for slot, index in pairs}
