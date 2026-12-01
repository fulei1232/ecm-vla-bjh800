"""Shared non-target isolation for training images and live RGB-D frames."""

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class Camera:
    fx: float
    fy: float
    cx: float
    cy: float
    world_to_camera: np.ndarray


@dataclass(frozen=True)
class Slot:
    center_m: tuple[float, float, float]
    radius_m: float
    stem_tip_m: tuple[float, float, float] | None = None


def isolate(rgb, depth, camera, non_targets, *, depth_kind, arm_mask=None,
            fill_mode='local', green=(42, 92, 38)):
    """Return processed uint8 RGB and per-pixel erase opacity. Lengths are in metres."""
    if rgb.dtype != np.uint8 or rgb.ndim != 3 or rgb.shape[2] != 3 or depth.shape != rgb.shape[:2]:
        raise ValueError('Expected registered uint8 RGB and depth with matching resolution')
    if depth_kind not in ('z', 'radial') or fill_mode not in ('local', 'fixed'):
        raise ValueError('Unknown depth convention or fill mode')
    transform = np.asarray(camera.world_to_camera, dtype=float)
    optics = np.array([camera.fx, camera.fy, camera.cx, camera.cy])
    if transform.shape != (4, 4) or not np.isfinite(transform).all():
        raise ValueError('Expected a finite 4×4 world-to-camera transform')
    if not np.isfinite(optics).all() or min(optics[:2]) <= 0:
        raise ValueError('Expected positive focal lengths and finite intrinsics')
    if arm_mask is not None and arm_mask.shape != depth.shape:
        raise ValueError('Arm mask and depth must have the same shape')
    green = np.asarray(green)
    if green.shape != (3,) or not np.isfinite(green).all() or not np.all((0 <= green) & (green <= 255)):
        raise ValueError('Expected one RGB fill color in [0, 255]')

    output = rgb.copy()
    opacity = np.zeros(depth.shape, dtype=np.float32)
    blocked = np.zeros(depth.shape, dtype=bool)
    projections = []
    height, width = depth.shape
    focal = np.array([camera.fx, camera.fy])
    principal = np.array([camera.cx, camera.cy])
    for slot in non_targets:
        center = np.asarray(slot.center_m, dtype=float)
        radius = float(slot.radius_m)
        if center.shape != (3,) or not np.isfinite(center).all() or not np.isfinite(radius) or radius <= 0:
            raise ValueError('Expected a finite slot center and positive radius')
        point = transform[:3, :3] @ center + transform[:3, 3]
        z = point[2]
        if z <= radius:
            continue
        pixel = point[:2] / z * focal + principal
        radii = 1.15 * radius * focal / np.sqrt(z * z - radius * radius)
        tip = pixel
        if slot.stem_tip_m is not None:
            stem = np.asarray(slot.stem_tip_m, dtype=float)
            if stem.shape != (3,) or not np.isfinite(stem).all():
                raise ValueError('Expected a finite stem endpoint')
            stem = transform[:3, :3] @ stem + transform[:3, 3]
            if stem[2] > radius:
                tip = stem[:2] / stem[2] * focal + principal
        lo = np.maximum(0, np.floor(np.minimum(pixel, tip) - 1.6 * radii)).astype(int)
        hi = np.minimum([width, height], np.ceil(np.maximum(pixel, tip) + 1.6 * radii) + 1).astype(int)
        if np.any(lo >= hi):
            continue
        patch = np.s_[lo[1]:hi[1], lo[0]:hi[0]]
        yy, xx = np.ogrid[lo[1]:hi[1], lo[0]:hi[0]]
        x = (xx - pixel[0]) / radii[0]
        y = (yy - pixel[1]) / radii[1]
        step = (tip - pixel) / radii
        if length := np.dot(step, step):
            fraction = np.clip((x * step[0] + y * step[1]) / length, 0, 1)
            x, y = x - fraction * step[0], y - fraction * step[1]
        disk_dist = np.hypot(x, y)
        blocked[patch] |= disk_dist <= 1
        projections.append((z, patch, xx, yy, point, radius, radii.min(), disk_dist))

    if arm_mask is not None:
        blocked |= arm_mask.astype(bool)
    # Composite from far to near and sample colors only from the unmodified frame.
    for _, patch, xx, yy, point, radius, pixel_radius, disk in sorted(
            projections, key=lambda projection: projection[0], reverse=True):
        rx, ry = (xx - camera.cx) / camera.fx, (yy - camera.cy) / camera.fy
        norm = np.sqrt(1 + rx * rx + ry * ry)
        anchor_ray_distance = (rx * point[0] + ry * point[1] + point[2]) / norm
        measured = depth[patch] * norm if depth_kind == 'z' else depth[patch]
        valid_depth = np.isfinite(measured) & (measured > 0)
        foreground = valid_depth & (measured < anchor_ray_distance - radius - 0.015)
        alpha = np.clip((1 - disk) * pixel_radius / 2, 0, 1)
        alpha[foreground] = 0
        if arm_mask is not None:
            alpha[arm_mask[patch].astype(bool)] = 0
        ring = (disk > 1) & (disk <= 1.6) & ~blocked[patch]
        color = np.median(rgb[patch][ring], axis=0) if fill_mode == 'local' and np.any(ring) else green
        alpha = alpha[..., None]
        output[patch] = np.rint(output[patch] * (1 - alpha) + color * alpha).astype(np.uint8)
        opacity[patch] += (1 - opacity[patch]) * alpha[..., 0]
    return output, opacity
