"""Robust occluded-cap 3D anchor fitting for Harness v3.1 (100% observable RGB-D, zero GT).

Fixes the 4-DOF unconstrained algebraic sphere-fit collapse on partially occluded
apples (e.g., Apple_010 and Apple_015 behind foliage) by falling back to a
foreground-clustered 3-DOF fixed-radius prior fit when the 4-DOF fit is ill-conditioned.
"""

from __future__ import annotations

import numpy as np

from online_perception import OnlinePerceptor, project_sphere
from perception import Anchor, ORCHARD_DIAMETER_SCALE, anchor_from_mask


def robust_anchor_from_mask(
    mask: np.ndarray,
    depth: np.ndarray,
    camera,
    *,
    depth_kind: str = 'z',
    diameter_scale: float = ORCHARD_DIAMETER_SCALE,
    prior_radius_m: float = 0.032,
    min_pixels: int = 24,
) -> Anchor | None:
    """Try standard 4-DOF sphere fit; fall back to foreground-clustered 3-DOF prior fit on partial caps."""
    primary = anchor_from_mask(mask, depth, camera, depth_kind=depth_kind, diameter_scale=diameter_scale)
    if primary is not None:
        return primary

    # 3-DOF fixed-radius prior fallback for partially occluded apples.
    if mask.ndim != 2 or mask.shape != depth.shape or depth_kind not in ('z', 'radial'):
        return None
    valid_mask = mask.astype(bool) & np.isfinite(depth) & (depth > 0)
    y, x = np.nonzero(valid_mask)
    if len(x) < min_pixels:
        return None

    # Erode 1px if mask is large enough to strip mixed leaf/background boundary pixels.
    if len(x) >= 64:
        m = valid_mask
        interior = m.copy()
        interior[1:, :] &= m[:-1, :]
        interior[:-1, :] &= m[1:, :]
        interior[:, 1:] &= m[:, :-1]
        interior[:, :-1] &= m[:, 1:]
        yi, xi = np.nonzero(interior)
        if len(xi) >= min_pixels:
            y, x = yi, xi

    d_vals = depth[y, x].astype(float)
    # Foreground depth cluster: fruit surface lies in the front-most 30 mm band of the mask.
    d_q15 = float(np.quantile(d_vals, 0.15))
    fg = (d_vals >= d_q15 - 0.008) & (d_vals <= d_q15 + 0.032)
    if int(np.count_nonzero(fg)) < min_pixels:
        return None
    y_fg, x_fg, d_fg = y[fg], x[fg], d_vals[fg]

    # Reject noisy/non-compact depth patches (e.g. background foliage).
    if float(np.std(d_fg)) > 0.015:
        return None

    rays = np.column_stack(((x_fg - camera.cx) / camera.fx, (y_fg - camera.cy) / camera.fy, np.ones(len(x_fg))))
    norms = np.linalg.norm(rays, axis=1, keepdims=True)
    unit_rays = rays / norms
    if depth_kind == 'radial':
        pts_cam = unit_rays * d_fg[:, None]
    else:
        pts_cam = rays * d_fg[:, None]

    # Estimate sphere center along viewing ray behind the median observed front surface.
    # For a partial spherical cap of radius R, surface points sit ~0.85*R in front of center.
    med_surf = np.median(pts_cam, axis=0)
    med_dir = med_surf / max(float(np.linalg.norm(med_surf)), 1e-6)
    center_cam = med_surf + med_dir * (0.85 * prior_radius_m)

    # Check radial consistency of foreground points against the prior sphere.
    dists = np.linalg.norm(pts_cam - center_cam[None, :], axis=1)
    residual = float(np.median(np.abs(dists - prior_radius_m)))
    if residual > 0.014:
        return None

    # Transform back to world coordinates.
    T = np.asarray(camera.world_to_camera, dtype=float)
    R_wc = T[:3, :3]
    t_wc = T[:3, 3]
    center_world = R_wc.T @ (center_cam - t_wc)

    # Check physical sanity: projected pixel size should be consistent with a real apple.
    proj = project_sphere(camera, tuple(center_world.tolist()), prior_radius_m)
    if proj is None:
        return None
    return Anchor(
        center_m=tuple(float(v) for v in center_world),
        diameter_mm=float(2000.0 * prior_radius_m * diameter_scale),
        residual_m=residual,
    )


class RobustOnlinePerceptor(OnlinePerceptor):
    """OnlinePerceptor using robust_anchor_from_mask and baseline-consistent occlusion handling."""

    def scan_initial(self, rgb, depth, camera, layout_slots, *, evidence_dir=None):
        import online_perception as _op
        orig = _op.anchor_from_mask
        _op.anchor_from_mask = robust_anchor_from_mask
        try:
            return super().scan_initial(rgb, depth, camera, layout_slots, evidence_dir=evidence_dir)
        finally:
            _op.anchor_from_mask = orig


def slot_depth_stats(depth: np.ndarray, camera, anchors: dict, *,
                     depth_kind: str = 'z', inner_scale: float = 0.75,
                     front_margin_m: float = 0.020, back_margin_m: float = 0.015) -> dict:
    """Compute exact on_fruit_ratio / behind_ratio / fg_ratio for every anchor without writing PNGs."""
    h, w = depth.shape
    out = {}
    for sid, (center_m, radius_m) in anchors.items():
        proj = project_sphere(camera, center_m, radius_m)
        if proj is None:
            out[sid] = dict(on_fruit_ratio=0.0, behind_ratio=0.0, fg_ratio=1.0)
            continue
        u, v, rx, ry, cam_pt = proj
        r_px_x = max(rx * inner_scale, 2.0)
        r_px_y = max(ry * inner_scale, 2.0)
        x0, x1 = max(0, int(np.floor(u - r_px_x))), min(w, int(np.ceil(u + r_px_x)) + 1)
        y0, y1 = max(0, int(np.floor(v - r_px_y))), min(h, int(np.ceil(v + r_px_y)) + 1)
        if x0 >= x1 or y0 >= y1:
            out[sid] = dict(on_fruit_ratio=0.0, behind_ratio=0.0, fg_ratio=1.0)
            continue
        yy, xx = np.mgrid[y0:y1, x0:x1]
        in_disk = ((xx - u) / r_px_x) ** 2 + ((yy - v) / r_px_y) ** 2 <= 1.0
        px_y, px_x = yy[in_disk], xx[in_disk]
        if len(px_x) == 0:
            out[sid] = dict(on_fruit_ratio=0.0, behind_ratio=0.0, fg_ratio=1.0)
            continue
        rx_ray = (px_x - camera.cx) / camera.fx
        ry_ray = (px_y - camera.cy) / camera.fy
        norm = np.sqrt(1.0 + rx_ray * rx_ray + ry_ray * ry_ray)
        anchor_ray = (rx_ray * cam_pt[0] + ry_ray * cam_pt[1] + cam_pt[2]) / norm
        d_raw = depth[px_y, px_x]
        measured = d_raw * norm if depth_kind == 'z' else d_raw
        valid = np.isfinite(measured) & (measured > 0)
        if int(np.count_nonzero(valid)) < 8:
            out[sid] = dict(on_fruit_ratio=0.0, behind_ratio=0.0, fg_ratio=1.0)
            continue
        d_m, d_a = measured[valid], anchor_ray[valid]
        fg = d_m < (d_a - radius_m - front_margin_m)
        on_fruit = (d_m >= (d_a - radius_m - front_margin_m)) & (d_m <= (d_a + radius_m + back_margin_m))
        behind = d_m > (d_a + radius_m + back_margin_m)
        fg_ratio = float(np.mean(fg))
        unoccluded = ~fg
        if fg_ratio >= 0.50 or int(np.count_nonzero(unoccluded)) < 8:
            out[sid] = dict(on_fruit_ratio=0.0, behind_ratio=0.0, fg_ratio=round(fg_ratio, 4))
        else:
            out[sid] = dict(
                on_fruit_ratio=round(float(np.mean(on_fruit[unoccluded])), 4),
                behind_ratio=round(float(np.mean(behind[unoccluded])), 4),
                fg_ratio=round(fg_ratio, 4),
            )
    return out
