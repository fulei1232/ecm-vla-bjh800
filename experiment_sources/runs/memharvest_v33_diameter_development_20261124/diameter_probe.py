"""Compare continuous RGB-D diameter estimators on the existing I0 development frames."""

import json
import sys
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from sam3.model.sam3_image_processor import Sam3Processor
from sam3.model_builder import build_sam3_image_model

from harness.isolate import Camera
from perception import anchor_from_mask, associate


def axis_ratio_estimate(points, up, ratio):
    stretched = points + (points @ up)[:, None] * up * (1 / ratio - 1)

    def solve(cloud):
        origin = cloud.mean(axis=0)
        relative = cloud - origin
        params, _, rank, _ = np.linalg.lstsq(np.column_stack((2 * relative, np.ones(len(cloud)))),
                                             np.square(relative).sum(axis=1), rcond=None)
        squared_radius = params[3] + params[:3] @ params[:3]
        if rank < 4 or not 0.016**2 < squared_radius < 0.050**2:
            return None
        return params[:3] + origin, np.sqrt(squared_radius)

    fitted = solve(stretched)
    if fitted is None:
        return None
    center, radius = fitted
    error = np.abs(np.linalg.norm(stretched - center, axis=1) - radius)
    inliers = error < max(0.003, np.median(error) * 3)
    if np.count_nonzero(inliers) < max(24, len(points) * 0.65):
        return None
    fitted = solve(stretched[inliers])
    if fitted is None:
        return None
    center, radius = fitted
    return [float(radius * 2000), float(np.median(np.abs(np.linalg.norm(stretched[inliers] - center, axis=1) - radius)) * 1000)]


def features(mask, depth, camera, anchor):
    row, col = np.nonzero(mask & np.isfinite(depth) & (depth > 0))
    cz = depth[row, col]
    center = (camera.world_to_camera @ np.r_[anchor.center_m, 1])[:3]
    ray_x = (col - camera.cx) / camera.fx
    ray_y = (row - camera.cy) / camera.fy
    points = np.column_stack((ray_x * cz, ray_y * cz, cz))
    points = points[np.abs(cz - np.median(cz)) < 0.08]
    span_lo = np.full(mask.shape[0], mask.shape[1], dtype=int)
    span_hi = np.full(mask.shape[0], -1, dtype=int)
    np.minimum.at(span_lo, row, col)
    np.maximum.at(span_hi, row, col)
    spans = span_hi - span_lo + 1
    scale = center[2] / (camera.fx * np.hypot(1, center[0] / center[2])) * 1000
    width_mm = np.percentile(spans[spans > 0], [75, 85, 90, 95, 100]) * scale
    estimates = {f'axis_{ratio:g}': axis_ratio_estimate(points, camera.world_to_camera[:3, 2], ratio)
                 for ratio in (0.72, 0.78, 0.84, 0.90, 0.96, 1.0, 1.06)}
    return dict(sphere=anchor.diameter_mm, width_mm=width_mm.tolist(), area_px=len(col),
                z_m=float(center[2]), elevation=float(camera.world_to_camera[2, 2]),
                residual_mm=anchor.residual_m * 1000, **estimates)


def main():
    run, weights, output = map(Path, sys.argv[1:])
    model = build_sam3_image_model(checkpoint_path=str(weights), load_from_HF=False)
    processor = Sam3Processor(model, confidence_threshold=0.5)
    inputs = sorted((run / 'frames').glob('*.npz'))
    with output.open('x') as results:
        for index, path in enumerate(inputs, start=1):
            with np.load(path, allow_pickle=False) as f:
                rgb, depth, focal = f['rgb'][0], f['depth'][0], f['focal'].item()
                meta = json.loads(f['meta'].item())
                h, w = depth.shape
                camera = Camera(focal, focal, (w - 1) / 2, (h - 1) / 2, f['transform'])
            with torch.inference_mode(), torch.autocast('cuda', dtype=torch.bfloat16):
                state = processor.set_image(Image.fromarray(rgb))
                state = processor.set_text_prompt('apple', state)
                masks = state['masks'].squeeze(1).cpu().numpy()
            anchors = []
            anchor_masks = {}
            for mask in masks:
                if anchor := anchor_from_mask(mask, depth, camera):
                    anchors.append(anchor)
                    anchor_masks[id(anchor)] = mask
            matched = associate(anchors, {s['id']: s['nominal_center_m'] for s in meta['slots']})
            for j, slot in enumerate(meta['slots']):
                anchor = matched.get(slot['id'])
                if anchor is not None and meta['present'][j]:
                    row = features(anchor_masks[id(anchor)], depth, camera, anchor)
                    row.update(seed=meta['seed'], layout=meta['layout'], slot=slot['id'], truth_mm=meta['diameter_mm'][j])
                    results.write(json.dumps(row) + '\n')
            if index % 50 == 0:
                print(f'{index}/{len(inputs)} scenes', flush=True)


if __name__ == '__main__':
    main()
