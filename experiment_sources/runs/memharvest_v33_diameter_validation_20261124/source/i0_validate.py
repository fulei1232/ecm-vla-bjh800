"""Render MemHarvest I0 validation scenes and score isolation with SAM3 anchors."""

import argparse
import json
from collections import defaultdict
from pathlib import Path
from time import perf_counter

import numpy as np

from harness.isolate import Camera, Slot, isolate
from perception import ORCHARD_DIAMETER_SCALE, anchor_from_mask, associate


METRICS = {'distractor_retained': 0.02, 'target_painted': 0.02, 'arm_painted': 0.01}
PADDINGS_MM = (0, 4)
DIAMETERS_MM = (50, 58, 62)
JITTER_M = 0.025
DEPTH_FALLBACK_RADIUS_M = max(DIAMETERS_MM) / 2000 + JITTER_M
STEM_EXTENSION_M = 0.012
ARM_LABEL = 255
FRAME_NAMES = ('rest', 'approach')


def capture(args):
    import mujoco as mj

    from layout_candidates import sample_positions
    from orchard import add_cameras, install_eg2, resize_fruit
    from scan import REST, add_basket

    layouts = json.loads(args.layouts.read_text())['layouts']
    layout = next(row for row in layouts if row['id'] == args.layout)
    slots = layout['slots']
    names = [slot['id'] for slot in slots]
    centers = np.array([slot['nominal_center_m'] for slot in slots])
    orchard = args.orchard
    apples = [fruit['id'] for fruit in json.loads((orchard / 'tree_manifest.json').read_text())['apples']]
    paths = json.loads((orchard / 'placement.json').read_text())['paths']
    free_ids = set(apples) - set(names)
    seeds = list(range(args.seed_start + args.layout - 1, args.seed_start + args.count, len(layouts)))
    args.frames.mkdir(exist_ok=True, parents=True)
    for variant in range(len(DIAMETERS_MM)):
        assigned = seeds[variant::len(DIAMETERS_MM)]
        if not assigned:
            continue
        diameters = [DIAMETERS_MM[(index + variant) % len(DIAMETERS_MM)] for index in range(len(slots))]
        spec = mj.MjSpec.from_file(str(orchard / 'scene.xml'))
        for name in sorted(free_ids):
            spec.delete(spec.equality(f'stem_{name}'))
            spec.delete(spec.body(name))
        for name, diameter in zip(names, diameters, strict=True):
            resize_fruit(spec, [name], diameter)
        install_eg2(spec, args.eg2)
        add_cameras(spec)
        add_basket(spec)
        model = spec.compile()
        # Multisampling blends adjacent encoded geom IDs at segmentation boundaries.
        model.vis.quality.offsamples = 0
        data = mj.MjData(model)
        camera_id = model.camera('environment_rgbd').id
        arm = [model.joint(f'joint_{i}').qposadr.item() for i in range(1, 8)]
        jaws = [model.joint(f'jaw_{side}').qposadr.item() for side in ('left', 'right')]
        fruit_qpos = np.array([model.joint(f'{name}_free').qposadr.item() for name in names])[:, None] + np.arange(3)
        fruit_contacts = [model.geom(f'{name}_contact').id for name in names]
        leaf_ids = {g for g in range(model.ngeom) if model.geom(g).name.startswith('Leaf_')}
        fruit_groups = [[model.geom(f'visual_{item}').id for item in (name, f'Stem_{name[-3:]}', f'Calyx_{name[-3:]}')]
                        for name in names]
        original_groups = model.geom_group.copy()
        geom_labels = np.zeros(model.ngeom, dtype=np.uint8)
        for index, fruit in enumerate(fruit_groups):
            geom_labels[fruit[0]] = index + 1
        arm_prefixes = ('visual_base_link', 'visual_link_', 'gripper_', 'finger_', 'pad_')
        for g in range(model.ngeom):
            if model.geom(g).name.startswith(arm_prefixes):
                geom_labels[g] = ARM_LABEL
        options = mj.MjvOption()
        options.geomgroup[5] = 0
        width, height = 640, 480
        focal = height / (2 * np.tan(np.deg2rad(model.cam_fovy[camera_id]) / 2))
        with mj.Renderer(model, height=height, width=width) as renderer:
            for seed in assigned:
                path = args.frames / f'{seed}.npz'
                if path.is_file():
                    continue
                rng = np.random.default_rng(seed)
                target = int(rng.integers(len(names)))
                present = rng.random(len(names)) < 0.70
                present[target] = True
                active_contacts = {g for g, active in zip(fruit_contacts, present, strict=True) if active}
                excluded = leaf_ids | (set(fruit_contacts) - active_contacts)
                model.geom_group[:] = original_groups
                for group, active in zip(fruit_groups, present, strict=True):
                    if not active:
                        model.geom_group[group] = 5
                mj.mj_resetData(model, data)
                data.qpos[arm] = REST
                data.qpos[jaws] = 0.04
                for attempt in range(1, 65):
                    positions = sample_positions(centers, JITTER_M, rng)
                    active_positions = positions[present]
                    delta = active_positions[:, None, :] - active_positions[None, :, :]
                    if np.any(np.linalg.norm(delta, axis=2)[np.triu_indices(len(active_positions), k=1)] < 0.10):
                        continue
                    data.qpos[fruit_qpos] = positions
                    mj.mj_kinematics(model, data)
                    mj.mj_comPos(model, data)
                    mj.mj_collision(model, data)
                    if not any(c.dist < -0.0005 and (pair := set(c.geom)) & active_contacts and not pair & excluded
                               for c in data.contact[:data.ncon]):
                        break
                else:
                    raise RuntimeError(f'No non-overlapping fruit placement for seed {seed}')

                poses = np.array(paths[names[target]]['q_approach_rad'])
                segment = int(rng.integers(1, len(poses) - 1))
                fraction = float(rng.uniform(0.05, 0.95))
                approach = poses[segment] + fraction * (poses[segment + 1] - poses[segment])
                lighting = rng.choice(('normal', 'dim', 'gray'), p=(0.8, 0.1, 0.1)).item()
                rgb, depth, labels = [], [], []
                transform = np.eye(4)
                for frame_index, arm_pose in enumerate((REST, approach)):
                    data.qpos[arm] = arm_pose
                    mj.mj_forward(model, data)
                    if frame_index == 0:
                        transform[:3, :3] = np.diag([1, -1, -1]) @ data.cam_xmat[camera_id].reshape(3, 3).T
                        transform[:3, 3] = -transform[:3, :3] @ data.cam_xpos[camera_id]
                    renderer.update_scene(data, camera=camera_id, scene_option=options)
                    color = renderer.render()
                    if frame_index == 1 and lighting != 'normal':
                        color = (color * 0.55).astype(np.uint8) if lighting == 'dim' else np.repeat(
                            np.rint(color @ np.array([0.2126, 0.7152, 0.0722])).astype(np.uint8)[..., None], 3, axis=2)
                    rgb.append(color)
                    renderer.enable_depth_rendering()
                    depth.append(renderer.render())
                    renderer.disable_depth_rendering()
                    renderer.enable_segmentation_rendering()
                    seg = renderer.render()
                    renderer.disable_segmentation_rendering()
                    is_geom = seg[..., 1] == mj.mjtObj.mjOBJ_GEOM
                    label = np.zeros((height, width), dtype=np.uint8)
                    label[is_geom] = geom_labels[seg[..., 0][is_geom]]
                    for other, active in enumerate(present, start=1):
                        if not active and np.any(label == other):
                            raise RuntimeError(f'Hidden fruit rendered in seed {seed}')
                    labels.append(label)
                if not all(np.isfinite(image).all() for image in depth):
                    raise RuntimeError(f'Non-finite rendered depth in seed {seed}')
                meta = dict(seed=seed, layout=args.layout, target=target, slots=slots, diameter_mm=diameters,
                            present=present.tolist(), center_m=positions.tolist(), jitter_attempts=attempt,
                            approach_segment=segment, approach_fraction=fraction, lighting=lighting)
                temporary = path.with_suffix('.part')
                with temporary.open('wb') as handle:
                    np.savez_compressed(handle, rgb=rgb, depth=depth, labels=labels, transform=transform,
                                        focal=focal, meta=json.dumps(meta))
                temporary.replace(path)
        print(f'layout={args.layout} size_variant={variant} scenes={len(assigned)}', flush=True)


def pixel_counts(rgb, depth, labels, camera, slots, target, association, padding_mm):
    # The labels below are only used for scoring; the projector receives RGB-D and observed anchors.
    non_targets = []
    for index, slot in enumerate(slots):
        if index == target:
            continue
        anchor = association.get(slot['id'])
        if anchor is None:
            center, radius = slot['nominal_center_m'], DEPTH_FALLBACK_RADIUS_M
        else:
            center, radius = anchor.center_m, anchor.diameter_mm / 2000 + padding_mm / 1000
        stem = (center[0], center[1], center[2] + STEM_EXTENSION_M)
        non_targets.append(Slot(tuple(center), radius, stem))
    _, opacity = isolate(rgb, depth, camera, non_targets, depth_kind='z')
    target_pixels = labels == target + 1
    distractor_pixels = (labels > 0) & (labels <= len(slots)) & ~target_pixels
    arm_pixels = labels == ARM_LABEL
    return [[int((mask & error).sum()), int(mask.sum())]
            for mask, error in ((distractor_pixels, opacity < 0.99),
                                (target_pixels, opacity > 0), (arm_pixels, opacity > 0))]


def evaluate(args):
    import torch
    from PIL import Image
    from sam3.model.sam3_image_processor import Sam3Processor
    from sam3.model_builder import build_sam3_image_model

    expected = set(range(args.seed_start, args.seed_start + args.count))
    paths = {int(path.stem): path for path in args.frames.glob('*.npz')}
    if expected != paths.keys():
        raise ValueError(f'Capture set incomplete or contains extra scenes: {len(paths)}/{len(expected)}')
    initial = perf_counter()
    model = build_sam3_image_model(checkpoint_path=str(args.weights), load_from_HF=False)
    processor = Sam3Processor(model, confidence_threshold=0.5)
    aggregates = defaultdict(lambda: np.zeros((3, 2), dtype=np.int64))
    anchor_errors_mm = []
    diameter_errors_mm = []
    baseline_diameter_errors_mm = []
    expected_anchors = assigned_anchors = false_anchors = overlap = invisible_targets = 0
    dims = set()
    with (args.out / 'per-scene.jsonl').open('x') as records:
        for i, seed in enumerate(sorted(expected), start=1):
            with np.load(paths[seed], allow_pickle=False) as frame:
                rgb, depth, labels = (frame[key] for key in ('rgb', 'depth', 'labels'))
                meta = json.loads(frame['meta'].item())
                h, w = depth.shape[-2:]
                focal = frame['focal'].item()
                camera = Camera(focal, focal, (w - 1) / 2, (h - 1) / 2, frame['transform'])
            if meta['seed'] != seed:
                raise ValueError(f'Seed metadata mismatch for {paths[seed]}')
            dims.add((w, h))
            slots = meta['slots']
            with torch.inference_mode(), torch.autocast('cuda', dtype=torch.bfloat16):
                state = processor.set_image(Image.fromarray(rgb[0]))
                state = processor.set_text_prompt('apple', state)
                masks = state['masks'].squeeze(1).cpu().numpy()
            anchors = [anchor for mask in masks if (anchor := anchor_from_mask(
                mask, depth[0], camera, diameter_scale=ORCHARD_DIAMETER_SCALE)) is not None]
            association = associate(anchors, {slot['id']: slot['nominal_center_m'] for slot in slots})
            paired_diameters = []
            for j, slot in enumerate(slots):
                expected_anchors += int(meta['present'][j])
                anchor = association.get(slot['id'])
                if anchor is None:
                    continue
                if meta['present'][j]:
                    assigned_anchors += 1
                    anchor_errors_mm.append(float(np.linalg.norm(anchor.center_m - np.array(meta['center_m'][j])) * 1000))
                    truth = meta['diameter_mm'][j]
                    raw = anchor.diameter_mm / ORCHARD_DIAMETER_SCALE
                    baseline_diameter_errors_mm.append(abs(raw - truth))
                    diameter_errors_mm.append(abs(anchor.diameter_mm - truth))
                    paired_diameters.append(dict(slot=slot['id'], reference_mm=truth, raw_mm=raw,
                                                 calibrated_mm=anchor.diameter_mm))
                else:
                    false_anchors += 1
            overlap_px = int(((labels[0] > 0) & (labels[0] <= len(slots)) & (labels[1] == ARM_LABEL)).sum())
            overlap += int(overlap_px > 0)
            invisible_targets += int(not np.any(labels[1] == meta['target'] + 1))
            frame_results = {}
            for j, frame_name in enumerate(FRAME_NAMES):
                frame_results[frame_name] = {}
                for padding in PADDINGS_MM:
                    pixels = pixel_counts(rgb[j], depth[j], labels[j], camera, slots, meta['target'], association, padding)
                    frame_results[frame_name][str(padding)] = pixels
                    for group in ('all', frame_name, f"layout-{meta['layout']}"):
                        aggregates[(padding, group)] += pixels
                    if frame_name == 'approach':
                        aggregates[(padding, f"approach-{meta['lighting']}")] += pixels
                        if overlap_px > 0:
                            aggregates[(padding, 'approach-arm-over-fruit')] += pixels
            record = dict(seed=seed, layout=meta['layout'], target=slots[meta['target']]['id'],
                          lighting=meta['lighting'], arm_over_rest_fruit_pixels=overlap_px,
                          present=meta['present'], associated_slots=sorted(association), pixel_counts=frame_results,
                          paired_diameters=paired_diameters)
            records.write(json.dumps(record) + '\n')
            if i % 20 == 0 or i == len(expected):
                print(f'scored {i}/{len(expected)} scenes ({perf_counter() - initial:.1f}s)', flush=True)

    def summarize(counts):
        summary = {}
        for (name, limit), (bad, eligible) in zip(METRICS.items(), counts, strict=True):
            proportion = float(bad / eligible) if eligible else None
            summary[name] = dict(bad_pixels=int(bad), eligible_pixels=int(eligible), ratio=proportion, limit=limit,
                                 pass_threshold=proportion <= limit if proportion is not None else None)
        return summary

    groups = sorted({group for _, group in aggregates})
    metrics = {str(padding): {group: summarize(aggregates[(padding, group)]) for group in groups}
               for padding in PADDINGS_MM}
    before = metrics[str(PADDINGS_MM[0])]['all']
    result = dict(stage='I0', scenes=len(expected), frames=2 * len(expected), resolution=sorted(dims),
                  seed_start=min(expected), seed_end=max(expected), mode='MuJoCo rest and approach snapshots',
                  gpu=torch.cuda.get_device_name(), primary_radius_padding_mm=PADDINGS_MM[0],
                  approach_frames_arm_over_fruit=overlap, approach_frames_target_fully_occluded=invisible_targets,
                  expected_anchors=expected_anchors, assigned_present_anchors=assigned_anchors,
                  assigned_absent_anchors=false_anchors,
                  center_p95_mm=float(np.percentile(anchor_errors_mm, 95)) if anchor_errors_mm else None,
                  diameter_scale=ORCHARD_DIAMETER_SCALE,
                  diameter_observations=len(diameter_errors_mm),
                  baseline_diameter_p95_mm=float(np.percentile(baseline_diameter_errors_mm, 95))
                  if baseline_diameter_errors_mm else None,
                  diameter_p95_mm=float(np.percentile(diameter_errors_mm, 95)) if diameter_errors_mm else None,
                  metrics=metrics, primary_pass=all(item['pass_threshold'] is True for item in before.values()),
                  evaluation_seconds=perf_counter() - initial)
    with (args.out / 'summary.json').open('x') as output:
        json.dump(result, output, indent=2)
    print(json.dumps(before), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest='command', required=True)
    capture_parser = commands.add_parser('capture')
    for option in ('orchard', 'eg2', 'layouts', 'frames'):
        capture_parser.add_argument(f'--{option}', type=Path, required=True)
    capture_parser.add_argument('--layout', type=int, required=True)
    eval_parser = commands.add_parser('evaluate')
    for option in ('weights', 'frames', 'out'):
        eval_parser.add_argument(f'--{option}', type=Path, required=True)
    for subparser in (capture_parser, eval_parser):
        subparser.add_argument('--seed-start', type=int, required=True)
        subparser.add_argument('--count', type=int, required=True)
    args = parser.parse_args()
    (capture if args.command == 'capture' else evaluate)(args)


if __name__ == '__main__':
    main()
