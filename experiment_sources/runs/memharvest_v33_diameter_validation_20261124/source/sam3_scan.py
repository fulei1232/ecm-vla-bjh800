"""Capture five candidate layouts and smoke-test SAM3 masks and RGB-D anchors."""

import argparse
import json
from pathlib import Path
from time import perf_counter

import numpy as np

from harness.isolate import Camera, Slot, isolate
from perception import ORCHARD_DIAMETER_SCALE, anchor_from_mask, associate


def capture(args):
    import mujoco as mj

    from orchard import add_cameras, install_eg2, resize_fruit
    from scan import REST, add_basket

    scene = args.orchard / 'scene.xml'
    apples = [fruit['id'] for fruit in json.loads((args.orchard / 'tree_manifest.json').read_text())['apples']]
    layouts = json.loads(args.layouts.read_text())['layouts']
    args.frames.mkdir(parents=True, exist_ok=True)
    width, height = 640, 480
    for layout in layouts:
        slots = layout['slots']
        active = {slot['id']: slot for slot in slots}
        spec = mj.MjSpec.from_file(str(scene))
        for fruit in apples:
            if fruit not in active:
                spec.delete(spec.equality(f'stem_{fruit}'))
                spec.delete(spec.body(fruit))
        for index, slot in enumerate(slots):
            slot['diameter_mm'] = (50, 58, 62)[(index + layout['id']) % 3]
            resize_fruit(spec, [slot['id']], slot['diameter_mm'])
        install_eg2(spec, args.eg2)
        add_basket(spec)
        add_cameras(spec)
        model = spec.compile()
        data = mj.MjData(model)
        camera_id = model.camera('environment_rgbd').id
        arm = [model.joint(f'joint_{i}').qposadr.item() for i in range(1, 8)]
        jaws = [model.joint(f'jaw_{side}').qposadr.item() for side in ('left', 'right')]
        data.qpos[arm] = REST
        data.qpos[jaws] = 0.04
        mj.mj_forward(model, data)
        transform = np.eye(4)
        transform[:3, :3] = np.diag([1, -1, -1]) @ data.cam_xmat[camera_id].reshape(3, 3).T
        transform[:3, 3] = -transform[:3, :3] @ data.cam_xpos[camera_id]
        focal = height / (2 * np.tan(np.deg2rad(model.cam_fovy[camera_id]) / 2))
        with mj.Renderer(model, height=height, width=width) as renderer:
            renderer.update_scene(data, camera=camera_id)
            rgb = renderer.render()
            renderer.enable_depth_rendering()
            depth = renderer.render()
            renderer.disable_depth_rendering()
            renderer.enable_segmentation_rendering()
            seg = renderer.render()
        masks = np.stack([(seg[..., 0] == model.geom(f"visual_{slot['id']}").id)
                          & (seg[..., 1] == mj.mjtObj.mjOBJ_GEOM) for slot in slots])
        arm_prefixes = ('visual_base_link', 'visual_link_', 'gripper_', 'finger_', 'pad_')
        arm_ids = [index for index in range(model.ngeom) if model.geom(index).name.startswith(arm_prefixes)]
        arm_mask = np.isin(seg[..., 0], arm_ids) & (seg[..., 1] == mj.mjtObj.mjOBJ_GEOM)
        path = args.frames / f"layout-{layout['id']}.npz"
        with path.open('xb') as handle:
            np.savez_compressed(handle, rgb=rgb, depth=depth, transform=transform, focal=focal,
                                truth_masks=masks, arm_mask=arm_mask, slots=np.array(json.dumps(slots)))
        print(path.name, [int(mask.sum()) for mask in masks], flush=True)


def evaluate(args):
    import torch
    from PIL import Image
    from sam3.model.sam3_image_processor import Sam3Processor
    from sam3.model_builder import build_sam3_image_model

    paths = sorted(args.frames.glob('layout-*.npz'))
    if len(paths) != 5:
        raise ValueError(f'Expected five layout captures, found {len(paths)}')
    started = perf_counter()
    model = build_sam3_image_model(checkpoint_path=str(args.weights), load_from_HF=False)
    processor = Sam3Processor(model, confidence_threshold=args.threshold)
    load_s = perf_counter() - started
    rows = []
    diameter_errors = []
    counts = np.zeros(3, dtype=np.int64)
    padding_options = (0, 4)
    errors = {padding: np.zeros(3, dtype=np.int64) for padding in padding_options}
    for path in paths:
        with np.load(path, allow_pickle=False) as frame:
            rgb, depth = frame['rgb'], frame['depth']
            reference = frame['truth_masks']
            arm_mask = frame['arm_mask']
            slots = json.loads(frame['slots'].item())
            h, w = depth.shape
            focal = frame['focal'].item()
            camera = Camera(focal, focal, (w - 1) / 2, (h - 1) / 2, frame['transform'])
        started = perf_counter()
        with torch.inference_mode(), torch.autocast('cuda', dtype=torch.bfloat16):
            state = processor.set_image(Image.fromarray(rgb))
            state = processor.set_text_prompt(args.prompt, state)
            masks = state['masks'].squeeze(1).cpu().numpy()
            scores = state['scores'].float().cpu().numpy()
        inference_s = perf_counter() - started
        anchors = [anchor for mask in masks if (anchor := anchor_from_mask(
            mask, depth, camera, diameter_scale=ORCHARD_DIAMETER_SCALE)) is not None]
        matched = associate(anchors, {s['id']: s['nominal_center_m'] for s in slots})
        slots_detected = []
        visible = 0
        visible_fruit = np.any(reference, axis=0)
        for slot, truth in zip(slots, reference, strict=True):
            if truth.sum() >= 24:
                visible += 1
                iou = max((np.count_nonzero(truth & mask) / np.count_nonzero(truth | mask) for mask in masks),
                          default=0.0)
                if iou >= 0.5:
                    slots_detected.append(slot['id'])
            if slot['id'] in matched:
                diameter_errors.append(abs(matched[slot['id']].diameter_mm - slot['diameter_mm']))
            other_fruit = visible_fruit & ~truth
            counts += [other_fruit.sum(), truth.sum(), arm_mask.sum()]
            for padding in padding_options:
                bubbles = []
                for other in slots:
                    if slot['id'] == other['id']:
                        continue
                    if anchor := matched.get(other['id']):
                        bubbles.append(Slot(anchor.center_m, anchor.diameter_mm / 2000 + padding / 1000))
                    else:
                        bubbles.append(Slot(tuple(other['nominal_center_m']), 0.031 + 0.025))
                _, opacity = isolate(rgb, depth, camera, bubbles, depth_kind='z')
                errors[padding] += [(other_fruit & (opacity < 0.99)).sum(), (truth & (opacity > 0)).sum(),
                                    (arm_mask & (opacity > 0)).sum()]
        rows.append(dict(layout=path.stem, nominal_slots=len(slots), visible_slots=visible,
                         mask_detection_count=len(masks), mask_verified_slots=slots_detected,
                         associated_slots=sorted(matched), confidence=scores.tolist(), inference_s=inference_s))
        print(json.dumps(rows[-1]), flush=True)
    metrics = ('distractor_retained', 'target_painted', 'arm_painted')
    isolation = {str(padding): {label: float(n / d) if d else None
                               for label, n, d in zip(metrics, errors[padding], counts, strict=True)}
                 for padding in padding_options}
    result = dict(pilot=True, model='SAM3', prompt=args.prompt, threshold=args.threshold, init_s=load_s,
                  gpu=torch.cuda.get_device_name(), layouts=rows,
                  diameter_scale=ORCHARD_DIAMETER_SCALE,
                  isolation_by_radius_padding_mm=isolation,
                  diameter_p95_mm=float(np.percentile(diameter_errors, 95)) if diameter_errors else None)
    with args.out.open('x') as handle:
        json.dump(result, handle, indent=2)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest='command', required=True)
    capture_parser = commands.add_parser('capture')
    for option in ('orchard', 'eg2', 'layouts', 'frames'):
        capture_parser.add_argument(f'--{option}', type=Path, required=True)
    evaluate_parser = commands.add_parser('evaluate')
    for option in ('weights', 'frames', 'out'):
        evaluate_parser.add_argument(f'--{option}', type=Path, required=True)
    evaluate_parser.add_argument('--prompt', default='apple')
    evaluate_parser.add_argument('--threshold', type=float, default=0.5)
    args = parser.parse_args()
    (capture if args.command == 'capture' else evaluate)(args)


if __name__ == '__main__':
    main()
