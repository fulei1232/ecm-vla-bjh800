"""Measure isolation on MuJoCo RGB-D with perturbed anchors for an engineering smoke test."""

import argparse
import json
from dataclasses import replace
from pathlib import Path

import mujoco as mj
import numpy as np

from harness.isolate import Camera, Slot, isolate
from orchard import add_cameras, install_eg2, resize_fruit
from perception import anchor_from_mask
from scan import REST, add_basket


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--orchard', type=Path, required=True)
    parser.add_argument('--eg2', type=Path, required=True)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--padding-mm', type=float, default=0)
    args = parser.parse_args()
    paths = json.loads((args.orchard / 'placement.json').read_text())['paths']
    names = [fruit['id'] for fruit in json.loads((args.orchard / 'tree_manifest.json').read_text())['apples']]
    spec = mj.MjSpec.from_file(str(args.orchard / 'scene.xml'))
    add_basket(spec)
    install_eg2(spec, args.eg2)
    resize_fruit(spec, names, 58)
    add_cameras(spec)
    model = spec.compile()
    data = mj.MjData(model)
    camera_id = model.camera('environment_rgbd').id
    arm_joints = [model.joint(f'joint_{i}').qposadr.item() for i in range(1, 8)]
    jaws = [model.joint(f'jaw_{name}').qposadr.item() for name in ('left', 'right')]
    arm_prefixes = ('visual_base_link', 'visual_link_', 'gripper_', 'finger_', 'pad_')
    arm_geom_ids = [i for i in range(model.ngeom) if model.geom(i).name.startswith(arm_prefixes)]
    fruit_geom_ids = {n: model.geom(f'visual_{n}').id for n in names}
    basket_ids = [i for i in range(model.ngeom) if model.geom(i).name.startswith('basket_')]
    width, height = 640, 480
    focal = height / (2 * np.tan(np.deg2rad(model.cam_fovy[camera_id]) / 2))
    stats = []
    totals = np.zeros(3, dtype=np.int64)
    errors = np.zeros(3, dtype=np.int64)
    center_errors_mm = []
    diameter_errors_mm = []
    attempted_anchors = 0
    rng = np.random.default_rng(5200000)

    with mj.Renderer(model, height=height, width=width) as renderer:
        for pose_name, pose in [('rest', REST), *[(n, p['q_approach_rad'][0]) for n, p in paths.items()]]:
            data.qpos[arm_joints] = pose
            data.qpos[jaws] = 0.04
            mj.mj_forward(model, data)
            cv_rotation = np.diag([1, -1, -1]) @ data.cam_xmat[camera_id].reshape(3, 3).T
            transform = np.eye(4)
            transform[:3, :3] = cv_rotation
            transform[:3, 3] = -cv_rotation @ data.cam_xpos[camera_id]
            camera = Camera(focal, focal, (width - 1) / 2, (height - 1) / 2, transform)
            jitter = {n: rng.normal(0, 0.005, 3) for n in names}
            # Truth is confined to this diagnostic. isolate() sees only its perturbed input anchors.
            slots = {n: Slot(tuple(data.xpos[model.body(n).id] + jitter[n]),
                             max(model.geom(f'{n}_contact').size)) for n in names}
            renderer.update_scene(data, camera=camera_id)
            rgb = renderer.render()
            renderer.enable_depth_rendering()
            depth = renderer.render()
            renderer.disable_depth_rendering()
            renderer.enable_segmentation_rendering()
            segmentation = renderer.render()
            geom = np.where(segmentation[..., 1] == mj.mjtObj.mjOBJ_GEOM, segmentation[..., 0], -1)
            renderer.disable_segmentation_rendering()
            arm = np.isin(geom, arm_geom_ids)
            all_fruit = np.isin(geom, list(fruit_geom_ids.values()))
            for name, geom_id in fruit_geom_ids.items():
                mask = geom == geom_id
                if mask.sum() < 24:
                    continue
                attempted_anchors += 1
                anchor = anchor_from_mask(mask, depth, camera)
                if anchor is not None:
                    center_errors_mm.append(float(np.linalg.norm(anchor.center_m - data.xpos[model.body(name).id]) * 1000))
                    diameter_errors_mm.append(abs(anchor.diameter_mm - 58))
            target = pose_name if pose_name in fruit_geom_ids else 'Apple_002'
            target_mask = geom == fruit_geom_ids[target]
            distractors = all_fruit & ~target_mask
            others = [replace(slot, radius_m=slot.radius_m + args.padding_mm / 1000)
                      for n, slot in slots.items() if n != target]
            _, opacity = isolate(rgb, depth, camera, others, depth_kind='z')
            counts = np.array([distractors.sum(), target_mask.sum(), arm.sum()])
            failures = np.array([(distractors & (opacity < 0.99)).sum(), (target_mask & (opacity > 0)).sum(),
                                 (arm & (opacity > 0)).sum()])
            totals += counts
            errors += failures
            stats.append(dict(pose=pose_name, target=target, eligible=counts.tolist(), errors=failures.tolist(),
                              basket_visible_px=int(np.isin(geom, basket_ids).sum())))
        for camera_name in ('environment_rgbd', 'wrist_rgb'):
            renderer.update_scene(data, camera=camera_name)
            assert renderer.render().shape == (height, width, 3)

    metrics = ('distractor_retained', 'target_painted', 'arm_painted')
    ratios = {key: float(n / d) if d else None for key, n, d in zip(metrics, errors, totals)}
    report = dict(pilot=True, anchor_source='simulation position plus seeded 5 mm Gaussian error',
                  padding_mm=args.padding_mm,
                  width=width, height=height, ratios=ratios, rows=stats,
                  depth_fit_using_truth_masks=dict(attempted=attempted_anchors, accepted=len(center_errors_mm),
                      center_error_p95_mm=float(np.percentile(center_errors_mm, 95)) if center_errors_mm else None,
                      diameter_error_p95_mm=float(np.percentile(diameter_errors_mm, 95)) if diameter_errors_mm else None))
    with args.out.open('x') as output:
        json.dump(report, output, indent=2)
    print(json.dumps(ratios), flush=True)


if __name__ == '__main__':
    main()
